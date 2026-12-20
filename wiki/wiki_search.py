import os, re, math, time, sqlite3, unicodedata

STOP = set("a an the of in on at to for with and or but if then so than that this these those is are was were be been being am do does did can could would should will may might must have has had i me my we us our you your he she it its they them their what whats who whom which when where why how tell about explain describe define give show please short summary".split())
RELATION = set("capital population president minister currency language languages founder inventor author height age born birth died death area located location flag anthem leader ceo meaning history definition cause causes effect effects example examples type types".split())
GENERIC = re.compile(r"\b(surname|given name|family name|disambiguation|may refer to)\b")

def norm(s):
    s = unicodedata.normalize("NFKD", s.lower()); s = "".join(c for c in s if not unicodedata.combining(c))
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9]+", " ", s)).strip()

def strip_paren(t): return re.sub(r"\s*\([^)]*\)\s*$", "", t).strip()
def paren_of(t):
    m = re.search(r"\(([^)]*)\)\s*$", t); return m.group(1) if m else ""

def spans_of(question):
    words = norm(question).split(); out = []
    for n in range(min(5, len(words)), 0, -1):
        for i in range(len(words) - n + 1):
            seg = words[i:i + n]
            if seg[0] in STOP or seg[-1] in STOP or set(seg) <= RELATION: continue
            out.append(" ".join(seg))
    return out

def build_title_index(db_path, out_path, log=print):
    """One-off: maps normalized titles to FTS rowids so exact titles can be found directly (FTS ranking can't do this)."""
    con = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    if os.path.exists(out_path): os.remove(out_path)
    out = sqlite3.connect(out_path); out.execute("PRAGMA journal_mode=OFF"); out.execute("PRAGMA synchronous=OFF")
    out.execute("CREATE TABLE titles(base TEXT, last TEXT, rid INTEGER, paren INTEGER, nlen INTEGER)")
    rows, n, t0 = [], 0, time.time()
    for rid, t in con.execute("SELECT rowid, title FROM wiki"):
        b = norm(strip_paren(t))
        if not b: continue
        rows.append((b, b.rsplit(" ", 1)[-1], rid, 1 if paren_of(t) else 0, len(b)))
        if len(rows) >= 200000:
            out.executemany("INSERT INTO titles VALUES (?,?,?,?,?)", rows); n += len(rows); rows = []
            log(f"  {n:,} titles | {time.time() - t0:.0f}s")
    if rows: out.executemany("INSERT INTO titles VALUES (?,?,?,?,?)", rows); n += len(rows)
    log("creating indexes..."); out.execute("CREATE INDEX idx_base ON titles(base)"); out.execute("CREATE INDEX idx_last ON titles(last, paren, nlen)")
    out.commit(); out.close(); con.close(); log(f"done: {n:,} titles in {time.time() - t0:.0f}s")

class WikiSearch:
    def __init__(self, db_path, title_db_path):
        self.con = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
        self.tcon = sqlite3.connect(f"file:{title_db_path}?mode=ro", uri=True)
        self._pcache, self._rows = {}, {}

    def _row(self, rid):
        if rid not in self._rows: self._rows[rid] = self.con.execute("SELECT title, text FROM wiki WHERE rowid=?", (rid,)).fetchone()
        return self._rows[rid]

    def _mentions(self, title):
        t = norm(strip_paren(title))
        if not t: return 0.0
        if t not in self._pcache:
            try: n = self.con.execute('SELECT count(*) FROM (SELECT 1 FROM wiki WHERE wiki MATCH ? LIMIT 3000)', (f'"{t}"',)).fetchone()[0]
            except sqlite3.Error: n = 0
            self._pcache[t] = math.log1p(n) / math.log1p(3000)
        return self._pcache[t]

    def _candidates(self, question, spans, qterms):
        cands = {}                                                   # rid -> (kind, span)
        found_main, ents = False, []
        for n in sorted({len(s.split()) for s in spans}, reverse=True):          # exact titles, longest phrases first
            for sp in [s for s in spans if len(s.split()) == n]:
                for rid, paren in self.tcon.execute("SELECT rid, paren FROM titles WHERE base=? ORDER BY paren, nlen LIMIT 6", (sp,)):
                    cands.setdefault(rid, ("exact_paren" if paren else "exact", sp))
                    if not paren: found_main = True; ents.append(sp)
            if found_main: break
        if not found_main:                                                       # "Einstein" -> "Albert Einstein"
            for sp in [s for s in spans if " " not in s][:2]:
                for rid, base in self.tcon.execute("SELECT rid, base FROM titles WHERE last=? AND paren=0 AND base!=? ORDER BY nlen LIMIT 25", (sp, sp)):
                    cands.setdefault(rid, ("surname", sp))
        for r in (qterms & RELATION):                                            # "capital of Peru" -> the page that says so
            for e in ents[:2]:
                for ph in (f"{r} of {e}", f"{r} city of {e}", f"{r} and largest city of {e}"):
                    for rid, in self.con.execute('SELECT rowid FROM wiki WHERE wiki MATCH ? LIMIT 20', (f'text:"{ph}"',)):
                        cands.setdefault(rid, ("rel", ph))
        if not cands:                                                            # general search as the last resort
            words = [w for w in norm(question).split() if w not in STOP]
            for joiner in (" AND ", " OR "):
                rows = self.con.execute('SELECT rowid FROM wiki WHERE wiki MATCH ? ORDER BY bm25(wiki, 10.0, 1.0) LIMIT 30', (joiner.join(f'"{w}"' for w in words),)).fetchall() if words else []
                for rid, in rows: cands.setdefault(rid, ("general", ""))
                if rows: break
        return cands

    def search(self, question, k=2, min_score=6.0):
        spans = spans_of(question)
        qterms = {w for w in norm(question).split() if w not in STOP}
        if not qterms: return []
        scored = []
        for rid, (kind, sp) in self._candidates(question, spans, qterms).items():
            row = self._row(rid)
            if not row: continue
            t, x = row; tn = norm(strip_paren(t)); tw = tn.split(); twset = set(tw); xn = norm(x)
            if not tw: continue
            cover_lead = len(qterms & set(xn.split())) / len(qterms)
            cover_title = len(twset & qterms) / len(twset)
            extra = len(twset - qterms - STOP)
            pq = set(norm(paren_of(t)).split()) & qterms
            defn = 1 if (xn.startswith(tn) or re.match(rf"^{re.escape(tn)}\b.{{0,60}}\b(is|was|are|were)\b", xn)) else 0
            s = 6 * cover_lead + 2 * cover_title + 1.5 * defn - (6 if GENERIC.search(xn[:150]) else 0)
            if kind == "exact": s += 20 + 2 * len(sp.split())
            elif kind == "exact_paren": s += (20 + 2 * len(sp.split()) + 8) if pq else 4
            elif kind == "surname": s += 6 - 1.5 * min(extra, 4)
            elif kind == "rel": s += 8
            else: s += 4 * len(qterms & twset) / len(qterms) - 1.5 * min(extra, 4) - (2 if paren_of(t) and not pq else 0)
            scored.append((s, kind, t, x))
        scored.sort(reverse=True)
        final = []
        for s, kind, t, x in scored[:15]:                            # prominence for the best few only (keeps it fast)
            w = 6 if kind == "rel" else (8 if kind == "surname" else 3)
            final.append((s + w * self._mentions(t), t, x))
        final.sort(reverse=True)
        return [(t, x, round(s, 1)) for s, t, x in final if s >= min_score][:k]

    def passages(self, question):
        rel = bool(set(norm(question).split()) & RELATION)          # relation questions get two passages, others one
        return self.search(question, k=2 if rel else 1)

CHIT = re.compile(r"^(hi|hello|hey|yo|thanks|thank you|ok|okay|bye|good (morning|evening|night))\b|\b(who are you|your name|who made you|who built you|how are you|ur name|who r u)\b", re.I)
WRITE = re.compile(r"\b(write|compose|draft|story|poem|email|essay|joke|song|translate|rewrite)\b", re.I)
MATH = re.compile(r"\d\s*[-+*/x×÷]\s*\d|\b(plus|minus|times|multiplied|divided)\b", re.I)
FACT = re.compile(r"^(what|who|whom|where|when|which|how (many|much|old|far|tall|long))\b|\b(tell me about|capital of|meaning of|define|explain)\b", re.I)
def needs_search(q):
    q = q.strip()
    return not (CHIT.search(q) or WRITE.search(q) or MATH.search(q)) and bool(FACT.search(q))
