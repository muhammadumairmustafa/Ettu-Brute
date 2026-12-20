# ETTU BRUTE | Step A: build the Wikipedia search index (Colab, CPU runtime, one cell)
# Makes a SQLite FTS5 (BM25) index of Wikipedia lead paragraphs: title + first ~500 chars of each article.
# Output: ETTU_BRUTE/wiki/wiki_fts.db (roughly 3 to 5 GB; estimate). Time: roughly 40 to 60 minutes (estimate).
# If the session dies mid-way, rerun from scratch (the DB is built on local disk, then copied to Drive).
import os, re, time, shutil, sqlite3
import pyarrow.parquet as pq
from huggingface_hub import HfApi, hf_hub_download

if not os.path.ismount("/content/drive"):
    from google.colab import drive; drive.mount("/content/drive")
PROJECT_DIR = "/content/drive/MyDrive/ETTU_BRUTE"
OUTDIR = f"{PROJECT_DIR}/wiki"; os.makedirs(OUTDIR, exist_ok=True); os.makedirs("/content/work/dl", exist_ok=True)
DB = "/content/work/wiki_fts.db"
MAX_SHARDS = 41          # all English shards. Lower (e.g. 10) for a smaller, faster, less complete index.
LEAD_CHARS = 500

files = sorted(f for f in HfApi().list_repo_files("wikimedia/wikipedia", repo_type="dataset")
               if f.startswith("20231101.en/") and f.endswith(".parquet"))[:MAX_SHARDS]
print(len(files), "shards")

if os.path.exists(DB): os.remove(DB)
con = sqlite3.connect(DB)
con.execute("PRAGMA journal_mode=OFF"); con.execute("PRAGMA synchronous=OFF")
con.execute("CREATE VIRTUAL TABLE wiki USING fts5(title, text, tokenize='porter unicode61')")

def lead(text):
    paras = [x.strip() for x in text.split("\n") if x.strip()]
    out = ""
    for x in paras[:3]:
        out = (out + " " + x).strip()
        if len(out) >= 250: break
    out = re.sub(r"\s+", " ", out)
    if len(out) > LEAD_CHARS:
        cut = out[:LEAD_CHARS]; k = max(cut.rfind(". "), cut.rfind("? "), cut.rfind("! "))
        out = cut[:k + 1] if k > 150 else cut.rsplit(" ", 1)[0]
    return out

def keep(title, l):
    if len(l) < 150 or title.startswith("List of") or title.endswith("(disambiguation)"): return False
    return "may refer to" not in l[:250] and "may also refer to" not in l[:250]

def get(fn):
    for a in range(8):
        try: return hf_hub_download("wikimedia/wikipedia", fn, repo_type="dataset", local_dir="/content/work/dl")
        except Exception as e: print("  retry", a + 1, repr(e)[:80]); time.sleep(10)
    raise RuntimeError(f"download failed: {fn}")

t0, total = time.time(), 0
for i, fn in enumerate(files):
    path = get(fn); pf = pq.ParquetFile(path); rows = []
    for batch in pf.iter_batches(batch_size=2000, columns=["title", "text"]):
        for t, x in zip(batch.column("title").to_pylist(), batch.column("text").to_pylist()):
            l = lead(x or "")
            if keep(t, l): rows.append((t, l))
        if len(rows) >= 50000: con.executemany("INSERT INTO wiki(title, text) VALUES (?, ?)", rows); total += len(rows); rows = []
    if rows: con.executemany("INSERT INTO wiki(title, text) VALUES (?, ?)", rows); total += len(rows)
    con.commit(); os.remove(path)
    print(f"shard {i+1}/{len(files)} done | {total:,} articles indexed | {(time.time()-t0)/60:.0f} min")

print("optimizing index (a few minutes)...")
con.execute("INSERT INTO wiki(wiki) VALUES('optimize')"); con.commit()

# quick test with the same style of query the chat cell uses
STOP = set("a an the of in on at to for with and or but if then so than that this these those is are was were be been being am do does did can could would should will may might must have has had i me my we us our you your he she it its they them their what whats who whom which when where why how tell about explain describe define give show please short summary".split())
def search(q):
    words = [w for w in re.findall(r"[a-z][a-z0-9]*", q.lower().replace("'", "")) if w not in STOP]
    for joiner in (" AND ", " OR "):
        m = joiner.join(f'"{w}"' for w in words)
        rows = con.execute("SELECT title, text FROM wiki WHERE wiki MATCH ? ORDER BY bm25(wiki, 10.0, 1.0) LIMIT 3", (m,)).fetchall()
        if rows: return rows
    return []
for q in ["Who is Elon Musk?", "What is gravity?", "capital of Peru", "Who was Albert Einstein?", "What is photosynthesis?"]:
    r = search(q); print("Q:", q, "->", r[0][0] if r else "(nothing)", "|", r[0][1][:110] if r else "")
con.close()

print("copying to Drive...")
shutil.copy(DB, f"{OUTDIR}/wiki_fts.db.tmp"); os.replace(f"{OUTDIR}/wiki_fts.db.tmp", f"{OUTDIR}/wiki_fts.db")
print("saved:", f"{OUTDIR}/wiki_fts.db", round(os.path.getsize(f"{OUTDIR}/wiki_fts.db") / 1e9, 2), "GB")
