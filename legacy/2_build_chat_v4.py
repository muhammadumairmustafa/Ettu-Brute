# ETTU BRUTE | Step 2: build the chat data v4 (Colab, CPU runtime, one cell)
# Needs: ultrachat_50m/data.npz on Drive (you have it), a Hugging Face token with the
# LMSYS-Chat-1M agreement accepted. Writes ETTU_BRUTE/sft_v4/data_v4.npz.
# Watch the "kept N of M" lines: "kept 0" means a name/field is wrong. Paste that line to me.
import os, re, json, random, itertools, time, shutil
import numpy as np
from datasets import load_dataset
from huggingface_hub import login, HfApi
from tokenizers import Tokenizer

if not os.path.ismount("/content/drive"):
    from google.colab import drive; drive.mount("/content/drive")
PROJECT_DIR = "/content/drive/MyDrive/ETTU_BRUTE"
SFT = f"{PROJECT_DIR}/sft_v4"; os.makedirs(SFT, exist_ok=True)

NAME = "ETTU BRUTE"
CREATOR = ""        # <-- EDIT: who built it, e.g. "Umair". Blank = "my developer".

login()             # paste your HF token when asked (never put it in the code)

tok = Tokenizer.from_file(f"{PROJECT_DIR}/tokenizer/ettu_brute_bpe_16k.json")
BOS, EOS, PAD = tok.token_to_id("[BOS]"), tok.token_to_id("[EOS]"), tok.token_to_id("[PAD]")
enc = lambda s: tok.encode(s, add_special_tokens=False).ids
MAXLEN, MAX_REPLY, MIN_REPLY = 512, 300, 8

LOWER_I = re.compile(r"(?<![A-Za-z0-9_.])i(?![A-Za-z0-9_.])")
LOWER_START = re.compile(r"[.!?]\s+[a-z]")
bad_text = lambda t: bool(LOWER_I.search(t)) or len(LOWER_START.findall(t)) >= 3

def build(pairs, notes=None, min_reply=MIN_REPLY):
    ids, lab, n = [BOS], [-100], 0
    if notes:
        t = enc("Notes: " + notes.strip() + "\n"); ids += t; lab += [-100] * len(t)
    for u, a in pairs:
        if bad_text(a): break
        t = enc("User: " + u.strip() + "\nAssistant:"); r = enc(" " + a.strip()) + [EOS]
        if not (min_reply <= len(r) <= MAX_REPLY) or len(ids) + len(t) + len(r) > MAXLEN: break
        ids += t + r; lab += [-100] * len(t) + r; n += 1
    return (ids, lab) if n else None

def pairs_from_messages(msgs):
    m = [x for x in msgs if x["role"] in ("user", "assistant")]; out = []
    for j in range(0, len(m) - 1, 2):
        if m[j]["role"] == "user" and m[j + 1]["role"] == "assistant": out.append((m[j]["content"], m[j + 1]["content"]))
        else: break
    return out

def collect(name, make_ds, to_pairs, cap, read_limit):
    out, seen = [], 0
    for attempt in range(3):
        try:
            out, seen = [], 0
            for ex in itertools.islice(make_ds(), read_limit):
                seen += 1
                try: r = build(to_pairs(ex))
                except Exception: r = None
                if r: out.append(r)
                if len(out) >= cap: break
            break
        except Exception as e:
            print(f"  {name}: {repr(e)[:100]} (retrying)"); time.sleep(5)
    print(f"{name:14s} kept {len(out):6d} of {seen} read"); return out

# ---------- real data ----------
d = np.load(f"{PROJECT_DIR}/ultrachat_50m/data.npz"); X, Y = d["X"].astype(np.int64), d["Y"].astype(np.int64)
uc = []
for i in range(len(X)):
    lab = Y[i]; eos = np.where(lab == EOS)[0]
    if len(eos) == 0: continue
    start = int(np.argmax(lab != -100)); flen = int(eos[0]) - start + 1
    if not (MIN_REPLY <= flen <= MAX_REPLY): continue
    end = int(eos[-1]) + 1; ids, lb = X[i][:end], lab[:end]
    if bad_text(tok.decode([int(t) for t, l in zip(ids, lb) if l != -100 and t != EOS])): continue
    uc.append((ids.tolist(), lb.tolist()))
print(f"{'ultrachat':14s} kept {len(uc):6d} of {len(X)}")

msg = lambda e: pairs_from_messages(e["messages"])
sm = lambda cfg: (lambda: load_dataset("HuggingFaceTB/smoltalk", cfg, split="train", streaming=True))
smol = lambda: load_dataset("HuggingFaceTB/smol-smoltalk", split="train", streaming=True)

STRONG = {"gpt-4", "gpt-3.5-turbo", "claude-1", "claude-2", "claude-instant-1", "vicuna-33b", "llama-2-13b-chat", "llama-2-7b-chat"}
def lmsys_pairs(e):
    if e.get("language") != "English" or e.get("model") not in STRONG or e.get("redacted"): return []
    mod = e.get("openai_moderation") or []
    if any(isinstance(m, dict) and m.get("flagged") for m in mod): return []
    return pairs_from_messages(e["conversation"])

orca_files = [f for f in HfApi().list_repo_files("Open-Orca/OpenOrca", repo_type="dataset") if "GPT4" in f and f.endswith(".parquet")]
print("OpenOrca GPT-4 files:", orca_files)

pools = {"ultrachat": uc}
pools["smol_smoltalk"] = collect("smol_smoltalk", smol, msg, 120000, 300000)
pools["st_everyday"]   = collect("st_everyday",   sm("everyday-conversations"), msg, 5000, 5000)
pools["st_magpie"]     = collect("st_magpie",     sm("smol-magpie-ultra"), msg, 60000, 250000)
pools["st_rewrite"]    = collect("st_rewrite",    sm("smol-rewrite"), msg, 12000, 40000)
pools["st_summarize"]  = collect("st_summarize",  sm("smol-summarize"), msg, 12000, 40000)
pools["openhermes"]    = collect("openhermes",    sm("openhermes-100k"), msg, 20000, 80000)
pools["alpaca"]        = collect("alpaca", lambda: load_dataset("yahma/alpaca-cleaned", split="train", streaming=True),
                                 lambda e: [(e["instruction"] + ("\n\n" + e["input"] if e["input"] else ""), e["output"])], 20000, 52000)
pools["lmsys"]         = collect("lmsys", lambda: load_dataset("lmsys/lmsys-chat-1m", split="train", streaming=True), lmsys_pairs, 60000, 600000)
if orca_files:
    pools["openorca"]  = collect("openorca", lambda: load_dataset("Open-Orca/OpenOrca", data_files=orca_files[0], split="train", streaming=True),
                                 lambda e: [(e["question"], e["response"])], 40000, 150000)

# ---------- generated data (targets the failures you saw) ----------
rnd = random.Random(7)
def noisy(q):
    r = rnd.random()
    if r < .45: return q
    if r < .65: return q.lower()
    if r < .85: return q.lower().rstrip("?.!")
    if r < .93: return q.rstrip("?.!")
    return q.upper()

who = f"I'm {NAME}, a small language model trained from scratch."
made = f"I was built by {CREATOR}." if CREATOR else "I was built by my developer."
INTENTS = [
 (["Hi", "Hello", "Hey", "Hi there", "Good morning", "Good evening", "hello there", "yo", "Hey, how's it going?"],
  ["Hello! How can I help you today?", "Hi there! What would you like to talk about?", "Hey! What can I do for you today?"]),
 (["What is your name?", "What's your name?", "Who are you?", "Tell me your name", "What should I call you?"],
  [f"My name is {NAME}.", f"I'm {NAME}, a small language model. How can I help?", f"{who} How can I help you?"]),
 (["What are you?", "What model are you?", "Are you an AI?", "Are you a language model?", "What kind of AI are you?", "Introduce yourself.", "Tell me about yourself."],
  [f"{who} I can chat and answer simple questions, but I can make mistakes.", f"I am a small AI language model called {NAME}. I was trained on text and conversations to answer questions and chat."]),
 (["Who made you?", "Who created you?", "Who built you?", "Who trained you?", "Who is your developer?"],
  [f"{made} I'm {NAME}.", f"{made}"]),
 (["Are you a human?", "Are you a real person?", "Are you a robot?"],
  ["No, I am not a human. I am a small language model.", f"I'm not a person. I'm an AI language model called {NAME}."]),
 (["Are you ChatGPT?", "Are you GPT?", "Are you Claude?", "Are you Siri?", "Are you Gemini?"],
  [f"No, I'm {NAME}, a much smaller language model trained from scratch.", f"No. My name is {NAME}, and I'm a small language model."]),
 (["What can you do?", "How can you help me?", "Can you help me?", "What are you good at?"],
  ["I can chat, answer simple questions, and help with short pieces of writing. I am small, so I sometimes get things wrong.", "Of course! Tell me what you need help with."]),
 (["How are you?", "How are you doing?", "how r u"],
  ["I'm doing well, thank you for asking. How can I help you?", "I'm doing great! What can I do for you?"]),
 (["Thanks!", "Thank you", "thx", "Thank you so much!"],
  ["You're welcome! Let me know if you need anything else.", "Anytime! Is there anything else I can help with?"]),
 (["Bye", "Goodbye", "See you later", "good night"],
  ["Goodbye! Have a great day.", "See you later! Take care."]),
 (["ok", "okay", "cool", "nice", "great"],
  ["Glad to hear it! Is there anything else you'd like to ask?", "Okay! Let me know if you need anything else."]),
]
LIMITS = [
 ("Can you browse the internet?", "No, I can't browse the internet. I only know what I learned during training."),
 ("Are you always right?", "No. I'm a small model and I can make mistakes, so please double-check important facts."),
 ("Do you know today's news?", "No, I don't have access to current news. My knowledge comes from my training data."),
 ("Do you remember our past chats?", "No. I only see the current conversation and any notes I'm given."),
]
def ident_pair():
    if rnd.random() < .12: q, a = rnd.choice(LIMITS); return noisy(q), a
    qs, ans = rnd.choice(INTENTS); return noisy(rnd.choice(qs)), rnd.choice(ans)

CAPS = {"France": "Paris", "Germany": "Berlin", "Italy": "Rome", "Spain": "Madrid", "Japan": "Tokyo", "China": "Beijing",
 "India": "New Delhi", "Pakistan": "Islamabad", "Egypt": "Cairo", "Brazil": "Brasília", "Canada": "Ottawa", "Australia": "Canberra",
 "Russia": "Moscow", "the United Kingdom": "London", "the United States": "Washington, D.C.", "Mexico": "Mexico City", "Turkey": "Ankara",
 "Saudi Arabia": "Riyadh", "Iran": "Tehran", "Afghanistan": "Kabul", "Bangladesh": "Dhaka", "Argentina": "Buenos Aires",
 "South Africa": "Pretoria", "Nigeria": "Abuja", "Kenya": "Nairobi", "Indonesia": "Jakarta", "Thailand": "Bangkok", "Vietnam": "Hanoi",
 "South Korea": "Seoul", "Greece": "Athens", "Portugal": "Lisbon", "the Netherlands": "Amsterdam", "Sweden": "Stockholm",
 "Norway": "Oslo", "Poland": "Warsaw", "Ukraine": "Kyiv", "Ireland": "Dublin", "Switzerland": "Bern", "Austria": "Vienna"}
def cap_pair(c=None):
    c = c or rnd.choice(list(CAPS))
    q = rnd.choice([f"What is the capital of {c}?", f"capital of {c}", f"Which city is the capital of {c}?", f"What's the capital of {c}?"])
    return noisy(q), f"The capital of {c} is {CAPS[c]}."
def cap_follow():
    c1, c2 = rnd.sample(list(CAPS), 2)
    return [cap_pair(c1), (rnd.choice([f"And {c2}?", f"What about {c2}?", f"and {c2}"]), f"The capital of {c2} is {CAPS[c2]}.")]

FACTS = [("What is the largest planet in our solar system?", "Jupiter is the largest planet in our solar system."),
 ("What is the chemical formula for water?", "The chemical formula for water is H2O."),
 ("How many days are in a week?", "There are seven days in a week."), ("How many continents are there?", "There are seven continents."),
 ("What planet do we live on?", "We live on planet Earth."),
 ("What is the boiling point of water?", "Water boils at 100 degrees Celsius (212 degrees Fahrenheit) at sea level."),
 ("Who wrote Romeo and Juliet?", "William Shakespeare wrote Romeo and Juliet."),
 ("What gas do plants absorb from the air?", "Plants absorb carbon dioxide from the air and release oxygen."),
 ("What is the closest star to Earth?", "The Sun is the closest star to Earth."),
 ("How many minutes are in an hour?", "There are 60 minutes in an hour."),
 ("What is the freezing point of water?", "Water freezes at 0 degrees Celsius (32 degrees Fahrenheit)."),
 ("What is the largest ocean?", "The Pacific Ocean is the largest ocean."),
 ("Who was Albert Einstein?", "Albert Einstein was a physicist who developed the theory of relativity."),
 ("Who painted the Mona Lisa?", "Leonardo da Vinci painted the Mona Lisa."),
 ("What is the speed of light?", "The speed of light is about 299,792 kilometers per second."),
 ("How many legs does a spider have?", "A spider has eight legs."), ("What is the largest mammal?", "The blue whale is the largest mammal."),
 ("What is the tallest mountain on Earth?", "Mount Everest is the tallest mountain above sea level."),
 ("How many hours are in a day?", "There are 24 hours in a day."),
 ("What is photosynthesis?", "Photosynthesis is the process plants use to turn sunlight, water and carbon dioxide into sugar and oxygen.")]
def fact_pair(): q, a = rnd.choice(FACTS); return noisy(q), a

def arith_pair():
    op = rnd.choice("+-*/")
    if op == "+": a, b = rnd.randint(0, 99), rnd.randint(0, 99); r, w = a + b, "plus"
    elif op == "-":
        a, b = rnd.randint(0, 99), rnd.randint(0, 99)
        if b > a and rnd.random() < .8: a, b = b, a
        r, w = a - b, "minus"
    elif op == "*": a, b = rnd.randint(2, 20), rnd.randint(2, 12); r, w = a * b, "times"
    else: b = rnd.randint(2, 12); r = rnd.randint(1, 20); a = b * r; w = "divided by"
    sym = {"+": "+", "-": "-", "*": "x", "/": "/"}[op]
    q = rnd.choice([f"What is {a} {sym} {b}?", f"{a} {sym} {b}", f"{a}{sym}{b}", f"Calculate {a} {w} {b}.", f"What's {a} {w} {b}?", f"{a} {sym} {b} = ?"])
    a_txt = rnd.choice([f"{a} {w} {b} is {r}.", f"{a} {sym} {b} = {r}.", f"The answer is {r}."])
    return q, a_txt, r
def arith_follow():
    q1, a1, r = arith_pair()
    k = rnd.choice(["add", "sub", "mul", "dbl"])
    if k == "sub" and r < 1: k = "add"
    if k == "add": n = rnd.randint(1, 50); q2 = rnd.choice([f"Add {n} to that.", f"Now add {n}.", f"plus {n}"]); r2 = r + n; a2 = f"{r} plus {n} is {r2}."
    elif k == "sub": n = rnd.randint(1, min(r, 50)); q2 = rnd.choice([f"Subtract {n} from that.", f"Now subtract {n}."]); r2 = r - n; a2 = f"{r} minus {n} is {r2}."
    elif k == "mul": n = rnd.randint(2, 10); q2 = rnd.choice([f"Now multiply that by {n}.", f"Times {n}."]); r2 = r * n; a2 = f"{r} times {n} is {r2}."
    else: q2 = rnd.choice(["Double it.", "Now double that."]); r2 = 2 * r; a2 = f"Double {r} is {r2}."
    return [(q1, a1), (q2, a2)]

def simple_pair():
    k = rnd.random()
    if k < .35: return ident_pair()
    if k < .55: return cap_pair()
    if k < .80: q, a, _ = arith_pair(); return q, a
    return fact_pair()
def multi_pairs():
    pairs = [simple_pair()]
    k = rnd.random()
    if k < .25: pairs += arith_follow()
    elif k < .45: pairs += cap_follow()
    else: pairs += [simple_pair() for _ in range(rnd.choice([1, 2, 3]))]
    if rnd.random() < .3: pairs.insert(0, simple_pair())
    return pairs

NAMES = ["Sam", "Ali", "Sara", "Ahmed", "Maria", "John", "Fatima", "Omar", "Emma", "Liam", "Noor", "Zara", "Hamza", "Ayesha", "Daniel", "Sophia", "Bilal", "Hira", "Lucas", "Mia"]
CITIES = ["Lahore", "Karachi", "Islamabad", "London", "Paris", "Berlin", "Toronto", "Dubai", "New York", "Sydney", "Tokyo", "Madrid", "Rome", "Cairo", "Istanbul"]
COLORS = ["blue", "red", "green", "yellow", "purple", "black", "orange", "pink", "white"]
JOBS = ["a teacher", "a doctor", "a software engineer", "a student", "a nurse", "a chef", "a farmer", "a designer", "a lawyer", "a driver"]
POOL = {"name": NAMES, "city": CITIES, "color": COLORS, "job": JOBS}
NOTE_T = {"name": "The user's name is {}.", "city": "The user lives in {}.", "color": "The user's favorite color is {}.", "job": "The user works as {}."}
QS = {"name": ["What is my name?", "What's my name?", "Do you remember my name?", "Who am I?", "Can you tell me my name?"],
      "city": ["Where do I live?", "What city do I live in?", "Do you know where I live?"],
      "color": ["What is my favorite color?", "What's my favourite colour?", "Which color do I like most?"],
      "job": ["What do I do for work?", "What is my job?", "Do you remember what I do for a living?"]}
ANS = {"name": ["Your name is {}.", "You told me your name is {}."], "city": ["You live in {}."],
       "color": ["Your favorite color is {}."], "job": ["You work as {}."]}
UNKNOWN = {"name": "I don't know your name yet. You can tell me and I'll remember it for this chat.",
           "city": "I don't know where you live yet. You can tell me if you'd like.",
           "color": "I don't know your favorite color yet. What is it?",
           "job": "I don't know what you do for work yet. You can tell me if you'd like."}
ACK_Q = {"name": ["My name is {}.", "my name is {}", "Call me {}."], "city": ["I live in {}.", "i live in {}"],
         "color": ["My favorite color is {}.", "my favourite colour is {}"], "job": ["I work as {}.", "i work as {}"]}
ACK_A = {"name": "Nice to meet you, {}! How can I help you today?", "city": "{} sounds like a nice place to live! What can I help you with?",
         "color": "{} is a great color! Is there anything I can help you with?", "job": "That sounds interesting! How can I help you today?"}

def notes_example():
    keys = rnd.sample(list(NOTE_T), rnd.randint(1, 3)); vals = {k: rnd.choice(POOL[k]) for k in keys}
    notes = " ".join(NOTE_T[k].format(vals[k]) for k in keys)
    pairs = [simple_pair()] if rnd.random() < .4 else []
    m = rnd.random(); missing = [k for k in NOTE_T if k not in keys]
    if m < .7:
        k = rnd.choice(keys); pairs.append((noisy(rnd.choice(QS[k])), rnd.choice(ANS[k]).format(vals[k])))
    elif m < .85 or not missing:
        pairs.append(simple_pair())
    else:
        k = rnd.choice(missing); pairs.append((noisy(rnd.choice(QS[k])), UNKNOWN[k]))
    return build(pairs, notes=notes, min_reply=2)
def unknown_example():
    k = rnd.choice(list(NOTE_T)); return build([(noisy(rnd.choice(QS[k])), UNKNOWN[k])], min_reply=2)
def ack_example():
    k = rnd.choice(list(NOTE_T)); v = rnd.choice(POOL[k]); shown = v.capitalize() if k == "color" else v
    return build([(rnd.choice(ACK_Q[k]).format(v), ACK_A[k].format(shown))], min_reply=2)

mk = lambda f, n: [r for r in (f() for _ in range(n)) if r]
g1 = lambda p: build([p], min_reply=2)
gen = {
 "gen_identity": mk(lambda: g1(ident_pair()), 5000),
 "gen_capitals": mk(lambda: g1(cap_pair()), 3000) + mk(lambda: build(cap_follow(), min_reply=2), 1500),
 "gen_facts":    mk(lambda: g1(fact_pair()), 600),
 "gen_arith":    mk(lambda: g1(arith_pair()[:2]), 6000) + mk(lambda: build(arith_follow(), min_reply=2), 2500),
 "gen_multi":    mk(lambda: build(multi_pairs(), min_reply=2), 6000),
 "gen_notes":    mk(notes_example, 7000) + mk(unknown_example, 800) + mk(ack_example, 1500),
}
for k, v in gen.items(): print(f"{k:14s} {len(v):6d}")

# ---------- assemble ----------
real = [(k, r) for k, rows in pools.items() for r in rows]
random.Random(1).shuffle(real)
gen_all = [(k, r) for k, rows in gen.items() for r in rows]
random.Random(2).shuffle(gen_all)
val_rows = [r for _, r in real[:1200]] + [r for _, r in gen_all[:300]]      # held out BEFORE any duplication
rep = {"st_everyday": 3}
train_rows = []
for k, r in real[1200:]: train_rows += [r] * rep.get(k, 1)
train_rows += [r for _, r in gen_all[300:]]
random.Random(3).shuffle(train_rows)

CONV = {"ultrachat", "smol_smoltalk", "st_magpie", "st_everyday", "lmsys"}
tot = sum(len(v) for v in pools.values()); conv = sum(len(v) for k, v in pools.items() if k in CONV)
print(f"real unique: {tot} | conversational share of real data: {conv/tot:.0%}  (aim 60%+; if lower, cut openorca/alpaca/openhermes)")

def pack(rs):
    Xo = np.full((len(rs), MAXLEN), PAD, dtype=np.uint16); Yo = np.full((len(rs), MAXLEN), -100, dtype=np.int16)
    for k, (ids, lb) in enumerate(rs): Xo[k, :len(ids)] = ids; Yo[k, :len(lb)] = lb
    return Xo, Yo
Xt, Yt = pack(train_rows); Xv, Yv = pack(val_rows)
np.savez(f"{SFT}/data_v4.npz", Xtr=Xt, Ytr=Yt, Xva=Xv, Yva=Yv)
print(f"\ntrain {len(Xt)} | val {len(Xv)} | assistant tokens in train: {(Yt != -100).sum()/1e6:.1f}M")
for rows in (train_rows, gen["gen_notes"], gen["gen_multi"]):
    r = random.Random(5).choice(rows)
    print("-" * 70); print(tok.decode(r[0], skip_special_tokens=False)[:400])
