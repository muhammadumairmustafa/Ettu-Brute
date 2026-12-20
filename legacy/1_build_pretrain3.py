# ETTU BRUTE | Step 1: build the pretraining data (Colab, Account B, CPU runtime, one cell)
# Writes ETTU_BRUTE/pretrain3/. Finished sources are skipped on rerun (.done files).
# Includes OpenOrca (GPT-3.5 file) and LMSYS-Chat-1M as chat-format TEXT ("User: ...\nAssistant: ..."),
# using slices the chat builder (step 2) does NOT use, so Phase B validation stays clean.
# Expect ~3 hours (estimate). Watch for "!! ..." lines and paste any odd output.
import os, json, time, shutil
import numpy as np
import pyarrow.parquet as pq
from datasets import load_dataset
from huggingface_hub import HfApi, HfFileSystem, hf_hub_download, login
from tokenizers import Tokenizer

if not os.path.ismount("/content/drive"):
    from google.colab import drive; drive.mount("/content/drive")

login()   # paste your HF token (needs the LMSYS-Chat-1M agreement accepted). Never put it in the code.

PROJECT_DIR = "/content/drive/MyDrive/ETTU_BRUTE"
OUT = f"{PROJECT_DIR}/pretrain3"; os.makedirs(OUT, exist_ok=True); os.makedirs("/content/work/p3", exist_ok=True)
tok = Tokenizer.from_file(f"{PROJECT_DIR}/tokenizer/ettu_brute_bpe_16k.json")
BOS, EOS = tok.token_to_id("[BOS]"), tok.token_to_id("[EOS]")
api, fs = HfApi(), HfFileSystem(); VAL_TOK, SHARD = 1_000_000, 25_000_000
LMSYS_SKIP = 600_000      # step 2 reads the first 600k LMSYS rows for chat data; pretraining uses the rest

def get_file(repo, fname):
    for a in range(8):
        try: return hf_hub_download(repo, fname, repo_type="dataset", local_dir="/content/work/dl")
        except Exception as e: print("  retry", a + 1, repr(e)[:80]); time.sleep(10)
    raise RuntimeError(f"download failed: {fname}")

def to_drive(p):
    dst = f"{OUT}/{os.path.basename(p)}"; shutil.copy(p, dst + ".tmp"); os.replace(dst + ".tmp", dst)

# ---------- text iterators ----------
def parquet_texts(src):
    allf = [f for f in api.list_repo_files(src["repo"], repo_type="dataset") if f.endswith(".parquet")]
    files = src.get("files")
    if not files:
        for pre in src["prefixes"]:
            hits = sorted(f for f in allf if f.startswith(pre))
            if hits: s = src.get("skip_files", 0); files = hits[s: s + src.get("nfiles", 3)]; break
    if not files: print("!! no files found for", src["repo"]); return
    print("   files:", files)
    for fn in files:
        size = fs.size(f"datasets/{src['repo']}/{fn}"); print(f"   file {fn.split('/')[-1]} | {size/1e9:.1f} GB")
        path = None
        try:
            if size > 4e9: pf = pq.ParquetFile(fs.open(f"datasets/{src['repo']}/{fn}", "rb"))   # huge: stream
            else: path = get_file(src["repo"], fn); pf = pq.ParquetFile(path)
            for batch in pf.iter_batches(batch_size=1000, columns=["text"]):
                yield from batch.column("text").to_pylist()
        finally:
            if path and os.path.exists(path): os.remove(path)

def pairs_from_messages(msgs):
    m = [x for x in msgs if x["role"] in ("user", "assistant")]; out = []
    for j in range(0, len(m) - 1, 2):
        if m[j]["role"] == "user" and m[j + 1]["role"] == "assistant": out.append((m[j]["content"], m[j + 1]["content"]))
        else: break
    return out
fmt = lambda pairs: "\n".join(f"User: {u.strip()}\nAssistant: {a.strip()}" for u, a in pairs)

def orca_texts():   # GPT-3.5 file: disjoint from the GPT-4 file that step 2 uses
    files = [f for f in api.list_repo_files("Open-Orca/OpenOrca", repo_type="dataset") if "3_5M" in f and f.endswith(".parquet")]
    if not files: print("!! OpenOrca 3.5M file not found"); return
    print("   files:", files)
    for e in load_dataset("Open-Orca/OpenOrca", data_files=files[0], split="train", streaming=True):
        q, r = e.get("question"), e.get("response")
        if q and r and len(q) + len(r) < 8000: yield fmt([(q, r)])

STRONG = {"gpt-4", "gpt-3.5-turbo", "claude-1", "claude-2", "claude-instant-1", "vicuna-33b", "llama-2-13b-chat", "llama-2-7b-chat"}
def lmsys_texts():
    ds = load_dataset("lmsys/lmsys-chat-1m", split="train", streaming=True).skip(LMSYS_SKIP)
    for e in ds:
        if e.get("language") != "English" or e.get("model") not in STRONG or e.get("redacted"): continue
        if any(isinstance(m, dict) and m.get("flagged") for m in (e.get("openai_moderation") or [])): continue
        pairs = pairs_from_messages(e["conversation"])
        if pairs: yield fmt(pairs)[:12000]

# ---------- generic tokenize-and-shard runner ----------
def run_source(name, factory, target):
    if os.path.exists(f"{OUT}/{name}.done"): print(name, "already done"); return
    print(f"== {name} (target {target/1e6:.0f}M)")
    st = dict(buf=[], n=0, total=0, shard=0, val=False); t0 = time.time()

    def flush():
        if not st["buf"]: return
        arr = np.concatenate(st["buf"]); st["buf"], st["n"] = [], 0
        if not st["val"]:
            p = f"/content/work/p3/{name}_val.npy"; np.save(p, arr[:VAL_TOK]); to_drive(p); os.remove(p)
            arr, st["val"] = arr[VAL_TOK:], True
        p = f"/content/work/p3/{name}_{st['shard']:03d}.npy"; np.save(p, arr); to_drive(p); os.remove(p)
        st["shard"] += 1; st["total"] += len(arr)
        print(f"   {name}: {st['total']/1e6:.0f}M tokens | {st['total']/(time.time()-t0)/1e3:.0f}k tok/s")

    def add(texts):
        for e in tok.encode_batch(texts):
            a = np.empty(len(e.ids) + 2, dtype=np.uint16); a[0], a[1:-1], a[-1] = BOS, e.ids, EOS
            st["buf"].append(a); st["n"] += len(a)

    try:
        it = factory(); batch = []
        for t in it:
            if not t or not t.strip(): continue
            batch.append(t)
            if len(batch) >= 1000:
                add(batch); batch = []
                if st["n"] >= SHARD: flush()
                if st["total"] + st["n"] >= target: break
        else:
            if batch: add(batch)
        if hasattr(it, "close"): it.close()
    except Exception as e:
        print(f"!! {name} stopped early: {repr(e)[:150]}")
    flush()
    if st["total"] == 0: print(f"!! {name} produced no tokens (not marking done)"); return
    open(f"{OUT}/{name}.done", "w").write(json.dumps({"tokens": st["total"]}))

pq_src = lambda **kw: (lambda: parquet_texts(kw))
JOBS = [
 ("dclm_edu",      400_000_000, pq_src(repo="HuggingFaceTB/dclm-edu", prefixes=["data/", ""], nfiles=4)),
 ("fineweb_edu_c", 150_000_000, pq_src(repo="HuggingFaceFW/fineweb-edu", files=["sample/10BT/001_00000.parquet"])),
 ("cosmo_v2",      150_000_000, pq_src(repo="HuggingFaceTB/smollm-corpus", prefixes=["cosmopedia-v2/"], nfiles=4)),
 ("wikipedia_b",   150_000_000, pq_src(repo="wikimedia/wikipedia", prefixes=["20231101.en/"], skip_files=1, nfiles=4)),
 ("finemath",       80_000_000, pq_src(repo="HuggingFaceTB/finemath", prefixes=["finemath-3plus/"], nfiles=3)),
 ("orca_text",     120_000_000, orca_texts),      # chat-format text from OpenOrca (GPT-3.5 file)
 ("lmsys_text",    100_000_000, lmsys_texts),     # chat-format text from LMSYS (may run out before the target; that's fine)
]
for name, target, factory in JOBS: run_source(name, factory, target)

print("\nSUMMARY"); tot = 0
for name, target, _ in JOBS:
    f = f"{OUT}/{name}.done"; t = json.load(open(f))["tokens"] if os.path.exists(f) else 0; tot += t
    print(f"  {name:16s} {t/1e6:6.0f}M tokens {'' if t else '  <-- MISSING'}")
print(f"  new total: {tot/1e6:.0f}M")
