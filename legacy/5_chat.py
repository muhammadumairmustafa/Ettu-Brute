# ETTU BRUTE | Step 5: talk to the model (one cell; Colab GPU/CPU or Kaggle GPU, run interactively, not "Save & Run All")
# Features: history window, "Notes:" long-term memory (auto-extracted + manual), improved sampler.
# Commands: /reset (clear history)  /notes  /note <sentence>  /forget  /set <name> <value>  /quit
import os, re, glob, time, shutil
import torch, torch.nn as nn, torch.nn.functional as F
from dataclasses import dataclass
from tokenizers import Tokenizer

if os.path.exists("/var/colab/hostname"):         # true only on real Colab
    from google.colab import drive
    if not os.path.ismount("/content/drive"):
        drive.mount("/content/drive")

def find(names):
    for name in names:
        for root in ["/content/drive/MyDrive/ETTU_BRUTE/run2", "/content/drive/MyDrive/ETTU_BRUTE/run_97m", "/kaggle/input", "/kaggle/working"]:
            hits = glob.glob(f"{root}/**/{name}", recursive=True)
            if hits: return hits[0]
    raise FileNotFoundError(f"none of {names} found; check the folder or attached input")
CKPT = find(["ettu_brute_97m_chat_v2.pt", "ettu_brute_97m_chat_best.pt"]); TOK = find(["ettu_brute_bpe_16k.json"])
print("model:", CKPT)

from model import Config, EttuBrute
device = "cuda" if torch.cuda.is_available() else "cpu"
tok = Tokenizer.from_file(TOK); BOS, EOS = tok.token_to_id("[BOS]"), tok.token_to_id("[EOS]")
enc = lambda s: tok.encode(s, add_special_tokens=False).ids
ck = torch.load(CKPT, map_location="cpu", weights_only=True)
cfg = Config(**ck["config"]); cfg.dropout = 0.0
model = EttuBrute(cfg).to(device); model.load_state_dict(ck["model_state_dict"]); model.eval()
print(f"loaded {sum(p.numel() for p in model.parameters()):,} parameters on {device}")

S = dict(temperature=0.7, top_k=50, top_p=0.95, min_p=0.05, rep_penalty=1.1, ngram=6, max_new=250, hist=4)

@torch.no_grad()
def generate_ids(ids):
    x = torch.tensor([ids], device=device); gen = []
    for i in range(int(S["max_new"])):
        with torch.autocast("cuda", dtype=torch.float16, enabled=(device == "cuda")):
            logits, _ = model(x[:, -cfg.block_size:])
        lg = logits[0, -1].float()
        if S["rep_penalty"] != 1.0 and gen:
            idx = torch.tensor(sorted(set(gen[-96:])), device=device); vv = lg[idx]
            lg[idx] = torch.where(vv > 0, vv / S["rep_penalty"], vv * S["rep_penalty"])
        lg = lg / S["temperature"]
        n = int(S["ngram"])
        if n and len(gen) >= n - 1:
            pre = tuple(gen[-(n - 1):])
            for t in {gen[j + n - 1] for j in range(len(gen) - n + 1) if tuple(gen[j:j + n - 1]) == pre}: lg[t] = -float("inf")
        if int(S["top_k"]): kv, _ = torch.topk(lg, int(S["top_k"])); lg[lg < kv[-1]] = -float("inf")
        p = F.softmax(lg, -1)
        if S["min_p"]: p[p < S["min_p"] * p.max()] = 0
        sp, si = torch.sort(p, descending=True); sp[(sp.cumsum(0) - sp) > S["top_p"]] = 0; sp = sp / sp.sum()
        nxt = si[torch.multinomial(sp, 1)].item()
        if nxt == EOS: break
        gen.append(nxt); x = torch.cat([x, torch.tensor([[nxt]], device=device)], 1)
        if i % 8 == 7 and "User:" in tok.decode(gen[-10:]): break
    return tok.decode(gen, skip_special_tokens=True).split("User:")[0].strip()

def build_prompt(history, msg, notes, budget):
    head = [BOS] + (enc("Notes: " + notes + "\n") if notes else [])
    parts = [enc(f"User: {u}\nAssistant:") + (enc(" " + a) + [EOS] if a is not None else []) for u, a in history + [(msg, None)]]
    while len(parts) > 1 and len(head) + sum(map(len, parts)) > budget: parts.pop(0)
    ids = head + [t for p in parts for t in p]
    return ids if len(ids) <= budget else head + ids[-(budget - len(head)):]

# notes: sentence templates MUST match the training data (2_build_chat_v4.py)
NOTE_RULES = [("name", r"\b(?:my name is|call me)\s+([A-Za-z][A-Za-z'-]{1,20})", "The user's name is {}.", str.title),
              ("city", r"\bi live in\s+([A-Za-z][A-Za-z .'-]{1,30}?)(?:[.,!?]|$|\s+and\b)", "The user lives in {}.", str.title),
              ("color", r"\bmy fav(?:ou?rite)? colou?r is\s+([a-z]+)", "The user's favorite color is {}.", str.lower),
              ("job", r"\bi work as\s+((?:a|an)\s+[a-z ]{2,25}?)(?:[.,!?]|$|\s+and\b)", "The user works as {}.", str.lower)]
notes = {}
def update_notes(msg):
    for key, pat, tmpl, fmt in NOTE_RULES:
        m = re.search(pat, msg, re.I)
        if m: notes[key] = tmpl.format(fmt(m.group(1).strip())); print(f"   (noted: {notes[key]})")
notes_str = lambda: " ".join(notes.values())

history = []
print("\nChat with ETTU BRUTE.  Commands: /reset /notes /note <sentence> /forget /set <name> <value> /quit\nsettings:", S)
while True:
    try: msg = input("\nYou: ").strip()
    except (EOFError, KeyboardInterrupt): break
    if not msg: continue
    if msg == "/quit": break
    if msg == "/reset": history = []; print("(history cleared)"); continue
    if msg == "/forget": notes.clear(); print("(notes cleared)"); continue
    if msg == "/notes": print("notes:", notes_str() or "(none)"); continue
    if msg.startswith("/note "): notes[f"manual{len(notes)}"] = msg[6:].strip(); print("notes:", notes_str()); continue
    if msg.startswith("/set "):
        try: _, k, val = msg.split(); S[k] = type(S[k])(val); print("settings:", S)
        except Exception: print("usage: /set temperature 0.5   (names:", list(S), ")")
        continue
    h = history[-int(S["hist"]):] if int(S["hist"]) > 0 else []
    ids = build_prompt(h, msg, notes_str(), 512 - int(S["max_new"]))
    t0 = time.time(); reply = generate_ids(ids)
    print(f"ETTU: {reply}\n({time.time() - t0:.1f}s)")
    history.append((msg, reply)); update_notes(msg)       # notes updated AFTER the reply, matching how it was trained
print("bye")
