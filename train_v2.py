import os
import gc
import json
import time
import queue
import pickle
import threading
import subprocess
from dataclasses import dataclass

import numpy as np
import jax
import jax.numpy as jnp
from jax.sharding import Mesh, PartitionSpec as P, NamedSharding
from flax import nnx
import optax
from safetensors.numpy import save_file, load_file
from datasets import load_dataset, interleave_datasets
from transformers import AutoTokenizer
from huggingface_hub import login

# ==============================================================================
# 1. RUN CONFIG & AUTH (15-HOUR TOTAL TARGET ACROSS KAGGLE TPU SESSIONS)
# ==============================================================================
SMOKE = os.getenv("FULL_RUN") != "1"                        # Set True only for a short 40-step smoke test
PHASE = "stable"                     # "stable" for main run, "decay" for final annealing
TOTAL_TARGET_HOURS = 15.0            # Total desired training hours across sessions
SESSION_MAX_HOURS = 8.2              # Safe inside Kaggle's 9h single-session cap
SAVE_EVERY_MIN = 30.0
LOCAL_CKPT = os.environ.get("LOCAL_CKPT", "./ckpt_v2")
os.makedirs(LOCAL_CKPT, exist_ok=True)

devices = jax.devices()
N_DEV = len(devices)
print(f"JAX devices ({N_DEV}): {devices[0].device_kind}")

# ==============================================================================
# 2. MODEL CONFIG & ARCHITECTURE (~298.4M PARAMS)
# ==============================================================================
@dataclass
class Config:
   vocab_size: int = 49152
   seq_len: int = 2048
   n_layers: int = 22
   d_model: int = 1024
   n_heads: int = 16
   n_kv_heads: int = 4
   d_ff: int = 2816
   nope_every: int = 4
   rope_theta: float = 10000.0
   z_loss_weight: float = 1e-4

CFG = Config()

def precompute_rope(seq_len: int, head_dim: int, theta: float = 10000.0):
   freqs = 1.0 / (theta ** (jnp.arange(0, head_dim, 2, dtype=jnp.float32) / head_dim))
   t = jnp.arange(seq_len, dtype=jnp.float32)
   angles = jnp.outer(t, freqs)
   return jnp.cos(angles)[None, :, None, :], jnp.sin(angles)[None, :, None, :]

def apply_rope(x, cos, sin):
   xf = x.astype(jnp.float32)
   x1, x2 = xf[..., ::2], xf[..., 1::2]
   o1 = x1 * cos - x2 * sin
   o2 = x1 * sin + x2 * cos
   return jnp.stack([o1, o2], axis=-1).reshape(x.shape).astype(x.dtype)

class RMSNorm(nnx.Module):
   def __init__(self, dim: int, eps: float = 1e-6):
       self.eps = eps
       self.scale = nnx.Param(jnp.ones((dim,), dtype=jnp.float32))

   def __call__(self, x):
       xf = x.astype(jnp.float32)
       inv_rms = jax.lax.rsqrt(jnp.mean(xf * xf, axis=-1, keepdims=True) + self.eps)
       return (xf * inv_rms * self.scale[...]).astype(x.dtype)

class GQAAttention(nnx.Module):
   def __init__(self, cfg: Config, use_rope: bool, rngs: nnx.Rngs):
       self.n_heads = cfg.n_heads
       self.n_kv_heads = cfg.n_kv_heads
       self.head_dim = cfg.d_model // cfg.n_heads
       self.use_rope = use_rope

       init = nnx.initializers.normal(stddev=0.02)
       self.wq = nnx.Linear(cfg.d_model, cfg.n_heads * self.head_dim, use_bias=False, kernel_init=init, dtype=jnp.bfloat16, param_dtype=jnp.float32, rngs=rngs)
       self.wk = nnx.Linear(cfg.d_model, cfg.n_kv_heads * self.head_dim, use_bias=False, kernel_init=init, dtype=jnp.bfloat16, param_dtype=jnp.float32, rngs=rngs)
       self.wv = nnx.Linear(cfg.d_model, cfg.n_kv_heads * self.head_dim, use_bias=False, kernel_init=init, dtype=jnp.bfloat16, param_dtype=jnp.float32, rngs=rngs)
       self.wo = nnx.Linear(cfg.d_model, cfg.d_model, use_bias=False, kernel_init=nnx.initializers.normal(stddev=0.02 / np.sqrt(2 * cfg.n_layers)), dtype=jnp.bfloat16, param_dtype=jnp.float32, rngs=rngs)

       self.q_norm = RMSNorm(self.head_dim)
       self.k_norm = RMSNorm(self.head_dim)

   def __call__(self, x, cos, sin, attn_mask):
       B, T, _ = x.shape
       q = self.wq(x).reshape(B, T, self.n_heads, self.head_dim)
       k = self.wk(x).reshape(B, T, self.n_kv_heads, self.head_dim)
       v = self.wv(x).reshape(B, T, self.n_kv_heads, self.head_dim)

       q = self.q_norm(q)
       k = self.k_norm(k)

       if self.use_rope:
           q = apply_rope(q, cos, sin)
           k = apply_rope(k, cos, sin)

       y = jax.nn.dot_product_attention(
           q.astype(jnp.bfloat16),
           k.astype(jnp.bfloat16),
           v.astype(jnp.bfloat16),
           mask=attn_mask,
       )
       return self.wo(y.reshape(B, T, -1))

class SwiGLUMLP(nnx.Module):
   def __init__(self, cfg: Config, rngs: nnx.Rngs):
       init = nnx.initializers.normal(stddev=0.02)
       out_init = nnx.initializers.normal(stddev=0.02 / np.sqrt(2 * cfg.n_layers))
       self.gate_proj = nnx.Linear(cfg.d_model, cfg.d_ff, use_bias=False, kernel_init=init, dtype=jnp.bfloat16, param_dtype=jnp.float32, rngs=rngs)
       self.up_proj   = nnx.Linear(cfg.d_model, cfg.d_ff, use_bias=False, kernel_init=init, dtype=jnp.bfloat16, param_dtype=jnp.float32, rngs=rngs)
       self.down_proj = nnx.Linear(cfg.d_ff, cfg.d_model, use_bias=False, kernel_init=out_init, dtype=jnp.bfloat16, param_dtype=jnp.float32, rngs=rngs)

   def __call__(self, x):
       return self.down_proj(nnx.silu(self.gate_proj(x)) * self.up_proj(x))

class TransformerBlock(nnx.Module):
   def __init__(self, cfg: Config, layer_idx: int, rngs: nnx.Rngs):
       use_rope = ((layer_idx + 1) % cfg.nope_every != 0)
       self.ln1 = RMSNorm(cfg.d_model)
       self.attn = GQAAttention(cfg, use_rope=use_rope, rngs=rngs)
       self.ln2 = RMSNorm(cfg.d_model)
       self.mlp = SwiGLUMLP(cfg, rngs=rngs)

   @nnx.remat
   def __call__(self, x, cos, sin, attn_mask):
       x = x + self.attn(self.ln1(x), cos, sin, attn_mask)
       x = x + self.mlp(self.ln2(x))
       return x

class EttuBruteV2(nnx.Module):
   def __init__(self, cfg: Config, rngs: nnx.Rngs):
       self.cfg = cfg
       self.token_emb = nnx.Embed(
           cfg.vocab_size, cfg.d_model,
           embedding_init=nnx.initializers.normal(stddev=0.02),
           dtype=jnp.bfloat16, param_dtype=jnp.float32, rngs=rngs
       )
       self.blocks = nnx.List([TransformerBlock(cfg, i, rngs=rngs) for i in range(cfg.n_layers)])
       self.ln_f = RMSNorm(cfg.d_model)

   def __call__(self, idx, doc_ids, cos, sin, causal_mask):
       same_doc = (doc_ids[:, :, None] == doc_ids[:, None, :])[:, None, :, :]
       attn_mask = causal_mask & same_doc

       x = self.token_emb(idx).astype(jnp.bfloat16)
       for blk in self.blocks:
           x = blk(x, cos, sin, attn_mask)
       x = self.ln_f(x)

       w_emb = self.token_emb.embedding[...].astype(jnp.float32)
       logits = jnp.matmul(x.astype(jnp.float32), w_emb.T)
       return logits

# ==============================================================================
# 3. HYBRID MUON + ADAMW OPTIMIZER & WSD SCHEDULE
# ==============================================================================
PEAK_LR = 8e-4
WARMUP_STEPS = 50 if SMOKE else 500
DECAY_STEPS = 5000

def make_schedule(start_step: int):
   if PHASE == "decay":
       return optax.linear_schedule(init_value=PEAK_LR, end_value=0.0, transition_steps=DECAY_STEPS, transition_begin=start_step)
   return optax.warmup_constant_schedule(init_value=0.0, peak_value=PEAK_LR, warmup_steps=WARMUP_STEPS)

def build_muon(sched):
   try:
       return optax.contrib.muon(learning_rate=sched, consistent_rms=0.2, weight_decay=0.1)
   except TypeError:
       return optax.contrib.muon(learning_rate=sched, weight_decay=0.1)

def make_optimizer(model: EttuBruteV2, start_step: int):
   sched = make_schedule(start_step)

   def label_fn(params):
       def _label(path, leaf):
           p = "/".join(str(k) for k in path)
           if "token_emb" in p or "embedding" in p or leaf.ndim < 2:
               return "adamw"
           return "muon"
       return jax.tree_util.tree_map_with_path(_label, params)

   tx = optax.chain(
       optax.clip_by_global_norm(1.0),
       optax.multi_transform(
           transforms={
               "muon": build_muon(sched),
               "adamw": optax.adamw(learning_rate=sched, b1=0.9, b2=0.95, weight_decay=0.0),
           },
           param_labels=label_fn,
       ),
   )
   return nnx.Optimizer(model, tx, wrt=nnx.Param)

# ==============================================================================
# 4. CHECKPOINTING (SAFETENSORS + PICKLE LOCAL ONLY)
# ==============================================================================
def flatten_state(state):
   leaves, _ = jax.tree_util.tree_flatten_with_path(state)
   out = {}
   for path, val in leaves:
       key = ".".join(str(getattr(k, "key", getattr(k, "idx", k))) for k in path)
       out[key] = np.asarray(jax.device_get(val), dtype=np.float32)
   return out

def restore_model_from_safetensors(model, path):
   loaded = load_file(path)
   state = nnx.state(model)
   def _set(path_tuple, val):
       key = ".".join(str(getattr(k, "key", getattr(k, "idx", k))) for k in path_tuple)
       return jnp.asarray(loaded[key], dtype=val.dtype)
   new_state = jax.tree_util.tree_map_with_path(_set, state)
   nnx.update(model, new_state)
   del loaded, state, new_state
   gc.collect()

def save_checkpoint(model, optimizer, step, tokens_seen, elapsed_hours_total, last_loss):
   if step <= 0:
       print("Skipping checkpoint save (0 steps completed).")
       return
   t0 = time.time()
   flat_model = flatten_state(nnx.state(model))
   save_file(flat_model, f"{LOCAL_CKPT}/model.safetensors")
   del flat_model

   opt_host = jax.device_get(nnx.state(optimizer))
   with open(f"{LOCAL_CKPT}/opt_state.pkl", "wb") as f:
       pickle.dump(opt_host, f)
   del opt_host

   with open(f"{LOCAL_CKPT}/meta.json", "w") as f:
       json.dump(
           {
               "step": step,
               "tokens_seen": tokens_seen,
               "elapsed_hours_total": round(float(elapsed_hours_total), 4),
               "last_loss": float(last_loss),
               "phase": PHASE,
               "config": CFG.__dict__,
           },
           f,
           indent=2,
       )
   gc.collect()

   print("Saved locally", LOCAL_CKPT, step)

# ==============================================================================
# 5. STREAMING PACKED DATA LOADER (LOW-MEMORY BACKGROUND PREFETCH THREAD)
# ==============================================================================
MICRO_BATCH = 4 * N_DEV
GRAD_ACCUM = 4
TOK_PER_STEP = MICRO_BATCH * GRAD_ACCUM * CFG.seq_len  # 262,144 tokens/step on 8 devices

tokenizer = AutoTokenizer.from_pretrained("HuggingFaceTB/SmolLM2-135M")
tokenizer.model_max_length = int(1e9)
EOS_ID = tokenizer.eos_token_id

def make_text_stream(seed: int):
   if SMOKE:
       ds = load_dataset("HuggingFaceFW/fineweb-edu", name="sample-10BT", split="train", streaming=True)
       return ds.select_columns(["text"]).shuffle(seed=seed, buffer_size=500)

   fw    = load_dataset("HuggingFaceFW/fineweb-edu", name="sample-100BT", split="train", streaming=True).select_columns(["text"])
   dclm  = load_dataset("mlfoundations/dclm-baseline-1.0", split="train", streaming=True).select_columns(["text"])
   cosmo = load_dataset("HuggingFaceTB/smollm-corpus", name="cosmopedia-v2", split="train", streaming=True).select_columns(["text"])
   math  = load_dataset("HuggingFaceTB/finemath", name="finemath-3plus", split="train", streaming=True).select_columns(["text"])

   ds = interleave_datasets(
       [fw, dclm, cosmo, math],
       probabilities=[0.45, 0.25, 0.20, 0.10],
       seed=seed,
       stopping_strategy="all_exhausted",
   )
   return ds.shuffle(seed=seed, buffer_size=1000)

def batch_producer(q_out: queue.Queue, stop_ev: threading.Event, seed: int):
   stream = make_text_stream(seed)
   tok_buf, doc_buf = [], []
   doc_id = 0
   needed = MICRO_BATCH * (CFG.seq_len + 1)

   for row in stream:
       if stop_ev.is_set():
           break
       text = row.get("text") or ""
       if len(text) < 50:
           continue
       ids = tokenizer.encode(text, add_special_tokens=False)
       ids.append(EOS_ID)
       tok_buf.extend(ids)
       doc_buf.extend([doc_id] * len(ids))
       doc_id = (doc_id + 1) % 65535

       while len(tok_buf) >= needed:
           chunk_t = np.array(tok_buf[:needed], dtype=np.int32).reshape(MICRO_BATCH, CFG.seq_len + 1)
           chunk_d = np.array(doc_buf[:needed], dtype=np.int32).reshape(MICRO_BATCH, CFG.seq_len + 1)
           tok_buf = tok_buf[needed:]
           doc_buf = doc_buf[needed:]
           x = chunk_t[:, :-1].copy()
           y = chunk_t[:, 1:].copy()
           d = chunk_d[:, :-1].copy()
           del chunk_t, chunk_d
           while not stop_ev.is_set():
               try:
                   q_out.put((x, y, d), timeout=1.0)
                   break
               except queue.Full:
                   continue

# ==============================================================================
# 6. SHARDING & JIT-COMPILED TRAINING STEP
# ==============================================================================
mesh = Mesh(np.array(devices), ("data",))
rep_sharding = NamedSharding(mesh, P())
data_sharding = NamedSharding(mesh, P("data"))


start_step, tokens_seen, prior_hours = 0, 0, 0.0
meta_path = f"{LOCAL_CKPT}/meta.json"
if os.path.exists(meta_path):
   meta = json.load(open(meta_path))
   start_step = meta["step"]
   tokens_seen = meta["tokens_seen"]
   prior_hours = float(meta.get("elapsed_hours_total", 0.0))
   print(f"Resuming from step {start_step} ({tokens_seen/1e9:.3f}B tokens, {prior_hours:.2f}h completed)")

remaining_hours = max(0.0, TOTAL_TARGET_HOURS - prior_hours)
this_session_hours = 0.12 if SMOKE else min(SESSION_MAX_HOURS, remaining_hours)

if not SMOKE and remaining_hours <= 0.0:
   print(f"Target of {TOTAL_TARGET_HOURS:.1f}h already reached ({prior_hours:.2f}h completed). Nothing to run.")
   raise SystemExit(0)

model = EttuBruteV2(CFG, rngs=nnx.Rngs(42))
if os.path.exists(f"{LOCAL_CKPT}/model.safetensors"):
   restore_model_from_safetensors(model, f"{LOCAL_CKPT}/model.safetensors")

n_params = sum(p.size for p in jax.tree_util.tree_leaves(nnx.state(model, nnx.Param)))
print(f"Model parameters: {n_params:,}")

optimizer = make_optimizer(model, start_step)
if os.path.exists(f"{LOCAL_CKPT}/opt_state.pkl") and PHASE != "decay" and os.getenv("TRUST_LOCAL_OPT") == "1":
   with open(f"{LOCAL_CKPT}/opt_state.pkl", "rb") as f:
       opt_loaded = pickle.load(f)
   nnx.update(optimizer, opt_loaded)
   del opt_loaded
   gc.collect()

nnx.update(model, jax.device_put(nnx.state(model), rep_sharding))
nnx.update(optimizer, jax.device_put(nnx.state(optimizer), rep_sharding))
gc.collect()

cos_table, sin_table = precompute_rope(CFG.seq_len, CFG.d_model // CFG.n_heads, CFG.rope_theta)
causal_mask = jnp.tril(jnp.ones((1, 1, CFG.seq_len, CFG.seq_len), dtype=jnp.bool_))
cos_table, sin_table, causal_mask = jax.device_put((cos_table, sin_table, causal_mask), rep_sharding)

def loss_fn(model, x, y, doc_ids, cos, sin, cmask):
   logits = model(x, doc_ids, cos, sin, cmask)
   ce = optax.softmax_cross_entropy_with_integer_labels(logits, y).mean()
   lse = jax.nn.logsumexp(logits, axis=-1)
   z_loss = CFG.z_loss_weight * jnp.mean(lse * lse)
   return ce + z_loss, ce

@nnx.jit
def train_step(model, optimizer, xs, ys, ds, cos, sin, cmask):
   grad_fn = nnx.value_and_grad(loss_fn, has_aux=True)
   total_ce = 0.0
   total_grads = None
   for i in range(GRAD_ACCUM):
       (_, ce), grads = grad_fn(model, xs[i], ys[i], ds[i], cos, sin, cmask)
       total_ce = total_ce + ce / GRAD_ACCUM
       total_grads = grads if total_grads is None else jax.tree_util.tree_map(lambda a, b: a + b, total_grads, grads)
   total_grads = jax.tree_util.tree_map(lambda g: g / GRAD_ACCUM, total_grads)
   optimizer.update(model, total_grads)
   return total_ce

# ==============================================================================
# 7. MAIN TRAINING LOOP
# ==============================================================================
q_batches = queue.Queue(maxsize=3)
stop_ev = threading.Event()
worker = threading.Thread(target=batch_producer, args=(q_batches, stop_ev, 1337 + start_step), daemon=True)
worker.start()

print(
   f"Starting {'SMOKE TEST' if SMOKE else 'PRETRAINING'} | {TOK_PER_STEP:,} tok/step | "
   f"this session: {this_session_hours:.2f}h (target total: {TOTAL_TARGET_HOURS:.1f}h)"
)
t_start = time.time()
t_last_save = t_start
t_log = t_start
step = start_step
max_steps = start_step + 40 if SMOKE else 10**9
last_loss = 0.0
total_hours_now = prior_hours

try:
   while step < max_steps and (time.time() - t_start) < this_session_hours * 3600:
       xs, ys, ds = [], [], []
       for _ in range(GRAD_ACCUM):
           while True:
               if not worker.is_alive():
                   raise RuntimeError("Data producer thread crashed — check dataset stream logs.")
               try:
                   xb, yb, db = q_batches.get(timeout=5.0)
                   break
               except queue.Empty:
                   continue
           xs.append(jax.device_put(xb, data_sharding))
           ys.append(jax.device_put(yb, data_sharding))
           ds.append(jax.device_put(db, data_sharding))
           del xb, yb, db

       ce = train_step(model, optimizer, xs, ys, ds, cos_table, sin_table, causal_mask)
       del xs, ys, ds
       step += 1
       tokens_seen += TOK_PER_STEP
       total_hours_now = prior_hours + (time.time() - t_start) / 3600.0

       if step == start_step + 1 or step % (5 if SMOKE else 20) == 0:
           last_loss = float(ce)
           gc.collect()
           now = time.time()
           dt = max(now - t_log, 1e-3)
           steps_done = 1 if step == start_step + 1 else (5 if SMOKE else 20)
           tok_s = (steps_done * TOK_PER_STEP) / dt
           print(
               f"step {step:6d} | ce {last_loss:.4f} | {tok_s/1e3:6.1f}k tok/s | "
               f"{tokens_seen/1e9:.4f}B tok | {total_hours_now:.2f}/{TOTAL_TARGET_HOURS:.1f}h"
           )
           t_log = now

       if (time.time() - t_last_save) >= SAVE_EVERY_MIN * 60:
           save_checkpoint(model, optimizer, step, tokens_seen, total_hours_now, last_loss)
           t_last_save = time.time()
finally:
   stop_ev.set()
   total_hours_now = prior_hours + (time.time() - t_start) / 3600.0
   save_checkpoint(model, optimizer, step, tokens_seen, total_hours_now, last_loss)
   print(
       f"Session finished at step {step} ({tokens_seen/1e9:.4f}B tokens, "
       f"{total_hours_now:.2f}/{TOTAL_TARGET_HOURS:.1f}h total)."
   )
