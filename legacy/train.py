"""Reconstructed PyTorch training loop. The original Kaggle trainer was unavailable."""
import argparse
from dataclasses import asdict
from pathlib import Path
import numpy as np
import torch
from model import Config, EttuBrute

parser = argparse.ArgumentParser()
parser.add_argument("checkpoint", help="Trusted checkpoint containing config and model_state_dict")
parser.add_argument("data", help="Packed token stream (.npy) or v4 chat pairs (.npz)")
parser.add_argument("--steps", type=int, default=100)
parser.add_argument("--batch", type=int, default=2)
parser.add_argument("--lr", type=float, default=2e-5)
parser.add_argument("--out", default="continued.pt")
args = parser.parse_args()
if Path(args.out).exists() or min(args.steps, args.batch) < 1:
    parser.error("Use a fresh output path and positive batch and step counts")
ck = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
cfg = Config(**ck["config"])
net = EttuBrute(cfg)
net.load_state_dict(ck["model_state_dict"])
del ck
device = "cuda" if torch.cuda.is_available() else "cpu"
net.to(device).train()
opt = torch.optim.AdamW(net.parameters(), lr=args.lr)
data = np.load(args.data, mmap_mode="r", allow_pickle=False)
rng = np.random.default_rng(cfg.seed)
if isinstance(data, np.lib.npyio.NpzFile):
    X, Y = data["Xtr"], data["Ytr"]
    if X.shape != Y.shape or X.shape[1] > cfg.block_size:
        raise ValueError("Check the paired data shape and checkpoint context length")
    def batch():
        i = rng.integers(len(X), size=args.batch)
        return X[i], Y[i]
else:
    stream = data.reshape(-1)
    def batch():
        i = rng.integers(len(stream)-cfg.block_size, size=args.batch)
        z = np.stack([stream[j:j+cfg.block_size+1] for j in i])
        return z[:, :-1], z[:, 1:]
for step in range(args.steps):
    x, y = [torch.as_tensor(a.astype(np.int64), device=device) for a in batch()]
    opt.zero_grad(set_to_none=True)
    _, loss = net(x, y)
    if not torch.isfinite(loss):
        raise ValueError("Non-finite loss")
    loss.backward()
    torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
    opt.step()
    if step % 10 == 0:
        print(step, loss.item())
with open(args.out, "xb") as out:
    torch.save(dict(config=asdict(cfg), model_state_dict=net.state_dict()), out)
