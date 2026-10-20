"""
training_curves.py  -  Step 3b: loss and MCC per epoch, and where early stopping stops
Learning curves of the device-level models on the zero-day split (seed 0), with exactly the
settings of train_device_models.py (Adam, lr 0.005, weight decay 5e-4, dropout 0.3, class-weighted
loss). Every model is trained for the full 300 epochs so the whole curve is visible; the epoch that
early stopping keeps (lowest validation loss, patience 30) is marked on the plot.
The zero-day test MCC is logged for every epoch only to draw it - it is never used to pick a model.

Needs data_raw/nf-ton-iot-v3/node_graphs.npz.  Usage: python 3_find_hacked_devices/training_curves.py
Writes results/training_curves.csv and figures/training_curves.png.
"""

import os
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import matthews_corrcoef
from train_device_models import DATA, TRAIN, VAL, TEST, EPOCHS, PATIENCE, GNN, window_parts
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

MODELS = {"sage": "GraphSAGE", "gat": "GAT", "gcn": "GCN", "mlp": "MLP"}
COLORS = {"GraphSAGE": "#2a78d6", "GAT": "#1baf7a", "GCN": "#8a5cd6", "MLP": "#a3a29b"}

d = np.load(DATA)
X_raw, y_np, win = d["X"], d["y"].astype(np.int64), d["window"]
n_win = len(d["t_start"])
ei = torch.tensor(np.stack([np.concatenate([d["edge_src"], d["edge_dst"]]),
                            np.concatenate([d["edge_dst"], d["edge_src"]])]), dtype=torch.long)
offsets = np.concatenate([[0], np.cumsum(np.full(n_win, 50_000))])
parts = window_parts(n_win, offsets, "temporal", np.random.default_rng(0), test_start=0.6)[win]
tr, va, te = parts == TRAIN, parts == VAL, parts == TEST
known = np.isin(d["attack"], np.unique(d["attack"][tr & (y_np == 1)])) & (y_np == 1)
te = te & ~known                                    # score zero-day attackers only, as in the paper
mu, sd = X_raw[tr].mean(0), X_raw[tr].std(0) + 1e-6
x = torch.from_numpy(((X_raw - mu) / sd).astype(np.float32))
y = torch.from_numpy(y_np)
tr_t, va_t = torch.from_numpy(tr), torch.from_numpy(va)

rows = []
for kind, name in MODELS.items():
    torch.manual_seed(0)
    m = GNN(kind, x.shape[1])
    opt = torch.optim.Adam(m.parameters(), lr=0.005, weight_decay=5e-4)
    cnt = torch.bincount(y[tr_t], minlength=2).float()
    w = cnt.sum() / (2 * cnt.clamp(min=1))
    for ep in range(1, EPOCHS + 1):
        m.train()
        opt.zero_grad()
        loss = F.cross_entropy(m(x, ei)[tr_t], y[tr_t], weight=w)
        loss.backward()
        opt.step()
        m.eval()
        with torch.no_grad():
            out = m(x, ei)
            vl = F.cross_entropy(out[va_t], y[va_t], weight=w).item()
            pred = out.argmax(1).numpy()
        rows.append({"model": name, "epoch": ep, "train_loss": loss.item(), "val_loss": vl,
                     "val_mcc": matthews_corrcoef(y_np[va], pred[va]),
                     "zero_day_mcc": matthews_corrcoef(y_np[te], pred[te])})
    print(f"  {name}: done")

df = pd.DataFrame(rows)
os.makedirs("results", exist_ok=True)
df.to_csv("results/training_curves.csv", index=False)


def stop_epoch(g):
    """Epoch kept by early stopping: best validation loss before 30 epochs without improvement."""
    best, best_ep, wait = 1e9, 1, 0
    for ep, vl in zip(g.epoch, g.val_loss):
        if vl < best:
            best, best_ep, wait = vl, ep, 0
        else:
            wait += 1
            if wait >= PATIENCE:
                break
    return best_ep


matplotlib.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans"], "font.size": 8,
    "axes.edgecolor": "#c3c2b7", "axes.labelcolor": "#4a4945", "xtick.color": "#898781",
    "ytick.color": "#898781", "axes.grid": True, "grid.color": "#e6e5df", "grid.linewidth": 0.6,
    "axes.axisbelow": True, "axes.spines.top": False, "axes.spines.right": False,
    "legend.frameon": False})
fig, axes = plt.subplots(1, 3, figsize=(10, 2.9))
for name, g in df.groupby("model", sort=False):
    c, s = COLORS[name], stop_epoch(g)
    axes[0].plot(g.epoch, g.train_loss, color=c, lw=1.4, label=name)
    axes[0].plot(g.epoch, g.val_loss, color=c, lw=1.0, ls="--")
    axes[1].plot(g.epoch, g.val_mcc, color=c, lw=1.4)
    axes[2].plot(g.epoch, g.zero_day_mcc, color=c, lw=1.4)
    for ax, col in zip(axes, ("val_loss", "val_mcc", "zero_day_mcc")):
        ax.plot(s, g.loc[g.epoch == s, col].item(), "o", color=c, ms=5, mec="white", zorder=5)
axes[0].set_title("Loss (solid = training, dashed = validation)", loc="left", fontsize=8.5)
axes[1].set_title("Validation MCC (training period)", loc="left", fontsize=8.5)
axes[2].set_title("MCC on zero-day attacks (test period)", loc="left", fontsize=8.5)
for ax in axes:
    ax.set_xlabel("Epoch")
axes[0].set_ylabel("Weighted cross-entropy")
axes[1].set_ylabel("MCC")
axes[0].legend(loc="upper right", fontsize=7.5)
fig.text(0.5, -0.04, "Dots: the epoch kept by early stopping (lowest validation loss).",
         ha="center", fontsize=7.5, color="#4a4945")
fig.tight_layout()
os.makedirs("figures", exist_ok=True)
fig.savefig("figures/training_curves.png", dpi=220, bbox_inches="tight", facecolor="white")
print("  results/training_curves.csv\n  figures/training_curves.png")
