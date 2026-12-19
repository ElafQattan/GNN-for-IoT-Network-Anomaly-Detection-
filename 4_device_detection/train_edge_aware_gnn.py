"""
Two changes aimed at zero-day detection with GNNs, tested on the zero-day split (first 60% of the traffic
for training, only normal devices and unseen attack types scored):

1. Edge-aware GNN. The device graphs keep only who talks to whom; the flow features are averaged inside
   each device. Here every message from a neighbour j to a device i also carries the features of the
   connection between them (mean of the flows i -> j and j -> i, and their counts; build_edge_features.py),
   as in GINE / E-GraphSAGE. An attacker surrounded by normal devices (heterophily) still receives its
   own attack connections in every message. The device's own features stay in a separate channel (as in
   SepGNN), and the messages are combined with mean AND max, so one attack connection is not averaged away.

2. Leave-one-attack-type-out threshold (LOAO). With heavy class weights a model trained on known attacks
   raises many false alarms at the usual threshold 0.5, and normal validation cannot say which threshold
   suits attack types that were never seen. With LOAO, each attack type seen in training is held out in turn:
   the model is trained (with the usual early stopping) without it, and scores the held-out attackers and the
   normal validation devices. The threshold with the best mean MCC over all held-out types is the one that
   generalises best to a new attack type. The final model is trained on all training devices as usual and
   uses that threshold. The test windows are never used for any choice.

Models: GraphSAGE, SepGNN, MLP (same as train_device_models.py) and the edge-aware GNN, each with the
threshold 0.5, the threshold that is best on the normal validation windows, and the LOAO threshold.
92 device features, 4 seeds.

Option: --log-features --class-weight-power 0 (log1p of the heavy-tailed counts and bytes, plain cross-entropy):
the balanced class weights push every score up and cause most of the false alarms on unseen attacks.

Usage: python 4_device_detection/train_edge_aware_gnn.py [--protocol random --tag random]
         [--log-features --class-weight-power 0 --no-loao --tag zd60_log]
         [--graphs data_raw/nf-ton-iot-v3/node_graphs.npz] [--edges data_raw/nf-ton-iot-v3/edge_features.npz]
Output: 4_device_detection/results/edge_aware_gnn_zd60.csv (4_device_detection/results/edge_aware_gnn_random.csv with --tag random)
"""

import argparse
import copy
import os
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.utils import scatter

from train_device_models import GNN, window_parts, metrics, TRAIN, VAL, TEST

TON = os.path.join("data_raw", "nf-ton-iot-v3")
SEEDS, EPOCHS, PATIENCE, LR, WD = 4, 300, 30, 0.005, 5e-4


class EdgeAwareGNN(nn.Module):
    """Own-feature channel + two edge-aware message layers (messages = neighbour state + connection features)."""

    def __init__(self, f_in, f_edge, hidden=64, dropout=0.3):
        super().__init__()
        hh = hidden // 2
        self.dropout = dropout
        self.ego1, self.ego2 = nn.Linear(f_in, hh), nn.Linear(hh, hh)
        self.n1, self.e1 = nn.Linear(f_in, hh), nn.Linear(f_edge, hh)
        self.n2, self.e2 = nn.Linear(2 * hh, hh), nn.Linear(f_edge, hh)
        self.out = nn.Linear(hh + 4 * hh, 2)

    @staticmethod
    def aggregate(m, dst, n):
        return torch.cat([scatter(m, dst, 0, dim_size=n, reduce="mean"),
                          scatter(m, dst, 0, dim_size=n, reduce="max")], 1)

    def forward(self, x, ei, ea):
        drop = lambda t: F.dropout(t, self.dropout, self.training)
        src, dst = ei
        n = x.shape[0]
        ego = F.relu(self.ego2(drop(F.relu(self.ego1(x)))))                    # own features only
        h1 = self.aggregate(F.relu(self.n1(x)[src] + self.e1(ea)), dst, n)      # 1-hop: neighbour + connection
        h2 = self.aggregate(F.relu(self.n2(drop(h1))[src] + self.e2(ea)), dst, n)   # 2-hop
        return self.out(drop(torch.cat([ego, h1, h2], 1)))


def make_model(kind, f_in, f_edge):
    return EdgeAwareGNN(f_in, f_edge) if kind == "edge" else GNN(kind, f_in)


def run(model, x, ei, ea):
    return model(x, ei, ea) if isinstance(model, EdgeAwareGNN) else model(x, ei)


WPOW = 1.0   # class-weight power: 1 = balanced weights, 0 = no class weights (--class-weight-power)


def weights(y, mask):
    cnt = torch.bincount(y[mask], minlength=2).float()
    return (cnt.sum() / (2 * cnt.clamp(min=1))) ** WPOW


def fit(kind, x, ei, ea, y, tr, va, seed, epochs=None):
    """Train with early stopping on `va` (epochs=None), or for a fixed number of epochs. Returns model, best epoch."""
    torch.manual_seed(seed)
    m = make_model(kind, x.shape[1], ea.shape[1])
    opt = torch.optim.Adam(m.parameters(), lr=LR, weight_decay=WD)
    w = weights(y, tr)
    best, state, best_ep, wait = 1e9, None, 0, 0
    for ep in range(1, (epochs or EPOCHS) + 1):
        m.train()
        opt.zero_grad()
        F.cross_entropy(run(m, x, ei, ea)[tr], y[tr], weight=w).backward()
        opt.step()
        if epochs:
            continue
        m.eval()
        with torch.no_grad():
            vl = F.cross_entropy(run(m, x, ei, ea)[va], y[va], weight=w).item()
        if vl < best:
            best, state, best_ep, wait = vl, copy.deepcopy(m.state_dict()), ep, 0
        else:
            wait += 1
            if wait >= PATIENCE:
                break
    if state is not None:
        m.load_state_dict(state)
    else:
        best_ep = epochs
    m.eval()
    return m, best_ep


GRID = np.round(np.arange(0.05, 0.996, 0.01), 2)


def mcc_at(yt, p, t):
    pred = p >= t
    tp, fp = float((pred & (yt == 1)).sum()), float((pred & (yt == 0)).sum())
    fn, tn = float((~pred & (yt == 1)).sum()), float((~pred & (yt == 0)).sum())
    den = np.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    return (tp * tn - fp * fn) / den if den > 0 else 0.0


def best_threshold(pairs):
    """Threshold on GRID with the best mean MCC over the (labels, scores) pairs."""
    curve = np.array([np.mean([mcc_at(yt, p, t) for yt, p in pairs]) for t in GRID])
    return float(GRID[int(curve.argmax())])


def at_threshold(p, t):
    """Monotone rescaling that maps threshold t to 0.5, so metrics() (threshold 0.5) scores p >= t."""
    return np.where(p >= t, 0.5 + 0.5 * (p - t) / (1 - t), 0.5 * p / t)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--graphs", default=os.path.join(TON, "node_graphs.npz"))
    ap.add_argument("--edges", default=os.path.join(TON, "edge_features.npz"))
    ap.add_argument("--seeds", type=int, nargs="+", default=list(range(SEEDS)), help="seed numbers")
    ap.add_argument("--models", nargs="+", default=["sage", "sep", "mlp", "edge"])
    ap.add_argument("--tag", default="zd60")
    ap.add_argument("--protocol", default="temporal", choices=["temporal", "random"], help="random = known attacks, no LOAO")
    ap.add_argument("--log-features", action="store_true", help="log1p of the (non-negative) device and connection features")
    ap.add_argument("--class-weight-power", type=float, default=1.0, help="0 = plain cross-entropy")
    ap.add_argument("--no-loao", action="store_true")
    args = ap.parse_args()
    global WPOW
    WPOW = args.class_weight_power

    g, e = np.load(args.graphs), np.load(args.edges)
    X_raw, y_np, win, atk = g["X"], g["y"].astype(np.int64), g["window"], g["attack"]
    if args.log_features:
        X_raw = np.log1p(X_raw)
    names = [str(a) for a in g["attack_names"]]
    n_win = len(g["t_start"])
    flow_offsets = np.concatenate([[0], np.cumsum(np.full(n_win, 50_000))])
    es, ed, ew = g["edge_src"], g["edge_dst"], g["edge_window"]
    ei = torch.tensor(np.stack([np.concatenate([es, ed]), np.concatenate([ed, es])]), dtype=torch.long)
    # message j -> i, seen from the receiving device i: [flows i sent to j, flows j sent to i, both counts]
    fwd, bwd = e["fwd"], e["bwd"]
    if args.log_features:
        fwd, bwd = np.log1p(np.clip(fwd, 0, None)), np.log1p(np.clip(bwd, 0, None))
    lf, lb = np.log1p(e["n_fwd"])[:, None], np.log1p(e["n_bwd"])[:, None]
    ea_raw = np.vstack([np.hstack([bwd, fwd, lb, lf]),          # first half: j = edge_src, i = edge_dst
                        np.hstack([fwd, bwd, lf, lb])]).astype(np.float32)
    ew2 = np.concatenate([ew, ew])
    y = torch.from_numpy(y_np)
    label = {"sage": "GraphSAGE", "sep": "SepGNN", "mlp": "MLP", "edge": "Edge-aware GNN"}
    rows = []
    for seed in args.seeds:
        parts_w = window_parts(n_win, flow_offsets, args.protocol, np.random.default_rng(seed), 0.6)
        parts = parts_w[win]
        tr, va, te = parts == TRAIN, parts == VAL, parts == TEST
        seen = sorted(set(atk[tr & (y_np == 1)].tolist()))                  # as in train_device_models.py
        te = te & ~((y_np == 1) & np.isin(atk, seen)) if args.protocol == "temporal" else te   # unseen types + normal
        mu, sd = X_raw[tr].mean(0), X_raw[tr].std(0) + 1e-6
        x = torch.from_numpy(((X_raw - mu) / sd).astype(np.float32))
        etr = parts_w[ew2] == TRAIN
        emu, esd = ea_raw[etr].mean(0), ea_raw[etr].std(0) + 1e-6
        ea = torch.from_numpy(((ea_raw - emu) / esd).astype(np.float32))
        # LOAO: every attack type seen in training is held out in turn
        trained_types = sorted(set(atk[tr & (y_np == 1)].tolist()), key=lambda c: -int((tr & (atk == c)).sum()))
        folds = []
        for hold in trained_types:
            is_hold = (y_np == 1) & (atk == hold)
            folds.append((tr & ~is_hold, va & ~is_hold, (va & (y_np == 0)) | ((tr | va) & is_hold)))
        T = lambda a: torch.from_numpy(a)
        for kind in args.models:
            pairs = []
            for f_tr, f_va, f_sc in (folds if args.protocol == "temporal" and not args.no_loao else []):
                fm, _ = fit(kind, x, ei, ea, y, T(f_tr), T(f_va), seed)
                with torch.no_grad():
                    fp_ = torch.softmax(run(fm, x, ei, ea), 1)[:, 1].numpy()
                pairs.append((y_np[f_sc], fp_[f_sc]))
            t_loao = best_threshold(pairs) if pairs else None
            m, ep = fit(kind, x, ei, ea, y, T(tr), T(va), seed)
            with torch.no_grad():
                p = torch.softmax(run(m, x, ei, ea), 1)[:, 1].numpy()
            t_val = best_threshold([(y_np[va], p[va])])
            for mode, t in [c for c in (("standard", 0.5), ("val threshold", t_val), ("LOAO", t_loao)) if c[1] is not None]:
                r = metrics(y_np[te], at_threshold(p[te], t))
                yt, pr = y_np[te], p[te] >= t
                rows.append({"seed": seed, "model": label[kind], "validation": mode, "threshold": t, "epochs": ep,
                             "held_out_types": "+".join(names[c] for c in trained_types) if mode == "LOAO" else "",
                             **r,
                             "tp": int((pr & (yt == 1)).sum()), "fp": int((pr & (yt == 0)).sum()),
                             "fn": int((~pr & (yt == 1)).sum()), "tn": int((~pr & (yt == 0)).sum())})
                print(f"seed {seed} {label[kind]:<15} {mode:<13} t={t:.2f} epochs {ep:>3}  MCC {r['mcc']:.3f}  "
                      f"recall {r['recall']:.3f}  false alarms {r['fpr']:.4f}", flush=True)

    res = pd.DataFrame(rows)
    os.makedirs("4_device_detection/results", exist_ok=True)
    out = f"4_device_detection/results/edge_aware_gnn_{args.tag}.csv"
    res.to_csv(out, index=False)
    print(f"\n=== {'zero-day' if args.protocol == 'temporal' else 'known attacks'}, mean of seeds ===")
    print(res.groupby(["model", "validation"])[["accuracy", "precision", "recall", "f1", "fpr", "mcc"]]
          .agg(["mean", "std"]).round(4).to_string())
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
