"""
Two more ways to detect compromised devices (92 device features, NF-ToN-IoT-v3).

1. Multi-class classification: the model names the attack type (normal + 9 types) instead of only
   normal / attack. Known-attack test (random split by window): accuracy and F1 per type.
   Zero-day test (first 60% for training): the model can only answer with types it has seen, so a device
   counts as flagged when it is given ANY attack type; scored on normal + unseen-type devices (MCC).
   Models: XGBoost, MLP, GraphSAGE.

2. Anomaly detection: trained on NORMAL devices only, so no attack type is ever needed.
   Isolation Forest (anomaly score) and an autoencoder (reconstruction error, 92 -> 32 -> 8 -> 32 -> 92).
   Threshold = 99th percentile of the score of the normal VALIDATION devices (about 1% false alarms
   expected); the test is never used to choose it. Zero-day test, same split as train_device_models.py.

Usage:  python 4_device_detection/multiclass_and_anomaly.py [--graphs data_raw/nf-ton-iot-v3/node_graphs.npz]
Output: 4_device_detection/results/multiclass.csv, multiclass_per_type.csv, anomaly_detection.csv
"""

import argparse
import copy
import os
import sys
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.ensemble import IsolationForest
from sklearn.metrics import (accuracy_score, f1_score, matthews_corrcoef, precision_recall_fscore_support,
                             average_precision_score, roc_auc_score)
from torch_geometric.nn import SAGEConv
from xgboost import XGBClassifier

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train_device_models import TRAIN, VAL, TEST, window_parts      # noqa: E402

SEEDS = 4


class Net(nn.Module):
    """MLP or GraphSAGE with n_out scores (normal + attack types)."""
    def __init__(self, kind, f_in, n_out, hidden=64):
        super().__init__()
        self.kind = kind
        if kind == "sage":
            self.l1, self.l2 = SAGEConv(f_in, hidden), SAGEConv(hidden, n_out)
        else:
            self.l1, self.l2 = nn.Linear(f_in, hidden), nn.Linear(hidden, n_out)

    def forward(self, x, ei):
        if self.kind == "sage":
            return self.l2(F.dropout(F.relu(self.l1(x, ei)), 0.3, self.training), ei)
        return self.l2(F.dropout(F.relu(self.l1(x)), 0.3, self.training))


def train_net(kind, x, ei, y, tr, va, n_out, seed, epochs=300, patience=30):
    torch.manual_seed(seed)
    m = Net(kind, x.shape[1], n_out)
    opt = torch.optim.Adam(m.parameters(), lr=0.005, weight_decay=5e-4)
    cnt = torch.bincount(y[tr], minlength=n_out).float()
    w = torch.where(cnt > 0, cnt.sum() / (n_out * cnt.clamp(min=1)), torch.zeros_like(cnt))   # balanced weights
    best, state, wait = 1e9, None, 0
    for _ in range(epochs):
        m.train(); opt.zero_grad()
        F.cross_entropy(m(x, ei)[tr], y[tr], weight=w).backward(); opt.step()
        m.eval()
        with torch.no_grad():
            vl = F.cross_entropy(m(x, ei)[va], y[va], weight=w).item()
        if vl < best:
            best, state, wait = vl, copy.deepcopy(m.state_dict()), 0
        else:
            wait += 1
            if wait >= patience:
                break
    m.load_state_dict(state); m.eval()
    with torch.no_grad():
        return torch.softmax(m(x, ei), 1).numpy()


class AE(nn.Module):
    def __init__(self, f_in):
        super().__init__()
        self.enc = nn.Sequential(nn.Linear(f_in, 32), nn.ReLU(), nn.Linear(32, 8))
        self.dec = nn.Sequential(nn.ReLU(), nn.Linear(8, 32), nn.ReLU(), nn.Linear(32, f_in))

    def forward(self, x):
        return self.dec(self.enc(x))


def train_ae(x, tr, va, seed, epochs=500, patience=30):
    torch.manual_seed(seed)
    m = AE(x.shape[1])
    opt = torch.optim.Adam(m.parameters(), lr=0.001)
    best, state, wait = 1e9, None, 0
    for _ in range(epochs):
        m.train(); opt.zero_grad()
        F.mse_loss(m(x[tr]), x[tr]).backward(); opt.step()
        m.eval()
        with torch.no_grad():
            vl = F.mse_loss(m(x[va]), x[va]).item()
        if vl < best:
            best, state, wait = vl, copy.deepcopy(m.state_dict()), 0
        else:
            wait += 1
            if wait >= patience:
                break
    m.load_state_dict(state); m.eval()
    with torch.no_grad():
        return ((m(x) - x) ** 2).mean(1).numpy()             # reconstruction error per device


def binary_metrics(yt, flag, score=None):
    pr, rc, f1, _ = precision_recall_fscore_support(yt, flag, average="binary", zero_division=0)
    out = {"accuracy": accuracy_score(yt, flag), "precision": pr, "recall": rc, "f1": f1,
           "fpr": float(flag[yt == 0].mean()), "mcc": matthews_corrcoef(yt, flag)}
    if score is not None:
        out.update({"pr_auc": average_precision_score(yt, score), "roc_auc": roc_auc_score(yt, score)})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--graphs", default=os.path.join("data_raw", "nf-ton-iot-v3", "node_graphs.npz"))
    ap.add_argument("--seeds", type=int, default=SEEDS)
    args = ap.parse_args()
    d = np.load(args.graphs)
    X_raw, y_np, win, atk = d["X"], d["y"].astype(np.int64), d["window"], d["attack"]
    names = [str(a) for a in d["attack_names"]]
    n_win = len(d["t_start"])
    offsets = np.concatenate([[0], np.cumsum(np.full(n_win, 50_000))])
    ei = torch.tensor(np.stack([np.concatenate([d["edge_src"], d["edge_dst"]]),
                                np.concatenate([d["edge_dst"], d["edge_src"]])]), dtype=torch.long)
    # multi-class label: 0 = normal, 1..9 = attack types (in the order of attack_names, Benign skipped)
    types = [i for i, n in enumerate(names) if n != "Benign"]
    to_cls = {c: k + 1 for k, c in enumerate(types)}
    cls_names = ["normal"] + [names[c] for c in types]
    ymc = np.array([0 if a < 0 else to_cls[int(a)] for a in atk], dtype=np.int64)
    n_out = len(cls_names)
    mc_rows, type_rows, an_rows = [], [], []

    for seed in range(args.seeds):
        for protocol in ("random", "temporal"):
            parts = window_parts(n_win, offsets, protocol, np.random.default_rng(seed), 0.6)[win]
            tr, va, te = parts == TRAIN, parts == VAL, parts == TEST
            seen = set(ymc[tr & (y_np == 1)].tolist())
            if protocol == "temporal":
                te = te & ~((y_np == 1) & np.isin(ymc, list(seen)))     # normal + unseen types
            mu, sd = X_raw[tr].mean(0), X_raw[tr].std(0) + 1e-6
            Xn = ((X_raw - mu) / sd).astype(np.float32)
            x = torch.from_numpy(Xn)

            # ---------- 1. multi-class ----------
            probs = {}
            for name, kind in (("MLP", "mlp"), ("GraphSAGE", "sage")):
                probs[name] = train_net(kind, x, ei, torch.from_numpy(ymc), torch.from_numpy(tr),
                                        torch.from_numpy(va), n_out, seed)
            # XGBoost needs consecutive labels: only the classes present in training
            present = np.unique(ymc[tr])
            remap = {c: i for i, c in enumerate(present)}
            ytr = np.array([remap[c] for c in ymc[tr]])
            cw = len(ytr) / (len(present) * np.bincount(ytr))
            xgb = XGBClassifier(n_estimators=600, max_depth=6, learning_rate=0.05, subsample=0.8,
                                colsample_bytree=0.8, tree_method="hist", objective="multi:softprob",
                                n_jobs=-1, random_state=seed)
            xgb.fit(Xn[tr], ytr, sample_weight=cw[ytr])
            P = np.zeros((len(ymc), n_out), np.float32)
            P[:, present] = xgb.predict_proba(Xn)
            probs["XGBoost"] = P
            for name, P in probs.items():
                pred = P.argmax(1)
                yt, pt = ymc[te], pred[te]
                row = {"protocol": protocol, "seed": seed, "model": name}
                if protocol == "random":
                    row.update({"type_accuracy": accuracy_score(yt, pt),
                                "macro_f1": f1_score(yt, pt, average="macro", labels=np.unique(yt), zero_division=0)})
                    for c in np.unique(yt):
                        type_rows.append({"seed": seed, "model": name, "type": cls_names[c],
                                          "devices": int((yt == c).sum()),
                                          "f1": f1_score(yt == c, pt == c, zero_division=0)})
                row.update(binary_metrics((yt > 0).astype(int), (pt > 0).astype(int)))   # any attack type = alert
                mc_rows.append(row)

            # ---------- 2. anomaly detection (zero-day only) ----------
            if protocol == "temporal":
                ntr, nva = tr & (y_np == 0), va & (y_np == 0)                 # NORMAL devices only
                iso = IsolationForest(n_estimators=200, random_state=seed, n_jobs=-1).fit(Xn[ntr])
                scores = {"Isolation Forest": -iso.score_samples(Xn),
                          "Autoencoder": train_ae(x, torch.from_numpy(ntr), torch.from_numpy(nva), seed)}
                for name, s in scores.items():
                    thr = np.percentile(s[nva], 99)                            # from validation normals
                    yt = y_np[te]
                    an_rows.append({"seed": seed, "model": name, "threshold": thr,
                                    **binary_metrics(yt, (s[te] >= thr).astype(int), s[te])})
            print(f"seed {seed} {protocol}: done", flush=True)

        os.makedirs("4_device_detection/results", exist_ok=True)
        pd.DataFrame(mc_rows).to_csv("4_device_detection/results/multiclass.csv", index=False)
        pd.DataFrame(type_rows).to_csv("4_device_detection/results/multiclass_per_type.csv", index=False)
        pd.DataFrame(an_rows).to_csv("4_device_detection/results/anomaly_detection.csv", index=False)

    mc, ty, an = pd.DataFrame(mc_rows), pd.DataFrame(type_rows), pd.DataFrame(an_rows)
    print("\n=== MULTI-CLASS, known attacks (random split) ===")
    print(mc[mc.protocol == "random"].groupby("model")[["type_accuracy", "macro_f1", "mcc"]].mean().round(3).to_string())
    print("\nF1 per attack type (known attacks):")
    print(ty.pivot_table(index="type", columns="model", values="f1").round(2).to_string())
    print("\n=== MULTI-CLASS on zero-day (any attack type = alert) ===")
    print(mc[mc.protocol == "temporal"].groupby("model")[["recall", "fpr", "mcc"]].mean().round(3).to_string())
    print("\n=== ANOMALY DETECTION on zero-day (trained on normal devices only) ===")
    print(an.groupby("model")[["precision", "recall", "fpr", "mcc", "pr_auc", "roc_auc"]].mean().round(3).to_string())
    print("Saved: 4_device_detection/results/multiclass.csv, multiclass_per_type.csv, anomaly_detection.csv")


if __name__ == "__main__":
    main()
