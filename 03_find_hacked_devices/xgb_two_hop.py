"""
XGBoost with and without the mean of the 2-hop (shared-neighbour) neighbours' features and the 2-hop degree appended;
same settings as threshold_baselines.py, zero-day split, thresholds 0.5 and validation.

Usage: python 03_find_hacked_devices/xgb_two_hop.py
Output: results/xgb_two_hop_zd60.csv
"""
import sys, os, numpy as np, pandas as pd, scipy.sparse as sp
sys.path.insert(0, "03_find_hacked_devices")
from xgboost import XGBClassifier
from train_device_models import window_parts, metrics, TRAIN, VAL, TEST
from train_edge_aware_gnn import best_threshold, at_threshold
d = np.load("data_raw/nf-ton-iot-v3/node_graphs.npz")
X_raw, y_np, win, atk = d["X"], d["y"].astype(np.int64), d["window"], d["attack"]
n = len(y_np); n_win = len(d["t_start"]); offs = np.concatenate([[0], np.cumsum(np.full(n_win, 50_000))])
es, ed = d["edge_src"], d["edge_dst"]
A = sp.coo_matrix((np.ones(len(es)), (es, ed)), shape=(n, n)).tocsr(); A = ((A + A.T) > 0).astype(np.float32)
deg = np.asarray(A.sum(1)).ravel(); A2 = (A @ sp.diags((deg <= 200).astype(np.float32)) @ A).tocsr()
A2.setdiag(0); A2.eliminate_zeros(); A2.data[:] = 1
d2 = np.asarray(A2.sum(1)).ravel()
rows = []
for name, use in (("XGBoost", 0), ("XGBoost + 2-hop mean", 1)):
    for seed in range(4):
        parts = window_parts(n_win, offs, "temporal", np.random.default_rng(seed), 0.6)[win]
        tr, va, te = parts == TRAIN, parts == VAL, parts == TEST
        te = te & ~((y_np == 1) & np.isin(atk, list(set(atk[tr & (y_np == 1)].tolist()))))
        mu, sd = X_raw[tr].mean(0), X_raw[tr].std(0) + 1e-6
        Xn = ((X_raw - mu) / sd).astype(np.float32)
        if use:
            nb = (A2 @ Xn) / np.maximum(d2, 1)[:, None]
            Xn = np.hstack([Xn, nb, np.log1p(d2)[:, None]]).astype(np.float32)
        idx, vidx = np.flatnonzero(tr), np.flatnonzero(va)
        pos = int(y_np[idx].sum()); spw = (len(idx) - pos) / pos
        m = XGBClassifier(n_estimators=600, max_depth=6, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8,
                          scale_pos_weight=spw, tree_method="hist", early_stopping_rounds=30, eval_metric="logloss",
                          n_jobs=2, random_state=seed).fit(Xn[idx], y_np[idx], eval_set=[(Xn[vidx], y_np[vidx])], verbose=False)
        p = m.predict_proba(Xn)[:, 1]
        tv = best_threshold([(y_np[va], p[va])])
        for mode, t in (("standard", 0.5), ("val threshold", tv)):
            r = metrics(y_np[te], at_threshold(p[te], t)); rows.append({"model": name, "seed": seed, "validation": mode, "threshold": t, **r})
        print(name, seed, f"{rows[-2]['mcc']:.3f} {rows[-1]['mcc']:.3f}", flush=True)
df = pd.DataFrame(rows); os.makedirs("results", exist_ok=True); df.to_csv("results/xgb_two_hop_zd60.csv", index=False)
print(df.groupby(["model", "validation"])[["mcc", "precision", "recall", "fpr"]].mean().round(4))
