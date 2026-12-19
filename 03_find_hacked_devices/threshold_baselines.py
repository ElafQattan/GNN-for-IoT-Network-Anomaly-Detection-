"""
Feature-only baselines (logistic regression, Random Forest, XGBoost) on the zero-day split with the same
two thresholds as train_edge_aware_gnn.py: the usual 0.5 and the threshold that gives the best MCC on the
normal validation windows. This keeps the comparison with the GNNs fair when the GNNs use a tuned threshold.
Model settings are the same as in graph_ablation.py; the 0.5 rows reproduce graph_ablation_zd60.csv.

Usage: python 03_find_hacked_devices/threshold_baselines.py [--graphs data_raw/nf-ton-iot-v3/node_graphs.npz]
Output: results/threshold_baselines_zd60.csv
"""

import argparse
import os
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier

from train_device_models import window_parts, metrics, TRAIN, VAL, TEST
from train_edge_aware_gnn import best_threshold, at_threshold

TON = os.path.join("data_raw", "nf-ton-iot-v3")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--graphs", default=os.path.join(TON, "node_graphs.npz"))
    ap.add_argument("--seeds", type=int, default=4)
    ap.add_argument("--jobs", type=int, default=2)
    args = ap.parse_args()

    d = np.load(args.graphs)
    X_raw, y_np, win, atk = d["X"], d["y"].astype(np.int64), d["window"], d["attack"]
    n_win = len(d["t_start"])
    flow_offsets = np.concatenate([[0], np.cumsum(np.full(n_win, 50_000))])
    rows = []
    for seed in range(args.seeds):
        parts = window_parts(n_win, flow_offsets, "temporal", np.random.default_rng(seed), 0.6)[win]
        tr, va, te = parts == TRAIN, parts == VAL, parts == TEST
        te = te & ~((y_np == 1) & np.isin(atk, list(set(atk[tr & (y_np == 1)].tolist()))))
        mu, sd = X_raw[tr].mean(0), X_raw[tr].std(0) + 1e-6
        Xn = ((X_raw - mu) / sd).astype(np.float32)
        idx, vidx = np.flatnonzero(tr), np.flatnonzero(va)
        pos = max(1, int(y_np[idx].sum()))
        spw = (len(idx) - pos) / pos
        models = {
            "Logistic regression": lambda: LogisticRegression(class_weight="balanced", max_iter=3000,
                                                              random_state=seed).fit(Xn[idx], y_np[idx]),
            "Random Forest": lambda: RandomForestClassifier(200, class_weight="balanced", n_jobs=args.jobs,
                                                            random_state=seed).fit(Xn[idx], y_np[idx]),
            "XGBoost": lambda: XGBClassifier(n_estimators=600, max_depth=6, learning_rate=0.05, subsample=0.8,
                                             colsample_bytree=0.8, scale_pos_weight=spw, tree_method="hist",
                                             early_stopping_rounds=30, eval_metric="logloss", n_jobs=args.jobs,
                                             random_state=seed).fit(Xn[idx], y_np[idx],
                                                                    eval_set=[(Xn[vidx], y_np[vidx])], verbose=False),
        }
        for name, make in models.items():
            p = make().predict_proba(Xn)[:, 1]
            t_val = best_threshold([(y_np[va], p[va])])
            for mode, t in (("standard", 0.5), ("val threshold", t_val)):
                r = metrics(y_np[te], at_threshold(p[te], t))
                rows.append({"seed": seed, "model": name, "validation": mode, "threshold": t, **r})
                print(f"seed {seed} {name:<20} {mode:<13} t={t:.2f}  MCC {r['mcc']:.3f}  recall {r['recall']:.3f}  "
                      f"false alarms {r['fpr']:.4f}", flush=True)
    res = pd.DataFrame(rows)
    os.makedirs("results", exist_ok=True)
    out = "results/threshold_baselines_zd60.csv"
    res.to_csv(out, index=False)
    print(res.groupby(["model", "validation"])[["precision", "recall", "f1", "fpr", "mcc"]].mean().round(4).to_string())
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
