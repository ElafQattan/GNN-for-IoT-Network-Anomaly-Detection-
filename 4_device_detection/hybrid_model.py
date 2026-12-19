"""
Hybrid detector: XGBoost (strong on the network it was trained on) + GraphSAGE (transfers best to a
network it has never seen), both with the 92 device features + 12 entropy features.

Why: no single model wins both tests (zero-day on ToN-IoT: XGBoost 0.848, GraphSAGE 0.458;
new network BoT-IoT: GraphSAGE 0.659, XGBoost 0.461).

Combination rules, fixed BEFORE looking at any test result:
  mean    average of the two attack probabilities             (main rule)
  max     flag a device if either model flags it
  stack   logistic regression on the two probabilities, fitted on the VALIDATION devices only
The same rules are also reported for XGBoost + MLP and for all three models.

Scenarios:
  zeroday   NF-ToN-IoT-v3, train on the first 60% of the time, test on attack types never seen
  newnet    train on NF-ToN-IoT-v3 (80/20 windows), test on all of NF-BoT-IoT-v3 (as in step 8)

Usage:  python 4_device_detection/hybrid_model.py [--seeds 4]
Output: 4_device_detection/results/hybrid_model.csv (one row per scenario / seed / model)
"""

import argparse
import os
import sys
import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train_device_models import TRAIN, VAL, TEST, train_gnn, window_parts   # noqa: E402
from graph_ablation import metrics, to_ei                                    # noqa: E402

TON = os.path.join("data_raw", "nf-ton-iot-v3", "node_graphs_entropy.npz")
BOT = os.path.join("data_raw", "nf-bot-iot-v3", "node_graphs_entropy.npz")


def load(path):
    d = np.load(path)
    return {k: d[k] for k in d.files}


def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def base_models(Xtr_raw, ytr, tr, va, ei_tr, Xte_raw, ei_te, seed):
    """XGBoost, GraphSAGE and MLP; returns P(attack) on the validation devices and on the test devices."""
    mu, sd = Xtr_raw[tr].mean(0), Xtr_raw[tr].std(0) + 1e-6
    Xtr = ((Xtr_raw - mu) / sd).astype(np.float32)
    Xte = ((Xte_raw - mu) / sd).astype(np.float32)
    idx, vidx = np.flatnonzero(tr), np.flatnonzero(va)
    pos = max(1, int(ytr[idx].sum()))
    xgb = XGBClassifier(n_estimators=600, max_depth=6, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8,
                        scale_pos_weight=(len(idx) - pos) / pos, tree_method="hist", early_stopping_rounds=30,
                        eval_metric="logloss", n_jobs=-1, random_state=seed)
    xgb.fit(Xtr[idx], ytr[idx], eval_set=[(Xtr[vidx], ytr[vidx])], verbose=False)
    val = {"XGBoost": xgb.predict_proba(Xtr[vidx])[:, 1]}
    test = {"XGBoost": xgb.predict_proba(Xte)[:, 1]}
    xtr, xte, yt = torch.from_numpy(Xtr), torch.from_numpy(Xte), torch.from_numpy(ytr.astype(np.int64))
    for kind, name in (("sage", "GraphSAGE"), ("mlp", "MLP")):
        p_tr, m = train_gnn(kind, xtr, ei_tr, yt, torch.from_numpy(tr), torch.from_numpy(va), seed)
        val[name] = p_tr[vidx]
        with torch.no_grad():
            test[name] = torch.softmax(m(xte, ei_te), 1)[:, 1].numpy()
    return val, test


def combine(val, test, yva, members):
    out = {}
    tag = " + ".join(members)
    out[f"{tag} (mean)"] = np.mean([test[m] for m in members], 0)
    out[f"{tag} (max)"] = np.max([test[m] for m in members], 0)
    stack = LogisticRegression(class_weight="balanced", max_iter=1000)
    stack.fit(np.column_stack([logit(val[m]) for m in members]), yva)
    out[f"{tag} (stack)"] = stack.predict_proba(np.column_stack([logit(test[m]) for m in members]))[:, 1]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=4)
    args = ap.parse_args()
    ton, bot = load(TON), load(BOT)
    n_win = len(ton["t_start"])
    offsets = np.concatenate([[0], np.cumsum(np.full(n_win, 50_000))])
    y_ton = ton["y"].astype(int)
    ei_ton, ei_bot = to_ei(ton["edge_src"], ton["edge_dst"]), to_ei(bot["edge_src"], bot["edge_dst"])

    rows = []
    for seed in range(args.seeds):
        for scenario in ("zeroday", "newnet"):
            if scenario == "zeroday":
                part = window_parts(n_win, offsets, "temporal", np.random.default_rng(seed), 0.6)[ton["window"]]
                tr, va, te = part == TRAIN, part == VAL, part == TEST
                known = np.isin(ton["attack"], list(set(ton["attack"][tr & (y_ton == 1)].tolist())))
                te = te & ~((y_ton == 1) & known)                  # normal devices + unseen attack types
                Xte, ei_te, yte = ton["X"], ei_ton, y_ton
            else:
                part = np.random.default_rng(seed).choice(2, size=n_win, p=[0.8, 0.2])[ton["window"]]
                tr, va = part == 0, part == 1
                te = np.ones(len(bot["y"]), bool)
                Xte, ei_te, yte = bot["X"], ei_bot, bot["y"].astype(int)
            val, test = base_models(ton["X"], y_ton, tr, va, ei_ton, Xte, ei_te, seed)
            yva = y_ton[va]
            preds = dict(test)
            for members in (["XGBoost", "GraphSAGE"], ["XGBoost", "MLP"], ["XGBoost", "GraphSAGE", "MLP"]):
                preds.update(combine(val, test, yva, members))
            for model, p in preds.items():
                rows.append({"scenario": scenario, "seed": seed, "model": model, **metrics(yte[te], p[te])})
            print(f"seed {seed} {scenario}: done", flush=True)
        os.makedirs("4_device_detection/results", exist_ok=True)
        pd.DataFrame(rows).to_csv(os.path.join("4_device_detection/results", "hybrid_model.csv"), index=False)

    res = pd.DataFrame(rows)
    for scenario, g in res.groupby("scenario", sort=False):
        t = g.groupby("model")[["mcc", "recall", "fpr", "pr_auc"]].agg(["mean", "std"]).round(3)
        print(f"\n=== {scenario} (mean +/- std over {args.seeds} seeds) ===")
        print(t.sort_values(("mcc", "mean"), ascending=False).to_string())
    print("\nSaved: 4_device_detection/results/hybrid_model.csv")


if __name__ == "__main__":
    main()
