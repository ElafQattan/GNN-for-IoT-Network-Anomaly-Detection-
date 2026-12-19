"""
Cross-dataset test: do the device models work on a DIFFERENT network?

Train on NF-ToN-IoT-v3, test on NF-BoT-IoT-v3 without any retraining. Both datasets come from
the same NetFlow v3 pipeline (same 46 flow features, same 92 device features), but from different
testbeds with different devices and different attacker machines. This answers the concern from
2_data_preparation/check_leakage.py: inside ToN-IoT, 96% of the zero-day test attackers are machines that
already attacked in training.

  ton->bot   train on all ToN-IoT windows (80% train / 20% validation, by window), test on ALL BoT-IoT
  bot->bot   reference: train and test inside BoT-IoT (random 60/20/20 split by window)

Scaling uses the training data only (ToN-IoT statistics for ton->bot). Models are the same as in
4_device_detection: LR, Decision Tree, RF, XGBoost, XGBoost + neighbour mean, MLP, GCN, GAT, GraphSAGE.

Usage: python 4_device_detection/cross_dataset_devices.py [--seeds 4]
Output: 4_device_detection/results/cross_dataset_devices.csv, ..._per_class.csv (3_entropy_features/results/ for --tag _entropy)
"""

import argparse
import os
import sys
import numpy as np
import pandas as pd
import torch
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train_device_models import train_gnn          # noqa: E402  same GNN training as step 3
from graph_ablation import metrics, neighbour_mean, to_ei   # noqa: E402

TON = os.path.join("data_raw", "nf-ton-iot-v3", "node_graphs.npz")
BOT = os.path.join("data_raw", "nf-bot-iot-v3", "node_graphs.npz")


def load(path):
    d = np.load(path)
    return {k: d[k] for k in d.files}


def window_split(n_win, rng, shares):
    """Assign every WINDOW (one graph) to a part, so no graph is split between parts."""
    return rng.choice(len(shares), size=n_win, p=shares)


def run_models(Xtr_raw, ytr, Xte_raw, yte, ei_tr, ei_te, ntr_s, ntr_d, nte_s, nte_d, tr_mask, va_mask, seed):
    """Fit every model on the training graph(s) and return {model: P(attack) on the test devices}."""
    mu, sd = Xtr_raw[tr_mask].mean(0), Xtr_raw[tr_mask].std(0) + 1e-6
    Xtr = ((Xtr_raw - mu) / sd).astype(np.float32)
    Xte = ((Xte_raw - mu) / sd).astype(np.float32)
    idx, vidx = np.flatnonzero(tr_mask), np.flatnonzero(va_mask)
    out = {}
    for name, m in (("Logistic Regression", LogisticRegression(class_weight="balanced", max_iter=3000, random_state=seed)),
                    ("Decision Tree", DecisionTreeClassifier(class_weight="balanced", min_samples_leaf=5, random_state=seed)),
                    ("Random Forest", RandomForestClassifier(200, class_weight="balanced", n_jobs=-1, random_state=seed))):
        out[name] = m.fit(Xtr[idx], ytr[idx]).predict_proba(Xte)[:, 1]
    pos = max(1, int(ytr[idx].sum()))
    spw = (len(idx) - pos) / pos

    def xgb(Ftr, Fte):
        m = XGBClassifier(n_estimators=600, max_depth=6, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8,
                          scale_pos_weight=spw, tree_method="hist", early_stopping_rounds=30, eval_metric="logloss",
                          n_jobs=-1, random_state=seed)
        m.fit(Ftr[idx], ytr[idx], eval_set=[(Ftr[vidx], ytr[vidx])], verbose=False)
        return m.predict_proba(Fte)[:, 1]
    out["XGBoost"] = xgb(Xtr, Xte)
    out["XGBoost + neighbour mean"] = xgb(np.hstack([Xtr, neighbour_mean(Xtr, ntr_s, ntr_d)]),
                                          np.hstack([Xte, neighbour_mean(Xte, nte_s, nte_d)]))
    xtr, xte = torch.from_numpy(Xtr), torch.from_numpy(Xte)
    yt = torch.from_numpy(ytr.astype(np.int64))
    for kind, name in (("mlp", "MLP"), ("gcn", "GCN"), ("gat", "GAT"), ("sage", "GraphSAGE"),
                       ("sep", "SepGNN (ego + neighbours)")):
        _, m = train_gnn(kind, xtr, ei_tr, yt, torch.from_numpy(tr_mask), torch.from_numpy(va_mask), seed)
        m.eval()
        with torch.no_grad():
            out[name] = torch.softmax(m(xte, ei_te), 1)[:, 1].numpy()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=4)
    ap.add_argument("--ton", default=TON, help="training graphs (e.g. node_graphs_entropy.npz)")
    ap.add_argument("--bot", default=BOT, help="test graphs, same feature set")
    ap.add_argument("--tag", default="", help="suffix for the result files")
    args = ap.parse_args()
    ton, bot = load(args.ton), load(args.bot)
    assert list(ton["feature_names"]) == list(bot["feature_names"]), "feature sets differ"
    bot_names = [str(a) for a in bot["attack_names"]]
    print(f"ToN-IoT: {len(ton['y']):,} device snapshots, {ton['y'].mean():.1%} attacking")
    print(f"BoT-IoT: {len(bot['y']):,} device snapshots, {bot['y'].mean():.1%} attacking, "
          f"{len(bot['t_start'])} windows")

    rows, cls_rows = [], []
    for seed in range(args.seeds):
        rng = np.random.default_rng(seed)
        for setting in ("ton->bot", "bot->bot"):
            if setting == "ton->bot":
                part = window_split(len(ton["t_start"]), rng, [0.8, 0.2])[ton["window"]]
                tr, va = part == 0, part == 1
                te = np.ones(len(bot["y"]), bool)
                train, test = ton, bot
            else:
                part = window_split(len(bot["t_start"]), rng, [0.6, 0.2, 0.2])[bot["window"]]
                tr, va, te = part == 0, part == 1, part == 2
                train, test = bot, bot
            ei_tr = to_ei(train["edge_src"], train["edge_dst"])
            ei_te = to_ei(test["edge_src"], test["edge_dst"])
            preds = run_models(train["X"], train["y"].astype(int), test["X"], test["y"].astype(int), ei_tr, ei_te,
                               train["edge_src"], train["edge_dst"], test["edge_src"], test["edge_dst"], tr, va, seed)
            yte, atk = test["y"].astype(int)[te], test["attack"][te]
            for model, p in preds.items():
                p = p[te]
                rows.append({"setting": setting, "seed": seed, "model": model, **metrics(yte, p)})
                for c, cname in enumerate(bot_names):
                    sel = (yte == 1) & (atk == c)
                    if sel.sum():
                        cls_rows.append({"setting": setting, "seed": seed, "model": model, "attack": cname,
                                         "devices": int(sel.sum()), "recall": float((p[sel] >= 0.5).mean())})
            print(f"  seed {seed} {setting}: done", flush=True)
        res_dir = "3_entropy_features/results" if "entropy" in args.tag else "4_device_detection/results"   # entropy runs belong to step 3
        os.makedirs(res_dir, exist_ok=True)
        pd.DataFrame(rows).to_csv(os.path.join(res_dir, f"cross_dataset_devices{args.tag}.csv"), index=False)
        pd.DataFrame(cls_rows).to_csv(os.path.join(res_dir, f"cross_dataset_devices_per_class{args.tag}.csv"), index=False)

    res = pd.DataFrame(rows)
    for setting, g in res.groupby("setting", sort=False):
        t = g.groupby("model")[["mcc", "recall", "fpr", "pr_auc"]].agg(["mean", "std"]).round(3)
        print(f"\n=== {setting} (mean +/- std over {args.seeds} seeds) ===")
        print(t.sort_values(("mcc", "mean"), ascending=False).to_string())
    c = pd.DataFrame(cls_rows)
    print("\nRecall per BoT-IoT attack class (ton->bot, mean over seeds):")
    print(c[c.setting == "ton->bot"].pivot_table(index="model", columns="attack", values="recall").round(3).to_string())
    print("\nSaved: 4_device_detection/results/cross_dataset_devices.csv, 4_device_detection/results/cross_dataset_devices_per_class.csv")


if __name__ == "__main__":
    main()
