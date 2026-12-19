"""
Compression of EVERY device model on the zero-day test (92 features, test from 60%, unseen attack types only).

Neural models (GCN, GAT, GraphSAGE, SepGNN, MLP) and linear models (Logistic Regression, linear SVM):
  dense FP32  ->  INT8 (8-bit weights, one scale per matrix)
  pruned 50 / 70 / 90 % (smallest weights set to 0, then 20 epochs of fine-tuning)  ->  + INT8
Tree models (Decision Tree, Random Forest, XGBoost) have no weight matrices to quantize; they are made
smaller by using fewer / shallower trees.

For every variant: zero-day MCC, storage size and the median time per window on ONE CPU core.

Usage:  python 6_evaluation_optimization/compress_device_models.py [--graphs data_raw/nf-ton-iot-v3/node_graphs.npz]
Output: 6_evaluation_optimization/results/compress_device_models.csv
"""

import argparse
import copy
import os
import pickle
import sys
import time
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import torch.nn.utils.prune as prune
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import matthews_corrcoef
from xgboost import XGBClassifier

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, "..", "4_device_detection"), HERE]
from train_device_models import TRAIN, VAL, TEST, window_parts, train_gnn      # noqa: E402
from compression import weight_tensors, quantize_int8            # noqa: E402

SPARSITIES = [0.5, 0.7, 0.9]


def prune_and_finetune(model, sparsity, x, ei, y, tr, w, epochs=20):
    model = copy.deepcopy(model)
    params = weight_tensors(model)
    prune.global_unstructured(params, pruning_method=prune.L1Unstructured, amount=sparsity)
    opt = torch.optim.Adam(model.parameters(), lr=0.001)
    for _ in range(epochs):                                    # fine-tune: the other weights adapt
        model.train()
        opt.zero_grad()
        F.cross_entropy(model(x, ei)[tr], y[tr], weight=w).backward()
        opt.step()
    for m, name in params:
        prune.remove(m, name)                                  # make the zeros permanent
    return model.eval()


def model_bytes(model, int8):
    """Storage of the weights: for every matrix the smaller of dense (1 or 4 bytes per weight) and
    sparse (value + 2-byte index per non-zero weight); biases and other parameters stay 32-bit."""
    per = 1 if int8 else 4
    mats = {id(m.weight): m.weight for m, _ in weight_tensors(model)}
    total = 0
    for p in model.parameters():
        if id(p) in mats:
            nnz = int((p != 0).sum())
            total += min(p.numel() * per, nnz * (per + 2)) + (4 if int8 else 0)
        else:
            total += p.numel() * 4
    return total


def int8_linear(coef):
    """8-bit version of a linear model's weight vector (one scale)."""
    s = np.abs(coef).max() / 127
    return np.round(coef / s).clip(-127, 127) * s


def linear_bytes(coef, int8):
    return coef.size * (1 if int8 else 4) + 4 + (4 if int8 else 0)   # weights + bias (+ scale)


def per_window_ms(fn_window, windows):
    torch.set_num_threads(1)
    t = []
    for w in windows:
        t0 = time.perf_counter()
        fn_window(w)
        t.append((time.perf_counter() - t0) * 1000)
    torch.set_num_threads(os.cpu_count())
    return float(np.median(t))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--graphs", default=os.path.join("data_raw", "nf-ton-iot-v3", "node_graphs.npz"))
    ap.add_argument("--seeds", type=int, default=1)
    ap.add_argument("--timing-windows", type=int, default=50)
    args = ap.parse_args()

    d = np.load(args.graphs)
    X_raw, y_np, win, atk = d["X"], d["y"].astype(np.int64), d["window"], d["attack"]
    n_win = len(d["t_start"])
    offsets = np.concatenate([[0], np.cumsum(np.full(n_win, 50_000))])
    src, dst = d["edge_src"], d["edge_dst"]
    ei = torch.tensor(np.stack([np.concatenate([src, dst]), np.concatenate([dst, src])]), dtype=torch.long)
    y = torch.from_numpy(y_np)
    node_off = d["offsets"]
    rows = []
    for seed in range(args.seeds):
        parts = window_parts(n_win, offsets, "temporal", np.random.default_rng(seed), 0.6)[win]
        tr, va, te = parts == TRAIN, parts == VAL, parts == TEST
        known = np.isin(atk, list(set(atk[tr & (y_np == 1)].tolist())))
        te = te & ~((y_np == 1) & known)                       # normal + unseen attack types
        mu, sd = X_raw[tr].mean(0), X_raw[tr].std(0) + 1e-6
        Xn = ((X_raw - mu) / sd).astype(np.float32)
        x = torch.from_numpy(Xn)
        trt, vat = torch.from_numpy(tr), torch.from_numpy(va)
        cnt = torch.bincount(y[trt], minlength=2).float()
        w = cnt.sum() / (2 * cnt)

        # test windows used for timing: (node slice, edge index inside the window)
        test_w = np.unique(win[parts == TEST])[:args.timing_windows]
        windows = []
        for k in test_w:
            a, b = node_off[k], node_off[k + 1]
            sel = (src >= a) & (src < b)
            s2, d2 = src[sel] - a, dst[sel] - a
            windows.append((a, b, torch.tensor(np.stack([np.r_[s2, d2], np.r_[d2, s2]]), dtype=torch.long)))

        def add(model, variant, p, size, ms):
            rows.append({"seed": seed, "model": model, "variant": variant,
                         "mcc": matthews_corrcoef(y_np[te], (p[te] >= 0.5).astype(int)),
                         "kb": size / 1024, "ms_per_window": ms})
            print(f"seed {seed} {model:<20} {variant:<20} MCC {rows[-1]['mcc']:.3f}  {rows[-1]['kb']:8.1f} KB"
                  f"  {ms:6.2f} ms", flush=True)

        # ---------- neural models ----------
        for name, kind in (("GCN", "gcn"), ("GAT", "gat"), ("GraphSAGE", "sage"), ("SepGNN", "sep"), ("MLP", "mlp")):
            _, model = train_gnn(kind, x, ei, y, trt, vat, seed)
            variants = {"dense FP32": (model, False), "INT8": (quantize_int8(model), True)}
            for s in SPARSITIES:
                pm = prune_and_finetune(model, s, x, ei, y, trt, w)
                variants[f"pruned {int(s * 100)}% + INT8"] = (quantize_int8(pm), True)
            for v, (m, q) in variants.items():
                m.eval()
                with torch.no_grad():
                    p = torch.softmax(m(x, ei), 1)[:, 1].numpy()
                    ms = per_window_ms(lambda wd: m(x[wd[0]:wd[1]], wd[2]), windows)
                add(name, v, p, model_bytes(m, int8=q), ms)

        # ---------- linear models ----------
        idx = np.flatnonzero(tr)
        lin = {"Logistic Regression": LogisticRegression(class_weight="balanced", max_iter=3000, random_state=seed),
               "SVM (linear)": LinearSVC(class_weight="balanced", dual=False, max_iter=5000, random_state=seed)}
        for name, clf in lin.items():
            clf.fit(Xn[idx], y_np[idx])
            for v, coef in (("dense FP32", clf.coef_.ravel()), ("INT8", int8_linear(clf.coef_.ravel()))):
                p = 1 / (1 + np.exp(-(Xn @ coef + clf.intercept_[0])))
                ms = per_window_ms(lambda wd: Xn[wd[0]:wd[1]] @ coef, windows)
                add(name, v, p, linear_bytes(coef, v == "INT8"), ms)

        # ---------- tree models: fewer / shallower trees ----------
        vidx = np.flatnonzero(va)
        spw = (y_np[idx] == 0).sum() / max(1, y_np[idx].sum())
        trees = {
            ("Decision Tree", "full"): DecisionTreeClassifier(class_weight="balanced", min_samples_leaf=5, random_state=seed),
            ("Decision Tree", "depth 6"): DecisionTreeClassifier(class_weight="balanced", max_depth=6, random_state=seed),
            ("Random Forest", "200 trees, full"): RandomForestClassifier(200, class_weight="balanced", n_jobs=-1, random_state=seed),
            ("Random Forest", "10 trees, depth 8"): RandomForestClassifier(10, max_depth=8, class_weight="balanced", n_jobs=-1, random_state=seed),
            ("XGBoost", "600 trees, depth 6"): XGBClassifier(n_estimators=600, max_depth=6, learning_rate=0.05, subsample=0.8,
                                                             colsample_bytree=0.8, scale_pos_weight=spw, tree_method="hist",
                                                             early_stopping_rounds=30, eval_metric="logloss", n_jobs=-1, random_state=seed),
            ("XGBoost", "100 trees, depth 3"): XGBClassifier(n_estimators=100, max_depth=3, learning_rate=0.2, subsample=0.8,
                                                             colsample_bytree=0.8, scale_pos_weight=spw, tree_method="hist",
                                                             n_jobs=-1, random_state=seed),
        }
        for (name, v), clf in trees.items():
            if name == "XGBoost" and "600" in v:
                clf.fit(Xn[idx], y_np[idx], eval_set=[(Xn[vidx], y_np[vidx])], verbose=False)
            else:
                clf.fit(Xn[idx], y_np[idx])
            p = clf.predict_proba(Xn)[:, 1]
            size = len(clf.get_booster().save_raw("ubj")) if name == "XGBoost" else len(pickle.dumps(clf))
            if hasattr(clf, "n_jobs"):
                clf.set_params(n_jobs=1)
            ms = per_window_ms(lambda wd: clf.predict_proba(Xn[wd[0]:wd[1]]), windows)
            add(name, v, p, size, ms)

        res = pd.DataFrame(rows)
        os.makedirs("6_evaluation_optimization/results", exist_ok=True)
        res.to_csv(os.path.join("6_evaluation_optimization/results", "compress_device_models.csv"), index=False)

    g = res.groupby(["model", "variant"], sort=False)[["mcc", "kb", "ms_per_window"]].mean()
    print("\n=== zero-day MCC, size and time per window (seed 0) ===")
    print(g.round(3).to_string())
    print("Saved: 6_evaluation_optimization/results/compress_device_models.csv")


if __name__ == "__main__":
    main()
