"""
Does the graph STRUCTURE help device-level detection, or only the device features?

Same data, splits, seeds and training as train_device_models.py (functions are
imported from it, nothing is changed there). Added on top:

  Feature-only baselines : Logistic Regression, Decision Tree, Random Forest,
                           XGBoost, MLP (no message passing)
  Simple graph baseline  : XGBoost on [own features | mean of 1-hop neighbours' features]
  GNNs on three graphs   : GCN, GAT, GraphSAGE trained and tested on
      real    - the real "who talked to whom" links of each window
      rewired - each window's links randomly swapped, every device keeps its degree
                (networkx double_edge_swap): who-talks-to-whom is destroyed,
                how-many-contacts is kept
      random  - each window gets the same NUMBER of links between random device pairs
                (degree pattern destroyed too)

If real > rewired, the identity of the neighbours carries signal; if real ~ rewired
but > MLP, the benefit comes from degree / neighbourhood size; if all ~ MLP, the
graph adds nothing beyond the features.

Edges and neighbour means use only features, never labels. Each window is a
separate graph, so no edge crosses the train/test boundary.

Usage:
  python 4_device_detection/graph_ablation.py --tag zd60 --protocols random temporal --test-start 0.6 --unseen-only
  # robustness: the same without the shortcut candidates found by 2_data_preparation/check_leakage.py
  python 4_device_detection/graph_ablation.py --tag zd60_noshortcut --protocols temporal --test-start 0.6 \
         --unseen-only --drop-features RETRANSMITTED_OUT_BYTES RETRANSMITTED_OUT_PKTS RETRANSMITTED_IN_BYTES \
         RETRANSMITTED_IN_PKTS DNS_TTL_ANSWER ICMP_TYPE ICMP_IPV4_TYPE
Outputs (3_entropy_features/results/ when the tag contains "entropy"): 4_device_detection/results/graph_ablation_<tag>.csv (one row per protocol/seed/model/graph)
         4_device_detection/results/graph_ablation_<tag>_rewiring.csv (how many links each null graph kept)
"""

import argparse
import os
import time
import networkx as nx
import numpy as np
import pandas as pd
import torch
from scipy import stats
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score, f1_score, matthews_corrcoef,
                             precision_recall_fscore_support, roc_auc_score)
from sklearn.tree import DecisionTreeClassifier

from train_device_models import DATA, SEEDS, TEST, TRAIN, VAL, train_gnn, window_parts

try:
    from xgboost import XGBClassifier
except ImportError:  # clear message instead of a silent fallback
    raise SystemExit("xgboost is required: pip install xgboost")


# ---------------------------------------------------------------- null graphs
def rewire_degree_preserving(src, dst, ewin, seed, swaps_per_edge=5):
    """Per window: double-edge swaps keep every device's degree but change its partners."""
    rng = np.random.default_rng(seed)
    out_s, out_d = [], []
    for w in np.unique(ewin):
        sel = ewin == w
        s, d = src[sel], dst[sel]
        m = len(s)
        g = nx.Graph()
        g.add_edges_from(zip(s.tolist(), d.tolist()))
        if m >= 2 and g.number_of_nodes() >= 4:
            try:
                nx.double_edge_swap(g, nswap=swaps_per_edge * m, max_tries=50 * swaps_per_edge * m,
                                    seed=int(rng.integers(2**31)))
            except (nx.NetworkXAlgorithmError, nx.NetworkXError):
                pass  # star-like windows allow few or no swaps; keep what was possible
        e = np.array(list(g.edges()), dtype=np.int64).reshape(-1, 2)
        out_s.append(e[:, 0]); out_d.append(e[:, 1])
    return np.concatenate(out_s), np.concatenate(out_d)


def random_same_count(src, dst, ewin, node_win, seed):
    """Per window: the same number of links, between uniformly random device pairs."""
    rng = np.random.default_rng(seed)
    out_s, out_d = [], []
    for w in np.unique(ewin):
        m = int((ewin == w).sum())
        nodes = np.flatnonzero(node_win == w)
        n = len(nodes)
        m = min(m, n * (n - 1) // 2)
        seen = set()
        while len(seen) < m:
            a, b = rng.choice(n, 2, replace=False)
            seen.add((min(a, b), max(a, b)))
        e = np.array(sorted(seen), dtype=np.int64).reshape(-1, 2)
        out_s.append(nodes[e[:, 0]]); out_d.append(nodes[e[:, 1]])
    return np.concatenate(out_s), np.concatenate(out_d)


def kept_share(src, dst, s2, d2):
    a = set(zip(np.minimum(src, dst).tolist(), np.maximum(src, dst).tolist()))
    b = set(zip(np.minimum(s2, d2).tolist(), np.maximum(s2, d2).tolist()))
    return len(a & b) / len(a)


def to_ei(s, d):
    return torch.tensor(np.stack([np.concatenate([s, d]), np.concatenate([d, s])]), dtype=torch.long)


def neighbour_mean(X, s, d):
    n = len(X)
    acc, cnt = np.zeros_like(X), np.zeros(n, dtype=np.float32)
    np.add.at(acc, s, X[d]); np.add.at(acc, d, X[s])
    np.add.at(cnt, s, 1); np.add.at(cnt, d, 1)
    return acc / np.maximum(cnt, 1)[:, None]


# ---------------------------------------------------------------- metrics
def metrics(yt, p):
    pred = (p >= 0.5).astype(int)
    pr, rc, f1, _ = precision_recall_fscore_support(yt, pred, average="binary", zero_division=0)
    two = len(np.unique(yt)) == 2
    return {"accuracy": accuracy_score(yt, pred), "precision": pr, "recall": rc, "f1": f1,
            "macro_f1": f1_score(yt, pred, average="macro", zero_division=0),
            "weighted_f1": f1_score(yt, pred, average="weighted", zero_division=0),
            "mcc": matthews_corrcoef(yt, pred),
            "pr_auc": average_precision_score(yt, p) if two else np.nan,
            "roc_auc": roc_auc_score(yt, p) if two else np.nan,
            "fpr": float(pred[yt == 0].mean()),
            "tp": int(((pred == 1) & (yt == 1)).sum()), "fp": int(((pred == 1) & (yt == 0)).sum()),
            "fn": int(((pred == 0) & (yt == 1)).sum()), "tn": int(((pred == 0) & (yt == 0)).sum())}


def timed(fn):
    t0 = time.perf_counter()
    out = fn()
    return out, time.perf_counter() - t0


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="abl")
    ap.add_argument("--protocols", nargs="+", default=["random", "temporal"])
    ap.add_argument("--test-start", type=float, default=0.6)
    ap.add_argument("--unseen-only", action="store_true")
    ap.add_argument("--seeds", type=int, default=SEEDS)
    ap.add_argument("--gnns", nargs="+", default=["gcn", "gat", "sage"])
    ap.add_argument("--null-graphs", nargs="*", default=["rewired", "random"],
                    help="which null graphs to train the GNNs on besides the real one (none = only real)")
    ap.add_argument("--graphs", default=DATA, help="node_graphs.npz to use")
    ap.add_argument("--drop-features", nargs="*", default=[],
                    help="flow feature names to remove (both the out_ and in_ device versions)")
    args = ap.parse_args()

    d = np.load(args.graphs)
    X_raw, y_np, win, atk = d["X"], d["y"].astype(np.int64), d["window"], d["attack"]
    if args.drop_features:
        names = [str(n) for n in d["feature_names"]]
        drop = {f"{p}_{f}" for f in args.drop_features for p in ("out", "in")}
        keep = [i for i, n in enumerate(names) if n not in drop]
        print(f"dropping {len(names) - len(keep)} device features: {sorted(drop & set(names))}")
        X_raw = X_raw[:, keep]
    src, dst, ewin = d["edge_src"], d["edge_dst"], d["edge_window"]
    n_win = len(d["t_start"])
    flow_offsets = np.concatenate([[0], np.cumsum(np.full(n_win, 50_000))])
    y = torch.from_numpy(y_np)
    gnn_names = {"gcn": "GCN", "gat": "GAT", "sage": "GraphSAGE", "sep": "SepGNN (ego + neighbours)"}

    rows, rew_rows = [], []
    for seed in range(args.seeds):
        t0 = time.perf_counter()
        graphs = {"real": to_ei(src, dst)}
        builders = {"rewired": lambda: rewire_degree_preserving(src, dst, ewin, seed),
                    "random": lambda: random_same_count(src, dst, ewin, win, seed)}
        for null in args.null_graphs:
            s2, d2 = builders[null]()
            graphs[null] = to_ei(s2, d2)
            rew_rows.append({"seed": seed, "graph": null, "edges": len(s2), "kept_share": kept_share(src, dst, s2, d2)})
            print(f"seed {seed}: {null} graph keeps {rew_rows[-1]['kept_share']:.1%} of the real links", flush=True)
        print(f"seed {seed}: graphs built in {time.perf_counter() - t0:.0f}s", flush=True)

        for protocol in args.protocols:
            parts = window_parts(n_win, flow_offsets, protocol, np.random.default_rng(seed), args.test_start)[win]
            tr, va, te = parts == TRAIN, parts == VAL, parts == TEST
            if args.unseen_only and protocol == "temporal":
                known = np.isin(atk, list(set(atk[tr & (y_np == 1)].tolist())))
                te = te & ~((y_np == 1) & known)
            mu, sd = X_raw[tr].mean(0), X_raw[tr].std(0) + 1e-6
            Xn = ((X_raw - mu) / sd).astype(np.float32)
            x = torch.from_numpy(Xn)
            trt, vat = torch.from_numpy(tr), torch.from_numpy(va)
            idx, vidx = np.flatnonzero(tr), np.flatnonzero(va)
            pos = max(1, int(y_np[idx].sum()))
            spw = (len(idx) - pos) / pos

            def add(model, graph, p, t_train, t_inf):
                rows.append({"protocol": protocol, "seed": seed, "model": model, "graph": graph,
                             "train_s": t_train, "infer_us_per_device": t_inf / len(p) * 1e6,
                             **metrics(y_np[te], p[te])})

            # feature-only models
            tab = {
                "Logistic Regression": lambda: LogisticRegression(class_weight="balanced", max_iter=3000, random_state=seed),
                "Decision Tree": lambda: DecisionTreeClassifier(class_weight="balanced", min_samples_leaf=5, random_state=seed),
                "Random Forest": lambda: RandomForestClassifier(200, class_weight="balanced", n_jobs=-1, random_state=seed),
            }
            for name, make in tab.items():
                m, tt = timed(lambda: make().fit(Xn[idx], y_np[idx]))
                p, ti = timed(lambda: m.predict_proba(Xn)[:, 1])
                add(name, "none", p, tt, ti)

            def xgb_fit(F):
                return XGBClassifier(n_estimators=600, max_depth=6, learning_rate=0.05, subsample=0.8,
                                     colsample_bytree=0.8, scale_pos_weight=spw, tree_method="hist",
                                     early_stopping_rounds=30, eval_metric="logloss", n_jobs=-1,
                                     random_state=seed).fit(F[idx], y_np[idx], eval_set=[(F[vidx], y_np[vidx])], verbose=False)
            m, tt = timed(lambda: xgb_fit(Xn))
            p, ti = timed(lambda: m.predict_proba(Xn)[:, 1])
            add("XGBoost", "none", p, tt, ti)

            # simple graph baseline: XGBoost on own + neighbour-mean features (real links)
            Xg = np.hstack([Xn, neighbour_mean(Xn, src, dst)]).astype(np.float32)
            m, tt = timed(lambda: xgb_fit(Xg))
            p, ti = timed(lambda: m.predict_proba(Xg)[:, 1])
            add("XGBoost + neighbour mean", "real", p, tt, ti)

            # MLP (same network as the GNNs, no message passing)
            (p, m), tt = timed(lambda: train_gnn("mlp", x, graphs["real"], y, trt, vat, seed))
            _, ti = timed(lambda: m(x, graphs["real"]))
            add("MLP", "none", p, tt, ti)

            # GNNs on real / rewired / random graphs
            for kind in args.gnns:
                for gname, ei in graphs.items():
                    (p, m), tt = timed(lambda: train_gnn(kind, x, ei, y, trt, vat, seed))
                    with torch.no_grad():
                        _, ti = timed(lambda: m(x, ei))
                    add(gnn_names[kind], gname, p, tt, ti)
            print(f"  {protocol} seed {seed}: done ({te.sum():,} test devices, {y_np[te].mean():.1%} attacking)", flush=True)

            res = pd.DataFrame(rows)
            res_dir = "3_entropy_features/results" if "entropy" in args.tag else "4_device_detection/results"   # entropy runs belong to step 3
            os.makedirs(res_dir, exist_ok=True)
            res.to_csv(f"{res_dir}/graph_ablation_{args.tag}.csv", index=False)
            pd.DataFrame(rew_rows).to_csv(f"{res_dir}/graph_ablation_{args.tag}_rewiring.csv", index=False)

    res = pd.DataFrame(rows)
    for protocol in args.protocols:
        r = res[res.protocol == protocol]
        g = r.groupby(["model", "graph"])[["mcc", "recall", "fpr", "pr_auc", "roc_auc", "macro_f1", "train_s", "infer_us_per_device"]].agg(["mean", "std"])
        print(f"\n=== {protocol} split (mean +/- std over {args.seeds} seeds) ===")
        print(g.round(3).to_string())
        print("\nPaired difference in MCC, real graph minus null graph (same seeds):")
        for kind in args.gnns:
            nm = gnn_names[kind]
            real = r[(r.model == nm) & (r.graph == "real")].sort_values("seed").mcc.values
            for null in args.null_graphs:
                other = r[(r.model == nm) & (r.graph == null)].sort_values("seed").mcc.values
                diff = real - other
                t, pv = stats.ttest_rel(real, other) if len(diff) > 1 else (np.nan, np.nan)
                print(f"  {nm:9s} real - {null:7s}: {diff.mean():+.3f} +/- {diff.std(ddof=1) if len(diff) > 1 else 0:.3f}  (t = {t:.2f}, p = {pv:.3f})")
    print(f"\nSaved: graph_ablation_{args.tag}.csv and graph_ablation_{args.tag}_rewiring.csv")


if __name__ == "__main__":
    main()
