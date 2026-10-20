"""
compress_models.py  -  Step 5a: pruning + 8-bit quantization of the models, size against MCC
Edge optimisation of the real-traffic detectors (NF-ToN-IoT-v3), on the same models as the paper:

  E-GNN (graph)     : INT8 weights; global L1 pruning 50/70/90% + fine-tuning
  Random Forest     : fewer / shallower trees

Split: temporal with training-period validation (as the main experiments),
TTL dropped. For each variant we report storage size, quality (MCC) and
throughput in flows per second on ONE CPU thread, i.e. what a
small city gateway with a single core could inspect.

Usage:  python compress_models.py [--seed 0]
"""

import sys
import argparse
import copy
import os
import pickle
import time
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import torch.nn.utils.prune as prune
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import matthews_corrcoef

# the shared code lives in the other step folders
sys.path[:0] = [os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", d)
                for d in ("2_real_data", "3_find_hacked_devices", "4_classify_connections", "5_edge_deployment")]
from prepare_dataset import DEFAULT_OUT
from train_connection_models import (TRAIN, VAL, TEST, RESULTS_DIR, load_cache, assign_parts, normalize,
                             build_windows, train_neural, predict, run_epoch)
from compression import weight_tensors, quantize_int8, storage_bytes

DROP = {"MIN_TTL", "MAX_TTL"}
SPARSITIES = [0.5, 0.7, 0.9]


def prune_model(model, sparsity, finetune):
    """Global L1 pruning of all weight matrices, fine-tune with the mask fixed, make permanent."""
    model = copy.deepcopy(model)
    params = weight_tensors(model)
    prune.global_unstructured(params, pruning_method=prune.L1Unstructured, amount=sparsity)
    finetune(model)
    for m, name in params:
        prune.remove(m, name)
    return model


def throughput(fn, n_flows):
    torch.set_num_threads(1)
    t0 = time.perf_counter()
    fn()
    dt = time.perf_counter() - t0
    torch.set_num_threads(os.cpu_count())
    return n_flows / dt


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", default=DEFAULT_OUT)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--window", type=int, default=50_000)
    parser.add_argument("--hidden", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--finetune-epochs", type=int, default=2)
    parser.add_argument("--train-max", type=int, default=1_000_000)
    parser.add_argument("--timing-flows", type=int, default=500_000)
    parser.add_argument("--test-start", type=float, default=0.8,
                        help="test flows start at this share of the traffic (0.6 = no unused middle period)")
    parser.add_argument("--unseen-only", action="store_true",
                        help="MCC only on benign flows and attack types absent from training")
    parser.add_argument("--tag", default="", help="suffix for the result CSV")
    args = parser.parse_args()

    d = load_cache(args.cache)
    feat = [str(f) for f in d["feature_names"]]
    keep = [i for i, f in enumerate(feat) if f not in DROP]
    X_raw = d["X"][:, keep]
    y, attack, names = d["y"].astype(np.int64), d["attack"], [str(a) for a in d["attack_names"]]
    n = len(y)
    labels = torch.from_numpy(y)
    parts = assign_parts(n, "temporal", np.random.default_rng(args.seed), val_mode="train_windows",
                         window=args.window, test_start=args.test_start)
    # flows that count for the MCC: all, or (zero-day test) benign + attack types absent from training
    scored = np.ones(n, bool)
    if args.unseen_only:
        scored = ~(np.isin(attack, np.unique(attack[(parts == TRAIN) & (y == 1)])) & (y == 1))
    X = torch.from_numpy(normalize(X_raw, parts == TRAIN))
    Xn = X.numpy()
    windows = build_windows(d["src"], d["dst"], parts, "temporal", args.window)
    test_rows = np.flatnonzero(parts == TEST)
    rng = np.random.default_rng(args.seed)
    time_rows = test_rows[:args.timing_flows]
    test_windows = [w for w in windows if (w["parts"] == TEST).any()]
    timing_windows, acc = [], 0
    for w in test_windows:
        timing_windows.append(w)
        acc += w["e"] - w["s"]
        if acc >= args.timing_flows:
            break
    rows = []

    # ---------------- E-GNN ----------------
    print("E-GNN: training...", flush=True)
    gnn = train_neural(True, windows, X, labels, args, args.seed)
    counts = np.bincount(y[parts == TRAIN], minlength=2)
    cw = torch.tensor(counts.sum() / (2.0 * np.maximum(counts, 1)), dtype=torch.float)

    def ft_gnn(m):
        opt = torch.optim.Adam(m.parameters(), lr=5e-4)
        for _ in range(args.finetune_epochs):
            run_epoch(m, windows, X, labels, TRAIN, cw, opt)

    def eval_gnn(m, int8):
        idx, p = predict(m, windows, X, TEST)
        keep = scored[idx]
        idx, p = idx[keep], p[keep]
        t = throughput(lambda: predict(m, timing_windows, X, TEST), acc)
        return {"model": "E-GNN (graph)", "mcc": matthews_corrcoef(y[idx], (p >= 0.5).astype(int)),
                "bytes": storage_bytes(m, int8=int8), "flows_per_s": t}

    variants = {"dense FP32": (gnn, False), "INT8": (quantize_int8(gnn), True)}
    for s in SPARSITIES:
        pr = prune_model(gnn, s, ft_gnn)
        variants[f"pruned {int(s * 100)}%"] = (pr, False)
        variants[f"pruned {int(s * 100)}% + INT8"] = (quantize_int8(pr), True)
    for name, (m, q) in variants.items():
        rows.append({"variant": name, **eval_gnn(m, q)})
        print(f"  E-GNN {name}: {rows[-1]}", flush=True)

    # ---------------- Random Forest ----------------
    tr = np.flatnonzero(parts == TRAIN)
    tr = np.sort(rng.choice(tr, min(args.train_max, len(tr)), replace=False))
    for trees, depth in [(100, None), (25, None), (25, 12), (10, 8)]:
        rf = RandomForestClassifier(n_estimators=trees, max_depth=depth, n_jobs=-1,
                                    random_state=args.seed).fit(X_raw[tr], y[tr])
        p = np.concatenate([rf.predict_proba(X_raw[test_rows[i:i + 1_000_000]])[:, 1]
                            for i in range(0, len(test_rows), 1_000_000)])
        rf.n_jobs = 1
        t = throughput(lambda: rf.predict_proba(X_raw[time_rows]), len(time_rows))
        rows.append({"model": "Random Forest", "variant": f"{trees} trees, depth {depth or 'full'}",
                     "mcc": matthews_corrcoef(y[test_rows][scored[test_rows]], (p[scored[test_rows]] >= 0.5).astype(int)),
                     "bytes": len(pickle.dumps(rf)), "flows_per_s": t})
        print(f"  RF {rows[-1]['variant']}: MCC {rows[-1]['mcc']:.3f}, {rows[-1]['bytes'] / 1e6:.1f} MB", flush=True)

    res = pd.DataFrame(rows)
    os.makedirs(RESULTS_DIR, exist_ok=True)
    out = os.path.join(RESULTS_DIR, f"edge_real_seed{args.seed}{'_' + args.tag if args.tag else ''}.csv")
    res.to_csv(out, index=False)
    res["KB"] = res["bytes"] / 1024
    cols = ["model", "variant", "mcc", "KB", "flows_per_s"]
    print("\n" + res[cols].round(3).to_string(index=False))
    print(f"Saved: {out}")


if __name__ == "__main__":
    main()
