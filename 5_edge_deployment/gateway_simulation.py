"""
gateway_simulation.py  -  Step 5c: run the 40 KB model on a simulated one-core gateway
Project 6 deliverable: "Edge deployment demonstration on simulated network".

Simulates a smart-city gateway with ONE CPU core that receives the real
NF-ToN-IoT-v3 traffic of the test period in time order, window by window
(50,000 flows each), and runs the compressed GNN detector on it:

  model : E-GNN (GraphSAGE) pruned 70% + INT8 weights (best size/quality
          trade-off in compress_models.py), trained here on the training period
  check : for every window, processing time vs. the real time that window of
          traffic took to arrive. Real-time factor = arrival time / processing
          time; above 1 means the gateway keeps up with the network.
  peak  : the busiest second in the whole dataset vs. the gateway's flows/s.

Outputs: results/edge_demo.csv (per window) and a printed summary.
Usage:   python gateway_simulation.py [--epochs 10]
"""

import sys
import argparse
import copy
import os
import time
import numpy as np
import pandas as pd
import torch
import torch.nn.utils.prune as prune
from sklearn.metrics import matthews_corrcoef

# the shared code lives in the other step folders
sys.path[:0] = [os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", d)
                for d in ("2_real_data", "3_find_hacked_devices", "4_classify_connections", "5_edge_deployment")]
from prepare_dataset import DEFAULT_OUT
from train_connection_models import (TRAIN, TEST, RESULTS_DIR, load_cache, assign_parts, normalize,
                             build_windows, train_neural, run_epoch)
from compression import weight_tensors, quantize_int8, storage_bytes

DROP = {"MIN_TTL", "MAX_TTL"}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", default=DEFAULT_OUT)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--window", type=int, default=50_000)
    parser.add_argument("--hidden", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--patience", type=int, default=3)
    parser.add_argument("--test-start", type=float, default=0.8,
                        help="test flows start at this share of the traffic (0.6 = no unused middle period)")
    parser.add_argument("--unseen-only", action="store_true",
                        help="MCC only on benign flows and attack types absent from training")
    parser.add_argument("--tag", default="", help="suffix for the result CSV")
    args = parser.parse_args()

    d = load_cache(args.cache)
    feat = [str(f) for f in d["feature_names"]]
    keep = [i for i, f in enumerate(feat) if f not in DROP]
    y, t = d["y"].astype(np.int64), d["t"]
    parts = assign_parts(len(y), "temporal", np.random.default_rng(args.seed), val_mode="train_windows",
                         window=args.window, test_start=args.test_start)
    attack = d["attack"]
    scored = np.ones(len(y), bool)
    if args.unseen_only:
        scored = ~(np.isin(attack, np.unique(attack[(parts == TRAIN) & (y == 1)])) & (y == 1))
    X = torch.from_numpy(normalize(d["X"][:, keep], parts == TRAIN))
    labels = torch.from_numpy(y)
    windows = build_windows(d["src"], d["dst"], parts, "temporal", args.window)

    print("Training E-GNN on the training period...", flush=True)
    model = train_neural(True, windows, X, labels, args, args.seed)
    counts = np.bincount(y[parts == TRAIN], minlength=2)
    cw = torch.tensor(counts.sum() / (2.0 * np.maximum(counts, 1)), dtype=torch.float)
    params = weight_tensors(model)
    prune.global_unstructured(params, pruning_method=prune.L1Unstructured, amount=0.7)
    opt = torch.optim.Adam(model.parameters(), lr=5e-4)
    run_epoch(model, windows, X, labels, TRAIN, cw, opt)
    for m, n in params:
        prune.remove(m, n)
    edge_model = quantize_int8(model)
    edge_model.eval()
    size_kb = storage_bytes(edge_model, int8=True) / 1024
    print(f"Edge model: pruned 70% + INT8, {size_kb:.1f} KB", flush=True)

    # ---- simulated gateway: one core, test period in time order ----
    torch.set_num_threads(1)
    rows, preds, truth = [], [], []
    with torch.no_grad():
        w0 = windows[0]
        edge_model(X[w0["s"]:w0["e"]], w0["edge_index"], w0["num_nodes"])   # warm-up
        for w in windows:
            if not (w["parts"] == TEST).all():
                continue
            s, e = w["s"], w["e"]
            t0 = time.perf_counter()
            # the gateway builds the window graph itself (IPs -> node ids), then runs the model
            nodes, inv = np.unique(np.concatenate([d["src"][s:e], d["dst"][s:e]]), return_inverse=True)
            ei = torch.from_numpy(np.stack([inv[:e - s], inv[e - s:]]).astype(np.int64))
            out = edge_model(X[s:e], ei, len(nodes))
            p = torch.softmax(out, 1)[:, 1].numpy()
            proc = time.perf_counter() - t0
            arrival = max((t[e - 1] - t[s]) / 1000, 1e-3)
            preds.append((p >= 0.5)[scored[s:e]])
            truth.append(y[s:e][scored[s:e]])
            rows.append({"window": len(rows), "flows": e - s, "arrival_s": arrival, "processing_s": proc,
                         "realtime_factor": arrival / proc, "flows_per_s": (e - s) / proc,
                         "alarms": int((p >= 0.5).sum()), "attacks": int(y[s:e].sum())})
    res = pd.DataFrame(rows)
    os.makedirs(RESULTS_DIR, exist_ok=True)
    res.to_csv(os.path.join(RESULTS_DIR, f"edge_demo{'_' + args.tag if args.tag else ''}.csv"), index=False)

    # busiest second of the whole dataset
    sec = (t - t[0]) // 1000
    peak = int(np.bincount(sec).max())
    mcc = matthews_corrcoef(np.concatenate(truth), np.concatenate(preds))
    print("\n" + "=" * 70)
    print("SIMULATED SMART-CITY GATEWAY (1 CPU core, compressed E-GNN; time = graph building + inference)")
    print("=" * 70)
    print(f"  model size                      : {size_kb:.1f} KB")
    print(f"  test windows processed          : {len(res)} ({res.flows.sum():,} flows)")
    print(f"  processing time per window      : median {res.processing_s.median() * 1000:.0f} ms, "
          f"max {res.processing_s.max() * 1000:.0f} ms")
    print(f"  gateway throughput              : median {res.flows_per_s.median():,.0f} flows/s")
    print(f"  busiest second in the dataset   : {peak:,} flows/s")
    print(f"  real-time factor (arrival/proc) : median {res.realtime_factor.median():,.0f}x, "
          f"worst {res.realtime_factor.min():,.1f}x  (>1 = keeps up)")
    print(f"  detection quality on the stream : MCC {mcc:.3f}")
    print("Saved: results/edge_demo.csv")


if __name__ == "__main__":
    main()
