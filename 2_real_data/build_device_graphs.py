"""
build_device_graphs.py  -  Step 2d: build one device graph per window of 50,000 flows
Builds the DEVICE-level (node classification) dataset from NF-ToN-IoT-v3, so
the course task "detect anomalous devices" runs on real traffic.

For each window of 50,000 consecutive flows (about 16 minutes):
  nodes    : the IP addresses (devices) that appear in the window
  edges    : an undirected link between two devices if they exchanged any flow
  features : per device, from the 44 flow features (TTL removed, log1p):
               mean of the flows it SENDS     (44)
               mean of the flows it RECEIVES  (44)
               log1p counts: flows sent, flows received, distinct destinations,
               distinct sources                (4)       -> 92 features
             Devices with no sent (or received) flows get zeros for that part.
  label    : 1 if the device sent at least one attack flow in the window
             (an attack-source / compromised device), else 0.
IP addresses are only used to build the graph, never as features.

Output: data_raw/nf-ton-iot-v3/node_graphs.npz (concatenated nodes with per-window offsets).
Usage:  python build_device_graphs.py
"""

import os
import sys
import numpy as np

from prepare_dataset import DEFAULT_OUT
# the shared code lives in the other step folders
sys.path[:0] = [os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", d)
                for d in ("2_real_data", "3_find_hacked_devices", "4_classify_connections", "5_edge_deployment")]
from train_connection_models import load_cache

WINDOW = 50_000
DROP = {"MIN_TTL", "MAX_TTL"}
OUT = os.path.join("data_raw", "nf-ton-iot-v3", "node_graphs.npz")


def main():
    d = load_cache(DEFAULT_OUT)
    feat = [str(f) for f in d["feature_names"]]
    keep = [i for i, f in enumerate(feat) if f not in DROP]
    Xf = np.log1p(np.clip(d["X"][:, keep], 0, None)).astype(np.float32)
    src, dst, y, t, attack = d["src"], d["dst"], d["y"], d["t"], d["attack"]
    n, F = Xf.shape
    names = [f"out_{feat[i]}" for i in keep] + [f"in_{feat[i]}" for i in keep] + \
            ["log_flows_sent", "log_flows_received", "log_distinct_dst", "log_distinct_src"]

    X_all, y_all, ip_all, win_all, atk_all = [], [], [], [], []
    e_src, e_dst, e_win = [], [], []
    offsets, starts, ends = [0], [], []
    for w, s in enumerate(range(0, n, WINDOW)):
        e = min(s + WINDOW, n)
        ips, inv = np.unique(np.concatenate([src[s:e], dst[s:e]]), return_inverse=True)
        m, k = e - s, len(ips)
        si, di = inv[:m], inv[m:]
        out_sum = np.zeros((k, F), np.float32); np.add.at(out_sum, si, Xf[s:e])
        in_sum = np.zeros((k, F), np.float32); np.add.at(in_sum, di, Xf[s:e])
        n_out = np.bincount(si, minlength=k).astype(np.float32)
        n_in = np.bincount(di, minlength=k).astype(np.float32)
        pairs = np.unique(si.astype(np.int64) * k + di)
        X = np.hstack([out_sum / np.maximum(n_out, 1)[:, None], in_sum / np.maximum(n_in, 1)[:, None],
                       np.log1p(np.stack([n_out, n_in, np.bincount(pairs // k, minlength=k),
                                          np.bincount(pairs % k, minlength=k)], 1))])
        lab = np.zeros(k, np.int8)
        lab[np.unique(si[y[s:e] == 1])] = 1
        # main attack class each attacker sent (for per-class analysis); -1 for normal devices
        atk = np.full(k, -1, np.int16)
        a = y[s:e] == 1
        for node, cls in zip(si[a], attack[s:e][a]):
            atk[node] = cls
        u = np.minimum(pairs // k, pairs % k); v = np.maximum(pairs // k, pairs % k)
        und = np.unique(u * k + v)
        und = und[(und // k) != (und % k)]
        e_src.append(und // k + offsets[-1]); e_dst.append(und % k + offsets[-1]); e_win.append(np.full(len(und), w))
        X_all.append(X); y_all.append(lab); ip_all.append(ips); win_all.append(np.full(k, w)); atk_all.append(atk)
        offsets.append(offsets[-1] + k); starts.append(t[s]); ends.append(t[e - 1])

    out = dict(X=np.vstack(X_all).astype(np.float32), y=np.concatenate(y_all), ip=np.concatenate(ip_all),
               window=np.concatenate(win_all), attack=np.concatenate(atk_all), edge_src=np.concatenate(e_src),
               edge_dst=np.concatenate(e_dst), edge_window=np.concatenate(e_win), offsets=np.array(offsets),
               t_start=np.array(starts), t_end=np.array(ends), feature_names=np.array(names),
               attack_names=d["attack_names"])
    np.savez(OUT, **out)
    print(f"{OUT}: {len(out['y']):,} devices in {len(starts)} windows, {out['X'].shape[1]} features, "
          f"{out['y'].mean():.2%} attack-sending, {len(out['edge_src']):,} links")


if __name__ == "__main__":
    main()
