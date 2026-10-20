"""
make_demo_window.py  -  Step 5e: save one real test window for demo.py
Saves one real 16-minute zero-day test window (the one with the most attacking devices) as
examples/sample_window.npz,
ready for the TensorFlow Lite demo: device features standardised with the training-period
statistics (exactly as in convert_to_tflite.py), the GCN-normalised adjacency, the GAT neighbour mask,
the IP address and the true label of every device.
Needs data_raw/nf-ton-iot-v3/node_graphs.npz (build_device_graphs.py).  Usage: python 5_edge_deployment/make_demo_window.py
"""

import os
import numpy as np

DATA = os.path.join("data_raw", "nf-ton-iot-v3", "node_graphs.npz")
d = np.load(DATA)
X_raw, y, win, off = d["X"], d["y"].astype(np.int64), d["window"], d["offsets"]
n_win = len(d["t_start"])

# same training windows and statistics as convert_to_tflite.py (seed 0, train = first 60%, 25% of them validation)
rng = np.random.default_rng(0)
parts = np.full(n_win, 3)
for w in range(n_win):
    if w * 50_000 < 0.6 * n_win * 50_000:
        parts[w] = 1 if rng.random() < 0.25 else 0
tr = np.isin(win, np.flatnonzero(parts == 0))
mu, sd = X_raw[tr].mean(0), X_raw[tr].std(0) + 1e-6

# the example window is chosen WITHOUT looking at any model output: the zero-day test window
# (last 40% of the traffic) with the most devices sending attack types never seen in training
atk = d["attack"]
zero_day = (y == 1) & ~np.isin(atk, np.unique(atk[tr & (y == 1)]))
test_w = [w for w in range(n_win) if w * 50_000 >= 0.6 * n_win * 50_000]
w = max(test_w, key=lambda w: int(zero_day[off[w]:off[w + 1]].sum()))
k = off[w + 1] - off[w]
A = np.eye(k, dtype=np.float32)
for s, t, ew in zip(d["edge_src"], d["edge_dst"], d["edge_window"]):
    if ew == w:
        A[s - off[w], t - off[w]] = A[t - off[w], s - off[w]] = 1
deg = A.sum(1)
os.makedirs("examples", exist_ok=True)
ips = np.array([".".join(str((int(v) >> s) & 255) for s in (24, 16, 8, 0)) for v in d["ip"][off[w]:off[w + 1]]])
np.savez_compressed(os.path.join("examples", "sample_window.npz"),
                    x=((X_raw[off[w]:off[w + 1]] - mu) / sd).astype(np.float32),
                    a_hat=(A / np.sqrt(deg[:, None] * deg[None, :])).astype(np.float32),
                    mask=np.where(A > 0, 0, -1e9).astype(np.float32),
                    edge_index=np.argwhere(np.triu(A, 1) > 0).T.astype(np.int64),
                    y=y[off[w]:off[w + 1]], scored=~((y == 1) & ~zero_day)[off[w]:off[w + 1]],
                    attack=np.array(d["attack_names"])[atk[off[w]:off[w + 1]]], ip=ips, window=w)
print(f"examples/sample_window.npz: window {w}, {k} devices, "
      f"{int(zero_day[off[w]:off[w + 1]].sum())} sending zero-day attacks")
