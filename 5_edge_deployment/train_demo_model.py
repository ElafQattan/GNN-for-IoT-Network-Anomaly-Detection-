"""
train_demo_model.py  -  Step 5d: train and save the small model used by demo.py
Trains the device-level GraphSAGE exactly as in train_device_models.py (zero-day split: training
windows from the first 60% of the traffic, seed 0), compresses it to 8-bit weights and saves it as
models/graphsage_devices_int8.pt together with the feature statistics, so that demo.py can
run it on new traffic without the dataset.
Needs data_raw/nf-ton-iot-v3/node_graphs.npz.  Usage: python 5_edge_deployment/train_demo_model.py
"""

import sys
import os
import numpy as np
import torch
# the shared code lives in the other step folders
sys.path[:0] = [os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", d)
                for d in ("2_real_data", "3_find_hacked_devices", "4_classify_connections", "5_edge_deployment")]
from train_device_models import DATA, TRAIN, VAL, window_parts, train_gnn, metrics
from compression import quantize_int8, storage_bytes

d = np.load(DATA)
X_raw, y_np, win = d["X"], d["y"].astype(np.int64), d["window"]
n_win = len(d["t_start"])
ei = torch.tensor(np.stack([np.concatenate([d["edge_src"], d["edge_dst"]]),
                            np.concatenate([d["edge_dst"], d["edge_src"]])]), dtype=torch.long)
offsets = np.concatenate([[0], np.cumsum(np.full(n_win, 50_000))])
parts = window_parts(n_win, offsets, "temporal", np.random.default_rng(0), test_start=0.6)[win]
tr, va, te = parts == TRAIN, parts == VAL, parts == 2
mu, sd = X_raw[tr].mean(0), X_raw[tr].std(0) + 1e-6
x = torch.from_numpy(((X_raw - mu) / sd).astype(np.float32))
_, model = train_gnn("sage", x, ei, torch.from_numpy(y_np), torch.from_numpy(tr), torch.from_numpy(va), 0)
small = quantize_int8(model).eval()
with torch.no_grad():
    p = torch.softmax(small(x, ei), 1)[:, 1].numpy()
known = np.isin(d["attack"], np.unique(d["attack"][tr & (y_np == 1)])) & (y_np == 1)
m = metrics(y_np[te & ~known], p[te & ~known])
os.makedirs("models", exist_ok=True)
torch.save({"state_dict": small.state_dict(), "mu": mu, "sd": sd, "f_in": X_raw.shape[1]},
           os.path.join("models", "graphsage_devices_int8.pt"))
print(f"models/graphsage_devices_int8.pt: {storage_bytes(small, int8=True) / 1024:.1f} KB of 8-bit weights; "
      f"zero-day test MCC {m['mcc']:.3f}, attackers detected {m['recall']:.0%}, false alarms {m['fpr']:.1%}")
