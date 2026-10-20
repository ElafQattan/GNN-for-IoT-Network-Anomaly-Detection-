"""
demo.py  -  Step 5f: the demo, runs in seconds without the dataset
Runs our best device detector - GraphSAGE with 8-bit weights (models/graphsage_devices_int8.pt,
trained on the first 60% of the traffic) - on one real 16-minute window from the zero-day test
period (examples/sample_window.npz). No dataset download and no training needed.

The window was chosen without looking at any model output: it is the zero-day test window with the
most attacking devices. Usage (PyTorch + PyTorch Geometric):  python 5_edge_deployment/demo.py
"""

import sys
import os
import time
import numpy as np
import torch
# the shared code lives in the other step folders
sys.path[:0] = [os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", d)
                for d in ("2_real_data", "3_find_hacked_devices", "4_classify_connections", "5_edge_deployment")]
from train_device_models import GNN

ex = np.load(os.path.join("examples", "sample_window.npz"))
ckpt = torch.load(os.path.join("models", "graphsage_devices_int8.pt"), weights_only=False)
model = GNN("sage", ckpt["f_in"])
model.load_state_dict(ckpt["state_dict"])
model.eval()

x = torch.from_numpy(ex["x"])
e = torch.from_numpy(ex["edge_index"])
ei = torch.cat([e, e.flip(0)], 1)                      # links in both directions
y, ips = ex["y"], ex["ip"]
t0 = time.perf_counter()
with torch.no_grad():
    p = torch.softmax(model(x, ei), 1)[:, 1].numpy()   # attack probability per device
ms = (time.perf_counter() - t0) * 1000

# as in the paper, devices sending an attack type already seen in training stay in the graph but are not scored
s = ex["scored"]
flag = (p >= 0.5) & s
zd = (y == 1) & s
print(f"Window {int(ex['window'])}: {len(y)} devices, {int(zd.sum())} sending zero-day attacks")
print(f"GraphSAGE, 8-bit weights, {ms:.1f} ms on one CPU\n")
print(f"  zero-day attackers found : {int((flag & zd).sum())} of {int(zd.sum())}")
print(f"  false alarms             : {int((flag & (y == 0)).sum())} of {int((y == 0).sum())} normal devices\n")
print("  Devices flagged (highest attack probability first):")
for i in np.flatnonzero(flag)[np.argsort(-p[flag])]:
    print(f"    {ips[i]:<16} p = {p[i]:.2f}   {'ATTACKER (' + str(ex['attack'][i]) + ')' if y[i] else 'normal (false alarm)'}")
