# Step 5 - Model optimization

Making the GNN small and fast enough for an IoT gateway.

| File | What it does | Output |
|---|---|---|
| `compression.py` | Helper: 8-bit quantization and model size | - |
| `compress_models.py` | Pruning (50/70/90%) + 8-bit, compared with Random Forests of different sizes | `results/edge_real_*.csv` |
| `convert_to_tflite.py` | Converts GCN and GAT to TensorFlow Lite (needs `requirements-tflite.txt`) | `models/*.tflite` |
| `gateway_simulation.py` | Runs the pruned 8-bit connection model (40 KB) on a simulated one-core gateway, window by window | `results/edge_demo_*.csv` |
| `train_demo_model.py` | Trains the 12 KB 8-bit device model (demo, step 9, step 10) | `models/graphsage_devices_int8.pt` |
| `make_demo_window.py` | Saves one real test window | `examples/sample_window.npz` |
| `demo.py` | **The demo** (no dataset needed) | prints the attackers it found |

**Result:** connection model 173 KB -> 40 KB with no loss; device model 47 KB -> 12 KB; at least 39.6 times faster than the traffic arrives.

```bash
python 05_model_optimization/demo.py
```
