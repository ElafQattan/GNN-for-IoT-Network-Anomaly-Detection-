# Step 5 - Edge deployment

Making the GNN small and fast enough for an IoT gateway.

| File | What it does | Output |
|---|---|---|
| `compression.py` | Helper: 8-bit quantization and model size | - |
| `compress_models.py` | Pruning (50/70/90%) + 8-bit, compared with Random Forests of different sizes | `results/edge_real_*.csv` |
| `convert_to_tflite.py` | Converts GCN and GAT to TensorFlow Lite (needs `requirements-tflite.txt`) | `models/*.tflite` |
| `gateway_simulation.py` | Runs the 40 KB GraphSAGE on a simulated one-core gateway, window by window | `results/edge_demo_*.csv` |
| `train_demo_model.py` | Trains the small device model for the demo | `models/graphsage_devices_int8.pt` |
| `make_demo_window.py` | Saves one real test window | `examples/sample_window.npz` |
| `demo.py` | **The demo** (no dataset needed) | prints the attackers it found |

**Result:** 173 KB -> 40 KB with no loss; at least 39.6 times faster than the traffic arrives.

```bash
python 5_edge_deployment/demo.py
```
