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

## Research workflow

**Question.** Can the trained detector be made small and fast enough for an edge gateway without materially degrading detection?

**Method.** Apply pruning and 8-bit quantization, export supported models to TensorFlow Lite, then measure model size, prediction quality, and simulated gateway throughput. The small demo is a convenience path and is distinct from the full experimental evaluation.

**Evaluation.** Compare compressed and original models on the same test data. Treat model inference time separately from the time needed to build a graph from raw flows.

**Artifacts.** Model files remain in `models/`, demo input remains in `examples/`, and CSV outputs remain in `results/`. Paths are preserved because executable files and tests must not be changed.


## Methodology hand-off

- **Input:** candidate models and evaluation evidence from device detection and cross-dataset experiments.
- **Processing:** compare model quality, combine or compress models only where the documented experiment supports it, and prepare the selected edge model.
- **Evidence:** report predictive metrics alongside model size and inference cost; these measure different trade-offs.
- **Interpretation:** the best model depends on the evaluation target. Do not assume one model is best for both zero-day detection and new-network transfer.
- **Next:** [ARM Cortex deployment](../10_arm_cortex/README.md), followed by [live monitoring](../09_live_monitoring/README.md).

Existing scripts and output paths are unchanged.