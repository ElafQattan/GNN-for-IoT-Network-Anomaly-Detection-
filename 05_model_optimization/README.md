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
| `cost_scenario.py` | Cost of cloud against edge detection for 100 street-cabinet gateways in Madinah (no dataset needed) | `results/cost_scenario.csv`, `figures/cost_roi.png` |

**Result:** connection model 173 KB -> 40 KB with no loss; device model 47 KB -> 12 KB; at least 39.6 times faster than the traffic arrives.

```bash
python 05_model_optimization/demo.py
```

## Cost scenario (`cost_scenario.py`)

A district with 100 street cabinets, each with a gateway. **Cloud:** every gateway sends all its flow records. **Edge:** every gateway runs the 40 KB GraphSAGE and sends only alerts.

- Measured: the size of the NF-ToN-IoT-v3 flow records (5.30 GB over 6 days; `--dataset` measures them again from the CSV) and the model sizes in `results/edge_real_final.csv`.
- Assumed (options): `--sites 100`, `--price-per-gb 2`, `--hardware-per-site 85`, `--days-per-month 31`.

```bash
python 05_model_optimization/cost_scenario.py
```
```
Step 1  data per site per month : 5.30 GB / 6 days * 31 = 27.4 GB
Step 2  cloud cost per year     : 27.4 * 12 * 100 * $2 = $65,760  ($5,480 per month)
Step 3  edge cost, one time     : 100 * $85 = $8,500
Step 4  payback                 : 8,500 / 5,480 = 1.55 months
Step 5  after 3 years            : cloud $197,280, edge $8,500, saving $188,780 (96%)
Step 6  model update, 100 sites   : Random Forest 8.3 GiB, GraphSAGE 3.9 MiB (2,189 times smaller)
```
These are estimates for comparing the two designs, not measured costs. With the exact recording length and a 30-day month (`--exact-days --days-per-month 30`): 26.4 GB, $63,360 per year, payback 1.61 months.

<p align="center"><img src="figures/cost_roi.png" width="560"></p>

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