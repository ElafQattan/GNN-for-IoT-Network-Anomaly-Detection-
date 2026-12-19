# 6 · Evaluation and optimization

Two jobs:
- **Evaluation:** merge the runs of steps 1–5, compute confidence intervals, and draw the summary figures.
- **Optimization:** make the models small and fast enough for an IoT gateway (pruning, 8-bit weights, TensorFlow Lite), time them on a simulated gateway, and estimate what edge detection costs compared with the cloud.

<p align="center"><img src="figures/zd_summary.png" width="680"></p>

- [Files](#files)
- [Method: pruning and 8-bit weights](#method-pruning-and-8-bit-weights)
- [How to run](#how-to-run)
- [Results: compression and the gateway](#results-compression-and-the-gateway)
- [Results: compressing every device model](#results-compressing-every-device-model)
- [Cost scenario](#cost-scenario-cost_scenariopy)
- [Neo4j](#neo4j)
- [results/, figures/ and models/](#results-figures-and-models)

## Files

**Evaluation** (these read the saved results of the other steps, so they run in seconds without the dataset; `main_figures.py` also reads the prepared dataset for the timeline):

| File | What it does |
|---|---|
| `outputs.py` | Helper: `find(name)` finds a result file in any step's `results/` folder; `figure_path(name)` saves a figure in the `figures/` folder of the step it belongs to (`FIGURE_HOME`, default this step) |
| `collect_results.py` | Merges the known and zero-day runs into `*_final.csv`, written next to their sources |
| `confidence.py` | 95% confidence intervals over the 4 seeds; how sure each model is |
| `main_figures.py` | Overview, graph, timeline, confusion matrices, MCC per model |
| `zero_day_figures.py` | Zero-day summary, why the graph fails, entropy, new network, per attack type, hybrid |
| `extra_figures.py` | Seed spread, model size vs MCC, gateway speed |
| `neo4j/` | One real window as a Neo4j graph ([below](#neo4j)) |

**Optimization:**

| File | What it does |
|---|---|
| `compression.py` | Helper: 8-bit quantization and model size |
| `compress_models.py` | Pruning (50/70/90%) + 8-bit on the connection model (step 5), compared with Random Forests of different sizes |
| `compress_device_models.py` | The same for **every** device model of step 4 (GNNs, MLP, linear models); smaller trees for the tree models |
| `convert_to_tflite.py` | Converts the device GCN and GAT to TensorFlow Lite (needs `requirements-tflite.txt`) |
| `gateway_simulation.py` | Runs the pruned 8-bit connection model (40 KB) on a simulated one-core gateway, window by window |
| `train_demo_model.py` | Trains the 12 KB 8-bit device GraphSAGE used by the demo, live monitoring and the ARM board (step 7) |
| `cost_scenario.py` | Cloud vs edge detection cost for 100 street-cabinet gateways (no dataset needed) |

## Method: pruning and 8-bit weights

*Code: `quantize_int8` in `compression.py`, `prune_model` in `compress_models.py`.*

**8-bit weights.** For each weight matrix $W$ one scale is kept:

$$s = \frac{\max |W|}{127}, \qquad q = \mathrm{clip}\big(\mathrm{round}(W/s), -127, 127\big), \qquad W \approx s \cdot q$$

The device GraphSAGE goes from 47 KB (32-bit) to 12 KB. The microcontroller in step 7 uses exactly these int8 weights.

**Pruning.** The 50 / 70 / 90% weights with the smallest $|w|$ are set to zero, the model is fine-tuned, then stored in 8 bits. Tree models have no weight matrices; they are made smaller with fewer and shallower trees.

**Timing.** Median time per window on one CPU core, the model only; the gateway simulation also times building the graph from 50,000 flows.

## How to run

```bash
# evaluation (seconds)
python 6_evaluation_optimization/collect_results.py
python 6_evaluation_optimization/confidence.py
python 6_evaluation_optimization/main_figures.py
python 6_evaluation_optimization/extra_figures.py
python 6_evaluation_optimization/zero_day_figures.py
python 6_evaluation_optimization/neo4j/export_to_neo4j.py

# optimization
python 6_evaluation_optimization/compress_models.py --test-start 0.6 --unseen-only --tag zd60
python 6_evaluation_optimization/compress_device_models.py
TEST_START=0.6 UNSEEN_ONLY=1 TAG=zd60 python 6_evaluation_optimization/convert_to_tflite.py    # TensorFlow environment
python 6_evaluation_optimization/gateway_simulation.py --test-start 0.6 --unseen-only --tag zd60
python 6_evaluation_optimization/train_demo_model.py
python 6_evaluation_optimization/cost_scenario.py
```

## Results: compression and the gateway

- The connection model (E-GraphSAGE, step 5) goes from 173 KB to **40 KB** (70% pruned + 8-bit) with no loss in MCC. A Random Forest needs 85.2 MB.
- The device GraphSAGE goes from 47 KB to **12 KB** with 8-bit weights; live monitoring and the ARM board use it.
- GCN and GAT also run as TensorFlow Lite models (9.7 KB and 18.8 KB).
- On a simulated gateway with one CPU core, a window of 50,000 flows takes 84 ms. Even in the busiest window it is **39.6 times faster** than the traffic arrives.

<p align="center">
<img src="figures/edge_tradeoff.png" width="420">&nbsp;&nbsp;<img src="figures/gateway_speed.png" width="420">
</p>

## Results: compressing every device model

`compress_device_models.py`, zero-day test, 92 features, **one seed (seed 0)**, so differences of a few hundredths are within run-to-run noise (the 4-seed spread of GraphSAGE is ±0.05).

| Model | Dense 32-bit: MCC, size | 8-bit: MCC, size | Pruned 70% + 8-bit: MCC, size | ms per window |
|---|---|---|---|---|
| GraphSAGE | 0.436, 47.3 KB | 0.432, **12.0 KB** | 0.471, 10.8 KB | 1.4–1.7 |
| SepGNN | 0.428, 32.3 KB | 0.428, 8.5 KB | 0.409, 7.7 KB | 1.7–2.2 |
| MLP | 0.447, 23.8 KB | 0.448, 6.1 KB | 0.477, 5.6 KB | 0.2–0.3 |
| GCN | 0.243, 23.8 KB | 0.243, 6.1 KB | 0.284, 5.6 KB | 2.2–2.9 |
| GAT | 0.240, 24.3 KB | 0.236, 6.7 KB | 0.229, 6.1 KB | 3.0–4.8 |
| Logistic regression | 0.375, 0.36 KB | 0.376, 0.10 KB | – | 0.01 |

| Tree model | Full: MCC, size, ms | Smaller: MCC, size, ms |
|---|---|---|
| XGBoost | 0.686, 864 KB, 2.4 ms (600 trees, depth 6) | 0.627, 111 KB, 1.3 ms (100 trees, depth 3) |
| Random Forest | 0.689, 5,689 KB, 92 ms (200 trees) | 0.623, 343 KB, 3.8 ms (10 trees, depth 8) |
| Decision Tree | 0.513, 20.5 KB (full) | 0.583, 5.7 KB (depth 6) |

- 8-bit weights change the MCC of every neural model by at most 0.005 and make it about 4 times smaller.
- XGBoost and Random Forest stay about 10–470 times larger than the 8-bit GraphSAGE, and lose MCC when they are made smaller; they keep the highest zero-day MCC.

## Cost scenario (`cost_scenario.py`)

A district with 100 street cabinets, each with a gateway. **Cloud:** every gateway sends all its flow records. **Edge:** every gateway runs the 40 KB connection model and sends only alerts.

- Measured: the size of the NF-ToN-IoT-v3 flow records (5.30 GB over 6 days; `--dataset` measures them again from the CSV) and the model sizes in `results/edge_real_final.csv`.
- Assumed (options): `--sites 100`, `--price-per-gb 2`, `--hardware-per-site 85`, `--days-per-month 31`.

```
Step 1  data per site per month : 5.30 GB / 6 days * 31 = 27.4 GB
Step 2  cloud cost per year     : 27.4 * 12 * 100 * $2 = $65,760  ($5,480 per month)
Step 3  edge cost, one time     : 100 * $85 = $8,500
Step 4  payback                 : 8,500 / 5,480 = 1.55 months
Step 5  after 3 years            : cloud $197,280, edge $8,500, saving $188,780 (96%)
Step 6  model update, 100 sites   : Random Forest 8.3 GiB, GraphSAGE 3.9 MiB (2,189 times smaller)
```
These are **estimates** for comparing the two designs, not measured costs. With the exact recording length and a 30-day month (`--exact-days --days-per-month 30`): 26.4 GB, $63,360 per year, payback 1.61 months.

<p align="center"><img src="figures/cost_roi.png" width="560"></p>

## Neo4j

One real test window (window 504: 278 devices, 297 links, 3 attackers) as a Neo4j graph.

| File | What it is |
|---|---|
| `neo4j/export_to_neo4j.py` | Writes the two CSV files and `import.cypher` |
| `neo4j/devices.csv`, `neo4j/connections.csv` | The devices and their links |
| `neo4j/import.cypher` | Copy the CSV files into the Neo4j `import` folder, then run this file |

Show every attacker and the devices it talked to:
```cypher
MATCH (a:Attacker)-[r:TALKS_TO]-(v:Device) RETURN a, r, v
```

## results/, figures/ and models/

Training logs are in [`results/logs/`](results/logs/). `*_final.csv` are copies made by `collect_results.py`.

| File | Made by | What is in it |
|---|---|---|
| [`results/mcc_ci.csv`](results/mcc_ci.csv) | `confidence.py` | Mean, std and 95% confidence interval of the MCC per model |
| `results/confidence_summary.csv`, `figures/confidence_hist.png` | `confidence.py` | How sure each model is about attackers and normal devices |
| `results/edge_real_seed0_zd60.csv`, `edge_real_final.csv` | `compress_models.py` | MCC, size and speed of every pruned / 8-bit connection model and of the Random Forests |
| [`results/compress_device_models.csv`](results/compress_device_models.csv) | `compress_device_models.py` | Every device model: MCC, size and time per variant |
| `results/tflite_edge_zd60.csv`, `tflite_edge_final.csv` | `convert_to_tflite.py` | GCN and GAT in PyTorch vs TensorFlow Lite: size and MCC |
| `results/edge_demo_zd60.csv`, `edge_demo_final.csv` | `gateway_simulation.py` | Time per window on the simulated gateway, alarms and attacks |
| [`results/cost_scenario.csv`](results/cost_scenario.csv), `figures/cost_roi.png` | `cost_scenario.py` | Cloud vs edge cost |
| [`results/reproduction_check.txt`](results/reproduction_check.txt) | by hand, from re-runs | Which saved results were re-run from scratch and how they compare |
| `figures/fig_overview.png`, `zd_summary.png` | `main_figures.py`, `zero_day_figures.py` | Overview of the whole study; zero-day summary |
| `figures/mcc_spread.png` | `extra_figures.py` | MCC of every seed with its 95% interval |
| `figures/edge_tradeoff.png`, `gateway_speed.png` | `extra_figures.py` | Model size vs MCC; gateway speed per window |
| `models/graphsage_devices_int8.pt` | `train_demo_model.py` | The 12 KB device GraphSAGE (demo, live monitoring, ARM board) |
| `models/gcn_devices.tflite`, `gat_devices.tflite` | `convert_to_tflite.py` | TensorFlow Lite models |

Figures about one step (for example the graph ablation) are saved in that step's `figures/` folder; only the summaries across steps stay here.

**Next:** [step 7, edge deployment and monitoring](../7_edge_deployment/).
