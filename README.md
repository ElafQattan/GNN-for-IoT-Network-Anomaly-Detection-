# Can Graph Neural Networks Detect Zero-Day Attacks on IoT Devices?

Code, results and trained models for our study of **graph neural networks (GNNs) against zero-day attacks** on real smart-city IoT traffic (paper submitted to ICAISC 2027).

A *zero-day attack* is an attack type that a detector never saw during training. Even a new attack usually changes **who talks to whom** in the network, and GNNs learn exactly from these communication links. We test this on **27.5 million real network flows** (NF-ToN-IoT-v3): every model is trained on the first 60% of the traffic and tested on the remaining 40%, which contains **five attack types never seen in training**.

<p align="center"><img src="figures/fig_overview.png" width="480"></p>

## Main results

**GNNs detect far more zero-day attacks than a Random Forest**, even though the Random Forest is the best model on attacks it has already seen.

| | Best GNN | Random Forest |
|---|---|---|
| Compromised devices detected (zero-day) | **GraphSAGE: 70%** | 17% |
| Attack connections detected (zero-day) | **GCN: 90.6%** | 79.3% |
| Size after pruning + 8-bit quantization | **GraphSAGE: 40 KB** | 85.2 MB |

<details>
<summary><b>Full result tables</b> (mean over 4 seeds; GCN/GAT on connections: 2 seeds)</summary>

**Finding compromised devices (node classification)**

| Model | Accuracy | MCC zero-day | Attackers detected | False alarms | MCC known attacks |
|---|---|---|---|---|---|
| GraphSAGE | 97.2% | 0.441 | 70% | 2.4% | 0.809 |
| GAT | 92.5% | 0.269 | 66% | 7.2% | 0.627 |
| GCN | 93.7% | 0.261 | 62% | 5.8% | 0.622 |
| MLP (no graph) | 97.7% | 0.478 | 70% | 1.9% | 0.801 |
| Random Forest | 98.9% | 0.372 | 17% | 0.0% | 0.914 |
| Linear SVM | 97.0% | 0.412 | 67% | 2.6% | 0.783 |
| Logistic regression | 97.1% | 0.427 | 70% | 2.6% | 0.774 |

**Classifying single connections (edge classification)**

| Model | MCC zero-day | Attacks detected | Alerts correct | MCC known attacks |
|---|---|---|---|---|
| GCN | 0.777 | 90.6% | 87.4% | 0.936 |
| GraphSAGE | 0.676 | 74.8% | 89.8% | 0.932 |
| GAT | 0.566 | 64.6% | 86.4% | 0.935 |
| Random Forest | 0.773 | 79.3% | 95.9% | 0.889 |
| Logistic regression | 0.685 | 81.0% | 86.3% | 0.753 |
| Linear SVM | 0.664 | 77.8% | 86.6% | 0.757 |
| MLP (no graph) | 0.656 | 71.5% | 90.3% | 0.863 |

**Edge deployment (zero-day test, seed 0)**

| Model | Variant | Size | MCC |
|---|---|---|---|
| GraphSAGE (connections) | 32-bit | 173 KB | 0.583 |
| GraphSAGE (connections) | 8-bit | 120 KB | 0.582 |
| GraphSAGE (connections) | **70% pruned + 8-bit** | **40 KB** | **0.661** |
| GraphSAGE (connections) | 90% pruned + 8-bit | 14 KB | 0.550 |
| Random Forest | 100 trees | 85.2 MB | 0.759 |
| Random Forest | 10 trees, depth 8 | 254 KB | 0.703 |
| GCN (devices) | TensorFlow Lite, 8-bit | 9.7 KB | 0.323 |
| GAT (devices) | TensorFlow Lite, 8-bit | 18.8 KB | 0.207 |

On a simulated gateway with **one CPU core**, the 40 KB GraphSAGE built the graphs and classified all 11,008,104 test flows in time order, **at least 39.6× faster than the traffic arrived** (median 84 ms per 50,000-flow window).
</details>

<p align="center">
<img src="figures/fig_confusion.png" width="400">&nbsp;&nbsp;<img src="figures/fig_mcc.png" width="400">
</p>

**Why accuracy is not enough:** only 276 of 20,397 test devices are attacking, so a detector that calls *every* device normal reaches 98.6% accuracy. We therefore rank models by the **Matthews correlation coefficient (MCC)**, which is high only when a model finds the attackers *and* avoids false alarms. The Random Forest has the highest accuracy (98.9%) but misses 83% of the zero-day attackers.

### Training curves, spread over seeds, edge deployment

**Training (device level, zero-day split, seed 0).** Every model is trained for 300 epochs here so the whole curve is visible. The dot marks the epoch that early stopping keeps, which is the lowest validation loss before 30 epochs without improvement. Training and validation loss stay close, so weight decay, dropout and early stopping keep the models from overfitting. The right panel is drawn for illustration only and is never used to choose a model.

<p align="center"><img src="figures/training_curves.png" width="820"></p>

| Model | Epoch kept | Training loss | Validation loss | Validation MCC | Zero-day MCC |
|---|---|---|---|---|---|
| GraphSAGE | 187 | 0.021 | 0.041 | 0.849 | 0.434 |
| GAT | 157 | 0.095 | 0.133 | 0.594 | 0.240 |
| GCN | 287 | 0.124 | 0.164 | 0.602 | 0.242 |
| MLP | 193 | 0.032 | 0.037 | 0.817 | 0.449 |

All four models score much lower on zero-day attacks than on validation data from the training period. Detecting attack types that never appeared in training is the hard part of the problem.

**Spread over seeds (device level).** Each dot is one run (seed); each bar is the mean with its 95% confidence interval. On known attacks the Random Forest is best and very stable. On zero-day attacks its runs scatter between 0.20 and 0.59, while GraphSAGE stays between 0.37 and 0.50.

<p align="center"><img src="figures/mcc_spread.png" width="820"></p>

**Model size against quality, and speed on a gateway.** Pruning 70% of the GraphSAGE weights and storing them as 8-bit numbers shrinks the model from 173 KB to 40 KB without losing MCC. A Random Forest needs about 250 KB or more to do better. On one CPU core, every 50,000-flow window is processed far below the real-time limit.

<p align="center">
<img src="figures/edge_tradeoff.png" width="420">&nbsp;&nbsp;<img src="figures/gateway_speed.png" width="420">
</p>

## Try it in 10 seconds (no dataset needed)

`models/graphsage_devices_int8.pt` is our best device detector (GraphSAGE, 8-bit weights, trained on the first 60% of the traffic). `examples/sample_window.npz` is one real 16-minute window from the zero-day test period, chosen **without looking at any model output** (the test window with the most devices sending attack types never seen in training).

```bash
python src/demo_graphsage.py
```
```
Window 502: 724 devices, 5 sending zero-day attacks
GraphSAGE, 8-bit weights, 10.4 ms on one CPU

  zero-day attackers found : 5 of 5
  false alarms             : 2 of 719 normal devices
```
One window is only an illustration; the tables above are the full results over the whole test period.

## How it works

| Step | What happens | Script |
|---|---|---|
| 1. Data | NF-ToN-IoT-v3: 27,520,260 NetFlow records over six days, nine attack types | `prepare_nf_ton_iot.py` |
| 2. Data audit | 85.3% of flows are exact repeats and 57.4% of attack flows look exactly like a normal flow, so a random split would put copies of the same traffic in training and test. TTL alone reaches MCC 0.674 because it identifies the attackers' machines, so it is removed. | `audit_data.py`, `ttl_shortcut.py` |
| 3. Graphs | Traffic is cut into 551 windows of 50,000 flows (≈16 min). **Device graph:** devices are nodes, linked if they exchanged a flow. **Flow graph:** every connection is an edge to classify. | `node_dataset.py`, `nf_temporal_gnn.py` |
| 4. Zero-day split | Train on the first 60% of the traffic, test on the last 40%. One attack type in the test period was seen in training; it stays in the graphs but is not scored. | (inside the experiment scripts) |
| 5. Models | GNNs: GCN, GAT, GraphSAGE. Baselines: MLP (same network without graph layers), Random Forest, linear SVM, logistic regression. | `node_classification.py`, `nf_temporal_gnn.py` |
| 6. Edge | Magnitude pruning (50/70/90%) + 8-bit quantization (q = round(w/s), s = max\|w\|/127), TensorFlow Lite, one-core gateway simulation. | `edge_real.py`, `tflite_edge.py`, `edge_demo.py` |

<p align="center">
<img src="figures/fig_timeline.png" width="400">&nbsp;&nbsp;<img src="figures/fig_graph.png" width="400">
</p>

## Reproduce everything

**1. Environment** (Python 3.10, CPU only)
```bash
pip install -r requirements.txt            # PyTorch, PyTorch Geometric, scikit-learn, ...
pip install -r requirements-tflite.txt     # only for the TensorFlow Lite step (separate environment)
```

**2. Dataset.** Download NF-ToN-IoT-v3 (see [`data/README.md`](data/README.md)) and run, from the repository root:
```bash
python src/prepare_nf_ton_iot.py path/to/NF-ToN-IoT-v3.zip      # -> data_raw/nf-ton-iot-v3/nf_ton_iot_v3_cache.npz
```

**3. All experiments, in order** (run times are rough, on a laptop CPU). [`scripts/run_all.ps1`](scripts/run_all.ps1) (Windows) and [`scripts/run_all.sh`](scripts/run_all.sh) (Linux/macOS) run every step below with the exact settings of the paper.

| # | Experiment | Command (shortened, see the run script) | Output | Run time |
|---|---|---|---|---|
| 1 | Data audit | `audit_data.py`, `ttl_shortcut.py` | `results/data_audit.txt`, `ttl_shortcut.txt` | long |
| 2 | Device graphs | `node_dataset.py` | `data_raw/.../node_graphs.npz` | minutes |
| 3 | Devices, known attacks | `node_classification.py --protocols random --tag known` | `node_classification_known.csv` | < 1 h |
| 4 | Devices, zero-day | `node_classification.py --protocols temporal --test-start 0.6 --unseen-only --tag zd60` | `node_classification_zd60.csv` | < 1 h |
| 5 | Connections, known attacks | `nf_temporal_gnn.py --protocols random ...` (3 runs) | `nf_ton_iot_v3_results_*.csv` | hours |
| 6 | Connections, zero-day | `nf_temporal_gnn.py --protocols temporal --test-start 0.6 --unseen-only ...` (3 runs) | `nf_ton_iot_v3_results_zd60*.csv` | hours |
| 7 | Merge into final results | `build_final_results.py` | `results/*_final.*` | seconds |
| 8 | Confidence scores | `confidence_scores.py` | `confidence_summary.csv`, `mcc_ci.csv` | seconds |
| 9 | Pruning + 8-bit | `edge_real.py --test-start 0.6 --unseen-only --tag zd60` | `edge_real_seed0_zd60.csv` | ~1 h |
| 10 | Gateway simulation | `edge_demo.py --test-start 0.6 --unseen-only --tag zd60` | `edge_demo_zd60.csv` | < 1 h |
| 11 | TensorFlow Lite | `TEST_START=0.6 UNSEEN_ONLY=1 TAG=zd60 python src/tflite_edge.py` | `tflite_edge_zd60.csv`, `models/*.tflite` | < 1 h |
| 12 | Figures | `paper_figures.py`, `results_figures.py` | `figures/*.png` | minutes |
| 13 | Neo4j export | `neo4j_export.py` | `neo4j/` | seconds |
| 14 | Demo model | `train_demo_model.py`, `make_example.py` | `models/graphsage_devices_int8.pt`, `examples/` | minutes |
| 15 | Training curves | `training_curves.py` | `training_curves.csv`, `figures/training_curves.png` | ~3 min |

All results of our runs are already in [`results/`](results/) (with the training logs in `results/logs/`), so steps 7, 8 and 12 can be re-run immediately without the long experiments.

## Neo4j

[`neo4j/`](neo4j/) contains one real test window as a property graph (`devices.csv`, `connections.csv`) and `import.cypher`. After importing, this query shows every attacker with the devices it touched:
```cypher
MATCH (a:Attacker)-[r:TALKS_TO]-(v:Device) RETURN a, r, v
```

## Repository structure

```
src/        all experiment code (run from the repository root)
results/    every result file used in the paper (+ logs/)
figures/    the paper figures (fig_*) and the extra figures shown above
models/     trained models: GraphSAGE 8-bit (PyTorch), GCN and GAT (TensorFlow Lite)
examples/   one real test window for the demo
neo4j/      one window as a Neo4j graph
scripts/    run_all.ps1 / run_all.sh: every experiment in order
data/       how to download the dataset (the data itself is not in the repository)
```

## Notes

- **Scope.** This repository contains only the experiments reported in the paper. Earlier exploratory work (a synthetic network, federated learning, other split protocols) is not included.
- **Limitations.** All results come from one testbed; the connection-level GCN and GAT use two seeds; speed was measured on a laptop CPU, not on IoT hardware.

## Authors

Jana Wasfi and Elaf Qattan, supervised by Dr. Wael Alheadary, College of Computer Science and Engineering, Taibah University, Madinah, Saudi Arabia.

## License

Code: MIT (see [`LICENSE`](LICENSE)). The NF-ToN-IoT-v3 dataset belongs to its authors; please cite it when you use it.
