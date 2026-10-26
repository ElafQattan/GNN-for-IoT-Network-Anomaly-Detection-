# GNN for IoT Network Anomaly Detection

Course project and code of our ICAISC 2027 paper *"Graph Neural Networks for Zero-Day Attack Detection in IoT Networks"*.

When an IoT device is hacked, it starts talking to devices it normally ignores. A **graph neural network (GNN)** can see this, because it looks at each device together with its neighbours. We built GNN detectors step by step: first on a small synthetic network (the course task), then on 27.5 million real network flows with attacks the models had never seen (**zero-day attacks**), and finally as a small model for an IoT gateway.

<p align="center"><img src="figures/fig_overview.png" width="460"></p>

## Results in short

| | Best GNN | Random Forest |
|---|---|---|
| Synthetic network: accuracy | GAT: 94.8% | 83.0% |
| Real traffic: hacked devices found (zero-day) | GraphSAGE: 70% | 17% |
| Real traffic: attack connections found (zero-day) | GCN: 90.6% | 79.3% |
| Model size after compression | GraphSAGE: 40 KB | 85.2 MB |

## Try it (no dataset needed)

```bash
pip install -r requirements.txt
python 5_edge_deployment/demo.py
```
```
Window 502: 724 devices, 5 sending zero-day attacks
  zero-day attackers found : 5 of 5
  false alarms             : 2 of 719 normal devices
```

---

## How the repository is organised

One folder per step, numbered in the order we did the work. Every folder has its own short README.

```
1_synthetic_network/     Step 1  the course task: a 100-device network we built ourselves
2_real_data/             Step 2  the real dataset: checks and building the graphs
3_find_hacked_devices/   Step 3  GNNs that find hacked devices (node classification)
4_classify_connections/  Step 4  GNNs that classify every connection (edge classification)
5_edge_deployment/       Step 5  pruning, 8-bit, TensorFlow Lite, gateway simulation, demo
6_results/               Step 6  collects the results and draws the figures
7_neo4j/                 Step 7  one real window as a Neo4j graph

results/    every result file (and training logs in results/logs/)
figures/    every figure
models/     the trained small models
examples/   one real test window for the demo
data/       how to get the dataset (data/synthetic/ holds the synthetic network)
scripts/    run_all.ps1 / run_all.sh: all steps in order
```

## Where to find each idea in the code

| Idea | File | Where |
|---|---|---|
| Building the synthetic network | `1_synthetic_network/build_network.py` | the whole file |
| GCN and GAT (synthetic) | `1_synthetic_network/models.py` | `class GCN`, `class GAT` |
| Cross-validation | `1_synthetic_network/train_and_compare.py` | `RepeatedStratifiedKFold` |
| Building a graph from real traffic | `2_real_data/build_device_graphs.py` | the loop over windows in `main` |
| Removing the TTL shortcut | `2_real_data/check_ttl.py` | the whole file |
| GCN, GAT, GraphSAGE (message passing) | `3_find_hacked_devices/train_device_models.py` | `class GNN` |
| Zero-day split (train on the past, test on the future) | `3_find_hacked_devices/train_device_models.py` | `window_parts` |
| Class weights (attacks are rare) | `3_find_hacked_devices/train_device_models.py` | `train_gnn` |
| **Overfitting:** L2 weight decay, dropout, early stopping | `3_find_hacked_devices/train_device_models.py` | `train_gnn` and `GNN.forward` (comments mark each one) |
| Training curves (epochs) | `3_find_hacked_devices/training_curves.py` | the whole file |
| MCC and false alarms | `3_find_hacked_devices/train_device_models.py` | `metrics` |
| Connection model (E-GraphSAGE) | `4_classify_connections/train_connection_models.py` | `class EdgeGNN`, `train_neural` |
| Pruning | `5_edge_deployment/compress_models.py` | `prune_model` |
| 8-bit quantization | `5_edge_deployment/compression.py` | `quantize_int8` |
| TensorFlow Lite | `5_edge_deployment/convert_to_tflite.py` | the whole file |
| Gateway simulation | `5_edge_deployment/gateway_simulation.py` | the loop over test windows |
| Confidence intervals | `6_results/confidence.py` | the whole file |
| Neo4j | `7_neo4j/export_to_neo4j.py`, `7_neo4j/import.cypher` | |

---

## Running the project step by step

**Setup:** Python 3.10, CPU only. Run every command from the repository root.
```bash
pip install -r requirements.txt           # PyTorch, PyTorch Geometric, scikit-learn, ...
pip install -r requirements-tflite.txt    # only for TensorFlow Lite, in a separate environment
```
All our results are already in [`results/`](results/), so you can check any step without running it. [`scripts/run_all.ps1`](scripts/run_all.ps1) (Windows) and [`scripts/run_all.sh`](scripts/run_all.sh) run everything in order.

### Step 1 - The synthetic network ([`1_synthetic_network/`](1_synthetic_network/))

```bash
python 1_synthetic_network/build_network.py
python 1_synthetic_network/train_and_compare.py
python 1_synthetic_network/synthetic_figures.py
```
100 devices, 200 links, 15 hacked devices that are linked more to each other. Their own features look almost normal, so the clue is in the links.

<p align="center"><img src="figures/synthetic_network.png" width="420"></p>

| Model | Accuracy | MCC |
|---|---|---|
| GAT | 94.8% | 0.829 |
| GCN | 93.6% | 0.759 |
| Random Forest | 83.0% | 0.030 |
| SVM | 71.8% | 0.162 |
| GAT without the links | 71.2% | 0.231 |

The GNNs pass the 90% target. Without the links, GAT falls to 71.2%: the links are what helps.

<p align="center"><img src="figures/synthetic_curves.png" width="700"></p>

After about 60 epochs the validation loss of GAT goes up while the training loss keeps falling: a sign of overfitting. This is why we added early stopping in step 3.

### Step 2 - The real data ([`2_real_data/`](2_real_data/))

```bash
python 2_real_data/prepare_dataset.py path/to/NF-ToN-IoT-v3.zip
python 2_real_data/check_data.py path/to/NF-ToN-IoT-v3.zip
python 2_real_data/check_ttl.py
python 2_real_data/build_device_graphs.py
```
```
Saved 27,520,260 flows x 46 features
unique feature vectors: 4,046,898 of 27,520,260 (85.3% of rows are repeats of an earlier row)
random    TTL-only depth-3 tree: MCC = 0.674
node_graphs.npz: 59,951 devices in 551 windows, 92 features, 2.94% attack-sending, 74,999 links
```
- 85% of the flows are repeats, so a random split makes results look too good. We therefore test on later traffic.
- The TTL field alone gives MCC 0.674 because it recognises the attackers' computers, so we removed it.
- The traffic is cut into windows of 50,000 flows (about 16 minutes); each window is one graph.

<p align="center"><img src="figures/fig_graph.png" width="420"></p>

### Step 3 - Finding the hacked devices ([`3_find_hacked_devices/`](3_find_hacked_devices/))

```bash
python 3_find_hacked_devices/train_device_models.py --protocols random --tag known
python 3_find_hacked_devices/train_device_models.py --protocols temporal --test-start 0.6 --unseen-only --tag zd60
python 3_find_hacked_devices/training_curves.py
```
**Zero-day test:** train on the first 60% of the traffic, test on the last 40%, which contains attack types never seen in training.

<p align="center"><img src="figures/fig_timeline.png" width="420"></p>

| Model | Accuracy | Hacked devices found | False alarms | MCC |
|---|---|---|---|---|
| GraphSAGE | 97.2% | 70% | 2.4% | 0.441 |
| GAT | 92.5% | 66% | 7.2% | 0.269 |
| GCN | 93.7% | 62% | 5.8% | 0.261 |
| MLP (no graph) | 97.7% | 70% | 1.9% | 0.478 |
| Random Forest | 98.9% | 17% | 0.0% | 0.372 |
| Linear SVM | 97.0% | 67% | 2.6% | 0.412 |
| Logistic regression | 97.1% | 70% | 2.6% | 0.427 |

Random Forest has the highest accuracy but finds only 17% of the hacked devices: it calls almost everything normal. This is why we compare models by **MCC**, which is high only when a model finds the attackers *and* raises few false alarms.

<p align="center"><img src="figures/training_curves.png" width="760"></p>

The dot on each curve is the epoch that early stopping keeps (GraphSAGE: epoch 187). Training and validation loss stay close, so there is no overfitting.

### Step 4 - Classifying connections ([`4_classify_connections/`](4_classify_connections/))

```bash
python 4_classify_connections/train_connection_models.py --protocols temporal --val-mode train_windows \
       --test-start 0.6 --unseen-only --epochs 30 --patience 5 --drop-features MIN_TTL MAX_TTL --tag zd60
```
```
  training E-GNN (graph)...
    epoch 01 | train 0.4140 | val 0.3143 | 88s
    epoch 08 | train 0.1891 | val 0.2206 | 88s      # lowest validation loss: this model is kept
    epoch 13 | train 0.1449 | val 0.2491 | 89s      # 5 epochs without improvement: training stops
```

| Model | MCC | Attacks found | Alerts correct |
|---|---|---|---|
| GCN | 0.777 | 90.6% | 87.4% |
| GraphSAGE | 0.676 | 74.8% | 89.8% |
| GAT | 0.566 | 64.6% | 86.4% |
| Random Forest | 0.773 | 79.3% | 95.9% |
| Logistic regression | 0.685 | 81.0% | 86.3% |
| Linear SVM | 0.664 | 77.8% | 86.6% |
| MLP | 0.656 | 71.5% | 90.3% |

### Step 5 - Edge deployment ([`5_edge_deployment/`](5_edge_deployment/))

```bash
python 5_edge_deployment/compress_models.py --test-start 0.6 --unseen-only --tag zd60
TEST_START=0.6 UNSEEN_ONLY=1 TAG=zd60 python 5_edge_deployment/convert_to_tflite.py    # TensorFlow environment
python 5_edge_deployment/gateway_simulation.py --test-start 0.6 --unseen-only --tag zd60
```
- **Pruning** removes the 70% smallest weights; **quantization** stores each weight in 8 bits instead of 32.
- GraphSAGE goes from 173 KB to **40 KB** with no loss in MCC. A Random Forest needs 85.2 MB.
- GCN and GAT also run as TensorFlow Lite models (9.7 KB and 18.8 KB).
- On a simulated gateway with one CPU core, a window of 50,000 flows takes 84 ms. Even in the busiest window it is **39.6 times faster** than the traffic arrives.

<p align="center">
<img src="figures/edge_tradeoff.png" width="420">&nbsp;&nbsp;<img src="figures/gateway_speed.png" width="420">
</p>

### Step 6 - Results and figures ([`6_results/`](6_results/))

```bash
python 6_results/collect_results.py
python 6_results/confidence.py
python 6_results/paper_figures.py
python 6_results/extra_figures.py
```
These only read `results/`, so they run in seconds.

### Step 7 - Neo4j ([`7_neo4j/`](7_neo4j/))

```bash
python 7_neo4j/export_to_neo4j.py
```
Import [`7_neo4j/import.cypher`](7_neo4j/import.cypher) into Neo4j, then show every attacker and the devices it talked to:
```cypher
MATCH (a:Attacker)-[r:TALKS_TO]-(v:Device) RETURN a, r, v
```

---

## Limitations

All real results come from one testbed. The connection-level GCN and GAT use two seeds instead of four. Speed was measured on a laptop CPU, not on real IoT hardware.

## Authors

Jana Wasfi and Elaf Qattan, supervised by Dr. Wael G. Alheadary. College of Computer Science and Engineering, Taibah University, Madinah, Saudi Arabia.

## License

Code: MIT ([`LICENSE`](LICENSE)). The NF-ToN-IoT-v3 dataset belongs to its authors; please cite it if you use it.
