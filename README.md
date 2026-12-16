# GNN for Zero-Day Attack Detection in IoT Networks

**The goal:** find hacked IoT devices in real network traffic, including attacks **never seen in training** (zero-day).

**The approach:**
- Each 50,000-flow window of traffic becomes a graph: devices are nodes, and two devices that talked are linked.
- Graph neural networks (GCN, GAT, GraphSAGE) are compared honestly with MLP, Random Forest and XGBoost.
- The comparison is made on two hard tests:
  1. **Zero-day:** train on the first 60% of NF-ToN-IoT-v3, test on attack types that appear only later.
  2. **New network:** train on NF-ToN-IoT-v3, test on NF-BoT-IoT-v3 (other devices, other attackers).

<p align="center"><img src="figures/zd_summary.png" width="680"></p>

## Main findings

1. **Zero-day on the same network:** XGBoost with 12 entropy features is best (MCC **0.848**, 78% of attackers found, 0.1% false alarms). The graph does not help here.
2. **Why the graph does not help:** 98% of a zero-day attacker's neighbours are normal devices, so averaging over neighbours hides it. A rewired or random graph does as well as the real one.
3. **Entropy features** describe how a device spreads its traffic over destinations, ports and protocols. They raise every model on zero-day (XGBoost 0.733 → 0.848).
4. **New network:**
   - The trees collapse (XGBoost 0.461, Random Forest 0.15).
   - GraphSAGE (0.659) and MLP (0.630) hold up.
   - Stacking XGBoost with the MLP gives the best result: **0.828**.
5. **No single model wins both tests.**
   - Combining models helps on a new network but hurts on zero-day.
   - The combination rule chosen in advance (the average) did not win either test.

## The flow

```mermaid
flowchart LR
    A["Raw NetFlow v3<br/>27.5 M flows"] --> B["Device graphs<br/>50,000-flow windows<br/>92 features"]
    B --> C["+ 12 entropy<br/>features"]
    B --> L["Leakage audit<br/>heterophily check"]
    C --> D["Zero-day test<br/>(later attack types)"]
    C --> E["New-network test<br/>(NF-BoT-IoT-v3)"]
    D --> F["Models: GNNs, MLP,<br/>trees, XGBoost, hybrid"]
    E --> F
    F --> G["Compressed GraphSAGE<br/>8-bit, 12 KB"]
    G --> H["Live Grafana<br/>dashboard"]
    G --> I["C code for<br/>ARM Cortex-M4F"]
```

## Results in short

| Question | Answer (MCC unless stated) |
|---|---|
| Synthetic network: does the GNN use the links? | Yes. GAT 0.812, the same GAT without links 0.207, Random Forest 0.030 |
| Real traffic, zero-day attacks: hacked devices found | GraphSAGE finds 70% (MCC 0.441), Random Forest 17% (0.372) |
| Real traffic, zero-day: best model overall | **XGBoost** (0.733; 0.764 with the neighbours' mean features) |
| Do the real links help the GNN? | For known attacks yes (+0.04 to +0.12 vs a rewired graph); for zero-day attacks no |
| A different network (train ToN-IoT, test BoT-IoT) | **MLP 0.605, GraphSAGE 0.549**; XGBoost falls to 0.394, Random Forest to 0.150 |
| With entropy features (how each device's traffic is spread) | Zero-day: **XGBoost 0.848** (was 0.733). New network: **GraphSAGE 0.659** (was 0.549), MLP 0.630 |
| Hybrid (combining models) | Zero-day: no combination beats XGBoost alone (0.848). New network: **XGBoost + MLP stacked 0.828**, XGBoost + GraphSAGE stacked 0.776 |
| Real traffic: attack connections found (zero-day) | GCN 90.6%, Random Forest 79.3% |
| Model size after compression | Connection model 173 KB → 40 KB, device model 47 KB → 12 KB; Random Forest 85.2 MB |
| ARM Cortex-M4F (Tiva C LaunchPad, 80 MHz) | 25.7 KB flash; **40–54 ms per window on the board**, same decisions as PyTorch on all 82 test devices |

## Try it (no dataset needed)

```bash
pip install -r requirements.txt
python 05_model_optimization/demo.py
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
01_synthetic_network/     Step 1  the course task: a 100-device network we built ourselves
02_real_data/             Step 2  the real dataset: checks, leakage audit, device graphs, entropy features
03_find_hacked_devices/   Step 3  finding hacked devices: GNNs vs trees, graph ablation, hybrid (main zero-day work)
04_classify_connections/  Step 4  GNNs that classify every connection (edge classification)
05_model_optimization/    Step 5  pruning, 8-bit, TensorFlow Lite, gateway simulation, demo
06_results/               Step 6  collects the results and draws the figures
07_neo4j/                 Step 7  one real window as a Neo4j graph
08_cross_dataset/         Step 8  train on NF-ToN-IoT-v3, test on NF-BoT-IoT-v3 (a network never seen)
09_live_monitoring/       Step 9  live replay: detector -> Prometheus -> Grafana dashboard
10_arm_cortex/            Step 10 GraphSAGE in C for the Tiva C LaunchPad (ARM Cortex-M4F)

results/    every result file (and training logs in results/logs/)
figures/    every figure
models/     the trained small models
examples/   one real test window for the demo
data/       how to get the dataset (data/synthetic/ holds the synthetic network)
scripts/    run_all.ps1 / run_all.sh: all steps in order
tools/      Prometheus, Grafana, Zig (C compiler): downloaded locally, not in Git
```

Shared reusable utilities live under `src/gnn_iot/`; lightweight unit tests live under
`tests/`. The numbered folders remain the paper-style experimental pipeline and keep their
existing scripts and command-line interfaces. `pyproject.toml` defines the Python package,
and `.github/workflows/ci.yml` validates syntax and shared utilities on every push and pull request.

**The flow:**
- Raw flows (step 2) → device graphs per 50,000-flow window (step 2).
- The graphs feed four parts:
  - finding hacked devices, with an ablation of the graph (step 3);
  - classifying connections (step 4);
  - testing on a second network (step 8);
  - compressing the model (step 5).
- The compressed model then runs live with Grafana (step 9) and in C on an ARM board (step 10).

## Where to find each idea in the code

| Idea | File | Where |
|---|---|---|
| Building the synthetic network | `01_synthetic_network/build_network.py` | the whole file |
| GCN and GAT (synthetic) | `01_synthetic_network/models.py` | `class GCN`, `class GAT` |
| Cross-validation | `01_synthetic_network/train_and_compare.py` | `RepeatedStratifiedKFold` |
| Early stopping on the synthetic network | `01_synthetic_network/models.py` | `train_gnn_early_stop` |
| Leakage audit | `02_real_data/check_leakage.py` | the whole file |
| Heterophily (who the attackers' neighbours are) | `02_real_data/check_heterophily.py` | the whole file |
| Entropy features | `02_real_data/add_entropy_features.py` | `entropy_by`, `hist_entropy` |
| Building a graph from real traffic | `02_real_data/build_device_graphs.py` | the loop over windows in `main` |
| Removing the TTL shortcut | `02_real_data/check_ttl.py` | the whole file |
| GCN, GAT, GraphSAGE (message passing) | `03_find_hacked_devices/train_device_models.py` | `class GNN` |
| Zero-day split (train on the past, test on the future) | `03_find_hacked_devices/train_device_models.py` | `window_parts` |
| Class weights (attacks are rare) | `03_find_hacked_devices/train_device_models.py` | `train_gnn` |
| **Overfitting:** L2 weight decay, dropout, early stopping | `03_find_hacked_devices/train_device_models.py` | `train_gnn` and `GNN.forward` (comments mark each one) |
| Training curves (epochs) | `03_find_hacked_devices/training_curves.py` | the whole file |
| MCC and false alarms | `03_find_hacked_devices/train_device_models.py` | `metrics` |
| SepGNN (own features and neighbours kept apart) | `03_find_hacked_devices/train_device_models.py` | `GNN`, the `"sep"` branch |
| Hybrid: mean / max / stacking | `03_find_hacked_devices/hybrid_model.py` | `combine` |
| XGBoost and the rewired / random graphs | `03_find_hacked_devices/graph_ablation.py` | `xgb_fit`, `rewire_degree_preserving`, `random_same_count` |
| Connection model (E-GraphSAGE) | `04_classify_connections/train_connection_models.py` | `class EdgeGNN`, `train_neural` |
| Pruning | `05_model_optimization/compress_models.py` | `prune_model` |
| 8-bit quantization | `05_model_optimization/compression.py` | `quantize_int8` |
| TensorFlow Lite | `05_model_optimization/convert_to_tflite.py` | the whole file |
| Gateway simulation | `05_model_optimization/gateway_simulation.py` | the loop over test windows |
| Confidence intervals | `06_results/confidence.py` | the whole file |
| Neo4j | `07_neo4j/export_to_neo4j.py`, `07_neo4j/import.cypher` | |
| Cross-dataset test | `08_cross_dataset/cross_dataset_devices.py` | `run_models` |
| Prometheus metrics | `09_live_monitoring/live_detector.py` | the `Gauge` / `Counter` definitions |
| GraphSAGE in C | `10_arm_cortex/firmware/gnn_infer.c` | `gnn_forward` |
| Board program (clock, UART, cycle counter) | `10_arm_cortex/firmware/main_tm4c.c` | `main` |

---

## Running the project step by step

**Setup:** Python 3.10, CPU only. Run every command from the repository root.
```bash
pip install -r requirements.txt           # PyTorch, PyTorch Geometric, scikit-learn, ...
pip install -r requirements-tflite.txt    # only for TensorFlow Lite, in a separate environment
```
All our results are already in [`results/`](results/), so you can check any step without running it. [`scripts/run_all.ps1`](scripts/run_all.ps1) (Windows) and [`scripts/run_all.sh`](scripts/run_all.sh) run everything in order.

### Step 1 - The synthetic network ([`01_synthetic_network/`](01_synthetic_network/))

```bash
python 01_synthetic_network/build_network.py
python 01_synthetic_network/train_and_compare.py
python 01_synthetic_network/synthetic_figures.py
```
100 devices, 200 links, 15 hacked devices that are linked more to each other. Their own features look almost normal, so the clue is in the links.

<p align="center"><img src="figures/synthetic_network.png" width="420"></p>

| Model | MCC | Accuracy |
|---|---|---|
| GAT | 0.812 | 94.0% |
| GCN | 0.769 | 93.4% |
| Random Forest | 0.030 | 83.0% |
| SVM | 0.162 | 71.8% |
| GAT without the links | 0.207 | 65.2% |

The GNNs pass the 90% accuracy target. Without the links GAT falls to MCC 0.207, so the links are what helps.

<p align="center"><img src="figures/synthetic_curves.png" width="700"></p>

The first version trained a fixed 150 epochs and overfitted (GAT training loss 0.098 vs validation loss 0.339). Now every GNN uses **early stopping** on devices held out from the training fold. At the kept epoch the two losses are close: GAT 0.111 vs 0.182.

### Step 2 - The real data ([`02_real_data/`](02_real_data/))

```bash
python 02_real_data/prepare_dataset.py path/to/NF-ToN-IoT-v3.zip
python 02_real_data/check_data.py path/to/NF-ToN-IoT-v3.zip
python 02_real_data/check_ttl.py
python 02_real_data/build_device_graphs.py
python 02_real_data/check_leakage.py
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
- **Leakage audit:**
  - The zero-day split is clean: the test traffic comes entirely after the training traffic in time, no link crosses windows, and no test attacker is a copy of a training device.
  - But 96% of the test attackers are machines that also attacked in training, so step 8 tests on a different network.

<p align="center"><img src="figures/fig_graph.png" width="420"></p>

### Step 3 - Finding the hacked devices ([`03_find_hacked_devices/`](03_find_hacked_devices/))

```bash
python 03_find_hacked_devices/train_device_models.py --protocols random --tag known
python 03_find_hacked_devices/train_device_models.py --protocols temporal --test-start 0.6 --unseen-only --tag zd60
python 03_find_hacked_devices/training_curves.py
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

Random Forest has the highest accuracy but finds only 17% of the hacked devices: it calls almost everything normal. This is why we compare models by **MCC**, which is high only when a model finds the attackers *and* raises few false alarms. (The GraphSAGE value 0.441 is the mean of 4 seeds: 0.434, 0.496, 0.462, 0.374.)

**Does the graph help, and how does XGBoost do?** (`graph_ablation.py`, 4 seeds, MCC)

| Model | Known attacks | Zero-day |
|---|---|---|
| XGBoost + neighbour mean | **0.927** | **0.764** |
| XGBoost | 0.916 | 0.733 |
| GraphSAGE: real / rewired / random graph | 0.809 / 0.766 / 0.733 | 0.441 / 0.445 / 0.512 |
| MLP (no graph) | 0.801 | 0.478 |

- For known attacks the real links help every GNN.
- For zero-day attacks they do not, and XGBoost is clearly better.
- The full table, with GCN, GAT, a Decision Tree and Logistic Regression, is in [`03_find_hacked_devices/README.md`](03_find_hacked_devices/README.md).

<p align="center"><img src="figures/zd_graph_ablation.png" width="680"></p>

**Why the graph does not help on zero-day** (`python 02_real_data/check_heterophily.py`): almost every neighbour of a zero-day attacker is a normal victim, and links involving attackers are rare in the test period. A GNN that averages over neighbours therefore dilutes the attacker's own signal.

<p align="center"><img src="figures/zd_heterophily.png" width="620"></p>

**The fix: entropy features** (`02_real_data/add_entropy_features.py`, then `graph_ablation.py --graphs .../node_graphs_entropy.npz`). They raise every model on zero-day; XGBoost reaches **0.848**.

<p align="center"><img src="figures/zd_entropy.png" width="600"></p>

**Hybrid** (`python 03_find_hacked_devices/hybrid_model.py`): XGBoost combined with GraphSAGE or the MLP, using rules fixed before testing. On zero-day, every combination is worse than XGBoost alone.

<p align="center"><img src="figures/zd_hybrid.png" width="860"></p>

<p align="center"><img src="figures/training_curves.png" width="760"></p>

The dot on each curve is the epoch that early stopping keeps (GraphSAGE: epoch 187). Training and validation loss stay close, so there is no overfitting.

### Step 4 - Classifying connections ([`04_classify_connections/`](04_classify_connections/))

```bash
python 04_classify_connections/train_connection_models.py --protocols temporal --val-mode train_windows \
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

### Step 5 - Model optimization ([`05_model_optimization/`](05_model_optimization/))

```bash
python 05_model_optimization/compress_models.py --test-start 0.6 --unseen-only --tag zd60
TEST_START=0.6 UNSEEN_ONLY=1 TAG=zd60 python 05_model_optimization/convert_to_tflite.py    # TensorFlow environment
python 05_model_optimization/gateway_simulation.py --test-start 0.6 --unseen-only --tag zd60
```
- **Pruning** removes the 70% smallest weights; **quantization** stores each weight in 8 bits instead of 32.
- The connection model (E-GraphSAGE, step 4) goes from 173 KB to **40 KB** (70% pruned + 8-bit) with no loss in MCC. A Random Forest needs 85.2 MB.
- The device model (GraphSAGE) goes from 47 KB to **12 KB** with 8-bit weights. Steps 9 and 10 use it.
- GCN and GAT also run as TensorFlow Lite models (9.7 KB and 18.8 KB).
- On a simulated gateway with one CPU core, a window of 50,000 flows takes 84 ms. Even in the busiest window it is **39.6 times faster** than the traffic arrives.

<p align="center">
<img src="figures/edge_tradeoff.png" width="420">&nbsp;&nbsp;<img src="figures/gateway_speed.png" width="420">
</p>

### Step 6 - Results and figures ([`06_results/`](06_results/))

```bash
python 06_results/collect_results.py
python 06_results/confidence.py
python 06_results/main_figures.py
python 06_results/extra_figures.py
python 06_results/zero_day_figures.py      # figures/zd_*.png
```
These only read `results/`, so they run in seconds.

### Step 7 - Neo4j ([`07_neo4j/`](07_neo4j/))

```bash
python 07_neo4j/export_to_neo4j.py
```
Import [`07_neo4j/import.cypher`](07_neo4j/import.cypher) into Neo4j, then show every attacker and the devices it talked to:
```cypher
MATCH (a:Attacker)-[r:TALKS_TO]-(v:Device) RETURN a, r, v
```

---

### Step 8 - A network the model has never seen ([`08_cross_dataset/`](08_cross_dataset/))

```bash
python 08_cross_dataset/cross_dataset_devices.py
```
- Train on NF-ToN-IoT-v3, test on NF-BoT-IoT-v3: the same 92 features, but a different testbed, devices and attackers.

| Model | MCC on the new network | Inside BoT-IoT only |
|---|---|---|
| MLP | **0.605** | 0.995 |
| GraphSAGE | **0.549** | 0.985 |
| XGBoost | 0.394 | 0.993 |
| GCN | 0.271 | 0.805 |
| Random Forest | 0.150 | 0.993 |

Inside one network almost every model looks perfect. On a new network the trees collapse, and MLP and GraphSAGE transfer best.

With the entropy features (`--tag _entropy`), GraphSAGE rises to 0.659 and GCN from 0.271 to 0.529. Stacking XGBoost with the MLP (step 3, hybrid) reaches **0.828**.

<p align="center"><img src="figures/zd_cross_dataset.png" width="620"></p>
<p align="center"><img src="figures/zd_per_attack.png" width="580"></p>

### Step 9 - Live monitoring with Grafana ([`09_live_monitoring/`](09_live_monitoring/))

```powershell
powershell -ExecutionPolicy Bypass -File 09_live_monitoring/start_monitoring.ps1      # then open http://localhost:3000/d/gnn-ids
```
The 12 KB device GraphSAGE replays the real test windows one by one. Prometheus collects alerts, false alarms, missed attackers and model time, and Grafana shows them live.

<p align="center"><img src="figures/grafana_dashboard.png" width="700"></p>

### Step 10 - ARM Cortex-M4F ([`10_arm_cortex/`](10_arm_cortex/))

```bash
python 10_arm_cortex/export_model_c.py        # weights + 4 real test windows -> C headers
```
- GraphSAGE in plain C for the Tiva C LaunchPad (TM4C123GH6PMI, 80 MHz, 32 KB RAM), built with Keil µVision (ready project in `10_arm_cortex/keil/`).
- **Run on the board:** 4 real zero-day test windows take **40 to 54 ms each**, with the same decision as PyTorch on all 82 devices (green LED). Program size 25.7 KB of flash.
- The steps (Keil, the ICDI driver, reading the result over USB) are in the folder's README.

## Limitations

- Inside NF-ToN-IoT-v3 most zero-day attackers are machines seen in training; step 8 tests a second network, but both are lab testbeds.
- The cross-dataset test covers devices, not single connections.
- The connection-level GCN and GAT use two seeds instead of four.
- Live monitoring replays recorded traffic; it is not a capture from a live network.
- Gateway speed was measured on a laptop CPU. The microcontroller runs 4 stored test windows; it does not build graphs from live traffic.

## Authors

Jana Wasfi and Elaf Qattan. College of Computer Science and Engineering, Taibah University, Madinah, Saudi Arabia.

## License

Code: MIT ([`LICENSE`](LICENSE)). The NF-ToN-IoT-v3 dataset belongs to its authors; please cite it if you use it.
