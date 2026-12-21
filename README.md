# GNN for Zero-Day Attack Detection in IoT Networks

> Real IoT traffic (NF-ToN-IoT-v3, 27.5 M flows) → one device graph per 50,000-flow window → graph neural networks against tree and neural baselines on **attacks never seen in training** and on **a network never seen** → the chosen model compressed to 12 KB and run on an **ARM Cortex-M4F microcontroller**, with the same decisions as PyTorch.

![Python](https://img.shields.io/badge/Python-3.10-3776AB)
![PyTorch Geometric](https://img.shields.io/badge/PyTorch%20Geometric-2.8-EE4C2C)
![XGBoost](https://img.shields.io/badge/XGBoost-3.2-189FDD)
![C99](https://img.shields.io/badge/firmware-C99%2C%20bare%20metal-555555)
![MCU](https://img.shields.io/badge/MCU-TM4C123G%20Cortex--M4F-0091BD)
![On board](https://img.shields.io/badge/on%20board-82%2F82%20%3D%20PyTorch-2EA44F)
![License](https://img.shields.io/badge/license-MIT-lightgrey)

<p align="center"><img src="figures/zd_summary.png" width="680"></p>

**Technical report:** [`report/GNN_for_IoT_Networks_report.pdf`](report/GNN_for_IoT_Networks_report.pdf) (Word and LaTeX source in [`report/`](report/)).

## Contents

- [Overview](#overview)
- [Key results](#key-results)
- [Main findings](#main-findings)
- [Pipeline](#pipeline)
- [Edge deployment on ARM Cortex-M4F](#edge-deployment-on-arm-cortex-m4f)
- [Quick start](#quick-start)
- [Reproducing the experiments](#reproducing-the-experiments)
- [Repository structure](#repository-structure)
- [Code map](#code-map)
- [Verification and reproducibility](#verification-and-reproducibility)
- [Limitations](#limitations)
- [Technical report](report/)

## Overview

**Goal:** find hacked IoT devices in network traffic, including attack types that never appear in training (zero-day).

**Graph:** each window of 50,000 flows (about 16 minutes) becomes one graph. Devices are nodes with 92 traffic features (+12 entropy features), and two devices that talked are linked. The task is node classification: is this device sending attacks in this window?

**Models compared:** GCN, GAT, GraphSAGE and SepGNN, against MLP, Logistic Regression, SVM, Decision Tree, Random Forest, XGBoost and hybrids of them. Every model is scored with **MCC**, because attackers are only 2.9% of devices and accuracy hides missed attacks.

**Two hard tests:**
1. **Zero-day:** train on the first 60% of NF-ToN-IoT-v3 in time, test on attack types that appear only later.
2. **New network:** train on NF-ToN-IoT-v3, test on NF-BoT-IoT-v3, which has other devices and other attackers.

## Key results

MCC, mean of 4 seeds unless stated. Full tables are in each step's README and in [`results/`](results/).

| Test | Best model | MCC | Notes |
|---|---|---|---|
| Synthetic network (course task) | GAT | 0.812 | the same GAT without the links: 0.207 |
| Known attacks, real traffic | XGBoost + neighbour mean | 0.927 | the real links help every GNN (+0.04 to +0.12 vs a rewired graph) |
| **Zero-day**, real traffic | **XGBoost + 12 entropy features** | **0.848** | 78% of attackers found, 0.1% false alarms; GraphSAGE 0.458 |
| **New network** (ToN-IoT → BoT-IoT) | **XGBoost + MLP, stacked** | **0.828** | GraphSAGE 0.659, MLP 0.630; XGBoost alone 0.461, Random Forest 0.152 |
| **Zero-day**, best GNN | Edge-aware GNN, log-compressed features, unweighted loss | 0.691 | 66.0% of attackers found, 0.35% false alarms; was 0.520 ([details](03_find_hacked_devices/README.md#edge-aware-gnn-and-threshold-selection-train_edge_aware_gnnpy-4-seeds-zero-day-mcc)) |
| **Zero-day**, heterophily fixed | XGBoost + two-hop graph features | 0.791 | devices that share a victim are linked: 95.4% of attackers get an attacker neighbour; GNN + two-hop 0.713 |
| Zero-day attack *connections* (edge level) | GCN | 0.777 | 90.6% of attack connections found |
| Compression | GraphSAGE, 8-bit | – | 47 KB → **12 KB**; connection model 173 KB → 40 KB; Random Forest 85.2 MB |
| **ARM Cortex-M4F board** (80 MHz) | GraphSAGE, 8-bit | – | **40–54 ms per window**, **82 of 82** device decisions equal to PyTorch |

## Main findings

1. **Zero-day on the same network:** XGBoost with entropy features is best. The graph does not help here: a rewired or random graph does as well as the real one (GraphSAGE 0.441 real, 0.445 rewired, 0.512 random).
2. **Why the graph does not help:** 98% of a zero-day attacker's neighbours are normal devices (heterophily), so averaging over neighbours hides it.
3. **Entropy features** describe how a device spreads its traffic over destinations, ports and protocols. They raise every model on zero-day, for example XGBoost 0.733 → 0.848 and Random Forest 0.372 → 0.654.
4. **New network:** the trees collapse (XGBoost 0.461, Random Forest 0.152), while GraphSAGE (0.659) and MLP (0.630) transfer. Stacking XGBoost with the MLP gives the best result, 0.828.
5. **No single model wins both tests.** Combining models helps on a new network but hurts on zero-day. The rule chosen in advance (the average) did not win either test.
6. **The GNN fits on a microcontroller:** GraphSAGE with 8-bit weights runs on a 32 KB-RAM Cortex-M4F at about 2.3 ms per device, far faster than the 16 minutes a window covers.

## Pipeline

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
    G --> I["C99 on ARM Cortex-M4F<br/>Tiva C LaunchPad"]
    I --> J["Results on the<br/>EduBase-V2 LCD"]
```

## Edge deployment on ARM Cortex-M4F

The 8-bit GraphSAGE runs in plain C on a Tiva C LaunchPad. Real zero-day test windows are stored in flash; the board builds each window's neighbour lists, runs both GraphSAGE layers, times them with the DWT cycle counter and checks every decision against PyTorch. Details: [`10_arm_cortex/`](10_arm_cortex/).

| | |
|---|---|
| Microcontroller | TM4C123GH6PMI (EK-TM4C123GXL), ARM Cortex-M4F with FPU, 80 MHz, 256 KB flash, 32 KB RAM |
| Model | GraphSAGE 92 → 64 → 2, mean aggregation, 12,098 parameters, int8 weights with one scale per matrix |
| Firmware | C99, bare-metal registers (no TivaWare, no malloc), Keil MDK 5.43, Arm Compiler 6.24, `-Os` |
| Program size | 26.9 KB flash, 19.9 KB RAM (fits the 32 KB limit of the free MDK-Lite edition) |
| Time per window | 40.0 / 53.8 / 49.3 / 49.0 ms for 17 / 23 / 21 / 21 devices (about 2.3 ms per device) |
| Agreement with PyTorch | 82 of 82 decisions, largest probability difference 6e-8 |
| Detection on these windows | 9 of 10 attackers found, 0 false alarms (the one miss is also missed by PyTorch) |

**Verification chain**, each link checked by a script:

```
PyTorch model ──► 8-bit C headers ──► C on a PC ──────────► C on the board ──────────► LCD
                  export_model_c.py   host_test.c            check_board_output.py      edubase_lcd.c
                  arm_reference.csv   PASS, max diff 6e-8    PASS, 82/82, 40–54 ms      model re-run live
```

On an EduBase-V2 trainer board the results also cycle on the 16x2 LCD. Each window screen runs the model again on the chip, so the time shown is measured live:

```
GNN IDS on ARM  →  W351 17dev 40ms  →  ... 4 windows ...  →  RESULT: PASS
GraphSAGE 12 KB    Found 3/3 FA 0                            82/82 =PyTorch
```

## Quick start

No dataset needed: the demo uses one real test window stored in [`examples/`](examples/).

```bash
pip install -r requirements.txt
python 05_model_optimization/demo.py
```
```
Window 502: 724 devices, 5 sending zero-day attacks
  zero-day attackers found : 5 of 5
  false alarms             : 2 of 719 normal devices
```

ARM check on a PC, no board needed:

```bash
cd 10_arm_cortex/firmware
gcc -O2 -o host_test host_test.c gnn_infer.c -lm && ./host_test      # prints PASS
```

---

## Reproducing the experiments

**Setup:** Python 3.10, CPU only, run every command from the repository root. Exact package versions are pinned in [`requirements.txt`](requirements.txt).

```bash
pip install -r requirements.txt           # PyTorch, PyTorch Geometric, scikit-learn, XGBoost, ...
pip install -r requirements-tflite.txt    # only for TensorFlow Lite, in a separate environment
```

All our results are already in [`results/`](results/) (index: [`results/README.md`](results/README.md)), so any step can be checked without running it. [`scripts/run_all.ps1`](scripts/run_all.ps1) (Windows) and [`scripts/run_all.sh`](scripts/run_all.sh) run every step in order with the settings we used. Steps 2, 4 and 5 take hours on a laptop CPU. The dataset is not in the repository: see [`data/README.md`](data/README.md).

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

The first version trained a fixed 150 epochs and overfitted (GAT training loss 0.098 vs validation loss 0.339). Every GNN now uses **early stopping** on devices held out from the training fold. At the kept epoch the two losses are close: GAT 0.111 vs 0.182.

### Step 2 - The real data ([`02_real_data/`](02_real_data/))

```bash
python 02_real_data/prepare_dataset.py path/to/NF-ToN-IoT-v3.zip
python 02_real_data/check_data.py path/to/NF-ToN-IoT-v3.zip
python 02_real_data/check_ttl.py
python 02_real_data/build_device_graphs.py
python 02_real_data/check_leakage.py
python 02_real_data/check_heterophily.py
python 02_real_data/prepare_dataset.py path/to/NF-ToN-IoT-v3.zip --ports-only   # ports, for the entropy features
python 02_real_data/add_entropy_features.py
```
```
Saved 27,520,260 flows x 46 features
unique feature vectors: 4,046,898 of 27,520,260 (85.3% of rows are repeats of an earlier row)
random    TTL-only depth-3 tree: MCC = 0.674
node_graphs.npz: 59,951 devices in 551 windows, 92 features, 2.94% attack-sending, 74,999 links
```
- 85% of the flows are repeats, so a random split makes results look too good. We therefore test on later traffic.
- The TTL field alone gives MCC 0.674 because it recognises the attackers' computers, so we removed it.
- **Leakage audit:**
  - The zero-day split is clean: the test traffic comes entirely after the training traffic, no link crosses windows, and no test attacker is a copy of a training device.
  - But 96% of the test attackers are machines that also attacked in training, so step 8 tests on a different network.

<p align="center"><img src="figures/fig_graph.png" width="420"></p>

### Step 3 - Finding the hacked devices ([`03_find_hacked_devices/`](03_find_hacked_devices/))

```bash
python 03_find_hacked_devices/train_device_models.py --protocols random --tag known
python 03_find_hacked_devices/train_device_models.py --protocols temporal --test-start 0.6 --unseen-only --tag zd60
python 03_find_hacked_devices/training_curves.py
python 03_find_hacked_devices/graph_ablation.py --tag zd60 --protocols random temporal --test-start 0.6 --unseen-only
python 03_find_hacked_devices/hybrid_model.py
```
**Zero-day test:** train on the first 60% of the traffic, test on the last 40%, scoring only attack types never seen in training.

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

Random Forest has the highest accuracy but finds only 17% of the hacked devices: it calls almost everything normal. This is why models are compared by **MCC**. (GraphSAGE 0.441 is the mean of 4 seeds: 0.434, 0.496, 0.462, 0.374.)

**Does the graph help, and how does XGBoost do?** (`graph_ablation.py`, 4 seeds, MCC)

| Model | Known attacks | Zero-day |
|---|---|---|
| XGBoost + neighbour mean | **0.927** | **0.764** |
| XGBoost | 0.916 | 0.733 |
| GraphSAGE: real / rewired / random graph | 0.809 / 0.766 / 0.733 | 0.441 / 0.445 / 0.512 |
| MLP (no graph) | 0.801 | 0.478 |

For known attacks the real links help every GNN; for zero-day attacks they do not, and XGBoost is clearly better. The full table (GCN, GAT, Decision Tree, Logistic Regression) is in [`03_find_hacked_devices/README.md`](03_find_hacked_devices/README.md).

<p align="center"><img src="figures/zd_graph_ablation.png" width="680"></p>

**Why the graph does not help on zero-day** (`check_heterophily.py`): almost every neighbour of a zero-day attacker is a normal victim, so a GNN that averages over neighbours dilutes the attacker's own signal.

<p align="center"><img src="figures/zd_heterophily.png" width="620"></p>

**The fix: entropy features** (`add_entropy_features.py`, then `graph_ablation.py --graphs .../node_graphs_entropy.npz`). They raise every model on zero-day; XGBoost reaches **0.848**.

<p align="center"><img src="figures/zd_entropy.png" width="600"></p>

**Hybrid** (`hybrid_model.py`): XGBoost combined with GraphSAGE or the MLP, with the combination rules fixed before testing. On zero-day every combination is worse than XGBoost alone; on the new network XGBoost + MLP stacked is best (0.828).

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
python 05_model_optimization/cost_scenario.py      # cloud vs edge cost for 100 gateways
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

### Step 8 - A network the model has never seen ([`08_cross_dataset/`](08_cross_dataset/))

```bash
python 08_cross_dataset/cross_dataset_devices.py
```
Train on NF-ToN-IoT-v3, test on NF-BoT-IoT-v3: the same 92 features, but a different testbed, devices and attackers.

| Model | MCC on the new network | Inside BoT-IoT only |
|---|---|---|
| MLP | **0.605** | 0.995 |
| GraphSAGE | **0.549** | 0.985 |
| XGBoost | 0.394 | 0.993 |
| GCN | 0.271 | 0.805 |
| Random Forest | 0.150 | 0.993 |

Inside one network almost every model looks perfect; on a new network the trees collapse, and MLP and GraphSAGE transfer best. With the entropy features (`--tag _entropy`) GraphSAGE rises to 0.659 and GCN from 0.271 to 0.529. Stacking XGBoost with the MLP (step 3, hybrid) reaches **0.828**.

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
python 10_arm_cortex/export_model_c.py                        # 8-bit weights + 4 real zero-day windows -> C headers
# build and flash 10_arm_cortex/keil/gnn_tm4c.uvprojx in Keil µVision (F7, F8), then press RESET
python 10_arm_cortex/check_board_output.py --port COM7        # reads the board report, compares with PyTorch
```
```
window 351: 17 devices, 20 links | 3196749 cycles = 39.959 ms | found 3 of 3 attackers, 0 false alarms | same as PyTorch: 17/17
window 366: 23 devices, 23 links | 4302837 cycles = 53.785 ms | found 3 of 3 attackers, 0 false alarms | same as PyTorch: 23/23
window 373: 21 devices, 24 links | 3945033 cycles = 49.313 ms | found 3 of 3 attackers, 0 false alarms | same as PyTorch: 21/21
window 527: 21 devices, 19 links | 3917803 cycles = 48.973 ms | found 0 of 1 attackers, 0 false alarms | same as PyTorch: 21/21
RESULT: PASS (same decisions as PyTorch)
```
Keil setup, the Stellaris ICDI driver, the EduBase-V2 LCD and troubleshooting are in [`10_arm_cortex/README.md`](10_arm_cortex/README.md).

---

## Research workflow at a glance

Follow the experiments in this scientific order. Each stage links to its own README, where the purpose, relevant scripts, commands, figures, and reported results are documented.

| Stage | Research question | Start here |
|---|---|---|
| 1. Synthetic network | Do graph links help on a controlled example? | [01_synthetic_network](01_synthetic_network/README.md) |
| 2. Real-data preparation | How are raw flows cleaned, audited, and converted into device graphs? | [02_real_data](02_real_data/README.md) |
| 3. Compromised-device detection | Which models detect devices involved in unseen attacks? | [03_find_hacked_devices](03_find_hacked_devices/README.md) |
| 4. Connection classification | Can individual network connections be classified as malicious? | [04_classify_connections](04_classify_connections/README.md) |
| 5. Cross-network generalization | Does a model transfer to a different dataset and network? | [08_cross_dataset](08_cross_dataset/README.md) |
| 6. Model optimization | Can the selected models be compressed for edge use? | [05_model_optimization](05_model_optimization/README.md) |
| 7. Embedded deployment | Does inference work on the ARM Cortex-M4F board? | [10_arm_cortex](10_arm_cortex/README.md) |
| 8. Monitoring | Can recorded traffic be replayed and observed through a dashboard? | [09_live_monitoring](09_live_monitoring/README.md) |
| 9. Graph exploration | How can a sample device network be explored in Neo4j? | [07_neo4j](07_neo4j/README.md) |
| 10. Consolidated evaluation | Where are the result tables, confidence intervals, and figure-generation scripts? | [06_results](06_results/README.md) |

**Important:** the existing numbered directory names are retained so current scripts, commands, and relative paths continue to work. The table above is the recommended research reading order; it does not rename folders or change executable code.

## Repository structure

The project is organized by research workflow. Keep source code in each numbered stage, shared reusable code in `src/gnn_iot/`, tests in `tests/`, and final paper-ready outputs in the root `results/` and `figures/` folders.

```text
GNN-for-IoT-Network-Anomaly-Detection/
├── README.md                 # Project overview, headline results, setup and navigation
├── requirements.txt          # Main Python environment
├── requirements-tflite.txt   # Optional TensorFlow Lite environment
├── pyproject.toml            # Python package configuration
├── LICENSE
├── .github/workflows/        # Continuous integration checks
│
├── 01_synthetic_network/     # Small synthetic graph experiment
├── 02_real_data/             # Real dataset preparation and graph building
├── 03_find_hacked_devices/   # Device-level detection and zero-day experiments
├── 04_classify_connections/  # Connection-level detection
├── 05_model_optimization/    # Compression, edge demo and gateway simulation
├── 06_results/               # Aggregate results and generate final figures
├── 07_neo4j/                 # Optional graph exploration/export
├── 08_cross_dataset/         # Evaluation on a second network/dataset
├── 09_live_monitoring/       # Optional monitoring demo (Prometheus/Grafana)
├── 10_arm_cortex/            # C inference and Tiva C firmware
│
├── src/gnn_iot/              # Shared reusable Python utilities
├── tests/                    # Lightweight automated tests
├── scripts/                  # End-to-end experiment runners (Windows/Linux)
├── data/                     # Small synthetic data and dataset instructions
├── examples/                 # Small demo input window
├── models/                   # Shared/canonical exported model files
├── results/                  # Canonical experiment results, CSVs and logs
└── figures/                  # Canonical figures referenced by the root README
```

### Where to look first

- **To understand the method:** read this README, then stages 02 → 03 → 04.
- **To run a small demo without downloading the full dataset:** run `python 05_model_optimization/demo.py`.
- **To reproduce experiments:** follow the stage README files and use `scripts/run_all.ps1` or `scripts/run_all.sh`.
- **To inspect final evidence:** start with `results/README.md` and `figures/README.md`.
- **To check edge deployment:** read `10_arm_cortex/README.md`.

### File organization rules

1. The numbered folders are the experimental workflow; keep their scripts and relative paths unchanged unless all callers are updated together.
2. Root `results/`, `figures/`, and `models/` are the shared/canonical locations used by current scripts and the main README.
3. Stage-local `results/` and `figures/` are convenience copies for reading a particular experiment. Do not treat these copies as the authoritative output when rerunning a script.
4. Keep the dataset itself out of Git when it is large or covered by dataset distribution terms; document how to obtain it in `data/README.md`.
5. Do not move or delete existing results, model weights, firmware files, or experiment scripts as part of a documentation-only cleanup.

Shared source utilities are in `src/gnn_iot/`; tests are in `tests/`. The numbered folders remain the research pipeline and preserve their existing command-line interfaces. `pyproject.toml` defines the Python package, and `.github/workflows/ci.yml` checks Python syntax and shared utilities on pushes and pull requests.

## Code map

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
| Cost of cloud vs edge detection | `05_model_optimization/cost_scenario.py` | `main` (steps 1 to 6) |
| Confidence intervals | `06_results/confidence.py` | the whole file |
| Neo4j | `07_neo4j/export_to_neo4j.py`, `07_neo4j/import.cypher` | |
| Cross-dataset test | `08_cross_dataset/cross_dataset_devices.py` | `run_models` |
| Prometheus metrics | `09_live_monitoring/live_detector.py` | the `Gauge` / `Counter` definitions |
| Model export to C headers | `10_arm_cortex/export_model_c.py` | the whole file |
| GraphSAGE in C (neighbour lists, 2 layers, softmax) | `10_arm_cortex/firmware/gnn_infer.c` | `build_neighbours`, `gnn_forward` |
| Board program (clock, UART, cycle counter, LEDs) | `10_arm_cortex/firmware/main_tm4c.c` | `main` |
| LCD demo (model re-run live) | `10_arm_cortex/firmware/main_tm4c.c`, `edubase_lcd.c` | `lcd_demo` |

## Verification and reproducibility

- **Saved results reproduce:** the leakage audit, the entropy graph ablation and the hybrid were re-run from scratch and match the saved files (leakage audit byte-identical; graph ablation 40/40 rows and hybrid 96/96 rows with ΔMCC = 0). Record: [`results/reproduction_check.txt`](results/reproduction_check.txt).
- **One split for every script:** the zero-day split is defined once (`window_parts`) and asserts that the test period starts at 60% or later, so test traffic can never overlap training traffic.
- **Leakage audit:** no link crosses windows, test traffic is entirely later in time, no test attacker is a copy of a training device ([`results/leakage_audit.txt`](results/leakage_audit.txt)).
- **Seeds:** the real-traffic models are trained with 4 seeds (exceptions under Limitations); the tables report the mean, and [`results/mcc_ci.csv`](results/mcc_ci.csv) gives confidence intervals.
- **C against PyTorch:** `host_test.c` (on a PC) and `check_board_output.py` (on the board) compare every device's probability and decision with the PyTorch reference in [`results/arm_reference.csv`](results/arm_reference.csv).

## Limitations

- Inside NF-ToN-IoT-v3 most zero-day attackers are machines seen in training; step 8 tests a second network, but both are lab testbeds.
- The cross-dataset test covers devices, not single connections.
- The connection-level GCN and GAT use two seeds instead of four.
- Live monitoring replays recorded traffic; it is not a capture from a live network.
- Gateway speed was measured on a laptop CPU.
- The microcontroller runs 4 stored test windows (at most 64 devices and 512 links per window, limited by 32 KB RAM). Building graphs from live traffic is not done on the microcontroller.

## Authors

Jana Wasfi and Elaf Qattan. College of Computer Science and Engineering, Taibah University, Madinah, Saudi Arabia.

## License

Code: MIT ([`LICENSE`](LICENSE)). The NF-ToN-IoT-v3 and NF-BoT-IoT-v3 datasets belong to their authors; please cite them if you use them.
