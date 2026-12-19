# GNN for Zero-Day Attack Detection in IoT Networks

> Real IoT traffic (NF-ToN-IoT-v3, 27.5 M flows) → one device graph per 50,000-flow window → graph neural networks against tree and neural baselines on **attacks never seen in training** and on **a network never seen** → the chosen model compressed to 12 KB and run on an **ARM Cortex-M4F microcontroller**, with the same decisions as PyTorch.

![Python](https://img.shields.io/badge/Python-3.10-3776AB)
![PyTorch Geometric](https://img.shields.io/badge/PyTorch%20Geometric-2.8-EE4C2C)
![XGBoost](https://img.shields.io/badge/XGBoost-3.2-189FDD)
![C99](https://img.shields.io/badge/firmware-C99%2C%20bare%20metal-555555)
![MCU](https://img.shields.io/badge/MCU-TM4C123G%20Cortex--M4F-0091BD)
![On board](https://img.shields.io/badge/on%20board-82%2F82%20%3D%20PyTorch-2EA44F)
![License](https://img.shields.io/badge/license-MIT-lightgrey)

<p align="center"><img src="6_evaluation_optimization/figures/zd_summary.png" width="680"></p>

**Technical report:** [`report/GNN_for_IoT_Networks_report.pdf`](report/GNN_for_IoT_Networks_report.pdf) (Word and LaTeX source in [`report/`](report/)).

## Contents

- [Overview](#overview)
- [Methodology](#methodology)
- [Repository structure](#repository-structure)
- [Key results](#key-results)
- [Main findings](#main-findings)
- [Pipeline](#pipeline)
- [Edge deployment on ARM Cortex-M4F](#edge-deployment-on-arm-cortex-m4f)
- [Quick start](#quick-start)
- [Reproducing the experiments](#reproducing-the-experiments)
- [Code map](#code-map)
- [Verification and reproducibility](#verification-and-reproducibility)
- [Limitations](#limitations)

## Overview

**Goal:** find hacked IoT devices in network traffic, including attack types that never appear in training (zero-day).

**Graph:** each window of 50,000 flows (about 16 minutes) becomes one graph. Devices are nodes with 92 traffic features (+12 entropy features), and two devices that talked are linked. The task is node classification: is this device sending attacks in this window?

**Models compared:** GCN, GAT, GraphSAGE, SepGNN and an edge-aware GNN, against MLP, Logistic Regression, SVM, Decision Tree, Random Forest, XGBoost and hybrids of them. Every model is scored with **MCC**, because attackers are only 2.9% of devices and accuracy hides missed attacks.

**Two hard tests:**
1. **Zero-day:** train on the first 60% of NF-ToN-IoT-v3 in time, test on attack types that appear only later.
2. **New network:** train on NF-ToN-IoT-v3, test on NF-BoT-IoT-v3, which has other devices and other attackers.

## Methodology

The work follows seven steps. Each step is one folder with its code, a README (method with the equations, how to run, results), and its own `results/` and `figures/` folders holding everything that step measured.

| Step | Folder | What is done | Method in its README |
|---|---|---|---|
| 1. Synthetic network generation | [`1_synthetic_network`](1_synthetic_network/) | A 100-device network where the hacked devices are known; GNNs vs models without the links | [cross-validation, early stopping](1_synthetic_network/README.md#method) |
| 2. Real-world data preparation | [`2_data_preparation`](2_data_preparation/) | Clean NF-ToN-IoT-v3, check for leakage and shortcuts, build one device graph per window, connection features, heterophily | [flows → device graphs](2_data_preparation/README.md#method-from-flows-to-device-graphs) |
| 3. Entropy feature engineering | [`3_entropy_features`](3_entropy_features/) | 12 Shannon-entropy features per device, and their effect on every model | [entropy formula, worked example, the 12 features](3_entropy_features/README.md#method-shannon-entropy) |
| 4. Compromised-device detection | [`4_device_detection`](4_device_detection/) | GNNs, MLP and trees on known attacks, zero-day attacks and a new network; graph ablation; hybrids; edge-aware GNN and thresholds; attack types and anomaly detection | [the three tests, zero-day definition, GraphSAGE equations, MCC](4_device_detection/README.md#method) |
| 5. Connection classification | [`5_connection_classification`](5_connection_classification/) | Classify single flows with E-GraphSAGE / GCN / GAT and baselines | [flow encoder, node embeddings, edge classifier](5_connection_classification/README.md#method) |
| 6. Evaluation and optimization | [`6_evaluation_optimization`](6_evaluation_optimization/) | Merged results, confidence intervals, summary figures; pruning, 8-bit, TensorFlow Lite, gateway simulation, cost scenario, Neo4j | [8-bit formula, pruning](6_evaluation_optimization/README.md#method-pruning-and-8-bit-weights) |
| 7. Edge deployment and monitoring | [`7_edge_deployment`](7_edge_deployment/) | Demo, Prometheus + Grafana replay, GraphSAGE in C on the Tiva C board | [what runs on the board](7_edge_deployment/README.md#method-what-runs-on-the-board) |

**Research questions:**

| Question | Answered in |
|---|---|
| Does a GNN find hacked devices better than models that ignore the links? | steps 1 and 4 |
| Do the real links help on attack types never seen in training (zero-day)? | step 4, [graph ablation](4_device_detection/README.md#does-the-graph-help-graph_ablationpy-4-seeds-mcc) |
| If not, why not, and what helps instead? | step 2 (heterophily), step 3 (entropy features), step 4 (edge-aware GNN, results) |
| Does the detector work on a network it has never seen? | step 4, [new network](4_device_detection/README.md#a-network-the-model-has-never-seen) |
| Can the GNN run on an IoT gateway and on a microcontroller? | steps 6 and 7 |

## Repository structure

```
1_synthetic_network/          step 1: the 100-device synthetic network (data/, results/, figures/)
2_data_preparation/           step 2: dataset preparation, data checks, leakage audit, device graphs, connection features, heterophily
3_entropy_features/           step 3: the 12 entropy features and every run that uses them
4_device_detection/           step 4: device-level models, the main zero-day work
5_connection_classification/  step 5: connection-level models (E-GraphSAGE)
6_evaluation_optimization/    step 6: merged results, confidence intervals, summary figures, compression, gateway, cost
    models/                   the small trained models (8-bit GraphSAGE, TensorFlow Lite GCN and GAT)
    neo4j/                    one real window as a Neo4j graph
7_edge_deployment/            step 7: demo, live monitoring, ARM Cortex-M4F
    live_monitoring/          replay -> Prometheus -> Grafana
    arm_cortex/               GraphSAGE in C99 on the Tiva C LaunchPad + EduBase-V2 LCD (firmware/, keil/)
src/gnn_iot/                  shared Python utilities (entropy functions), tested in tests/
tests/                        unit tests, run by .github/workflows/ci.yml
scripts/                      run_all.ps1 / run_all.sh: every step in order
report/                       the technical report (PDF, Word, LaTeX)
```

Every step folder `N_*/` holds its scripts, a `README.md`, and `results/` (CSV, text, logs) and `figures/` (PNG). Not in Git (downloaded locally): `data_raw/` (the prepared datasets) and `tools/` (Prometheus, Grafana, Zig, the Keil device pack).

## Key results

MCC, mean of 4 seeds unless stated. Full tables are in each step's README and `results/` folder.

| Test | Best model | MCC | Notes |
|---|---|---|---|
| Synthetic network (course task) | GAT | 0.812 | the same GAT without the links: 0.207 |
| Known attacks, real traffic | XGBoost + neighbour mean | 0.927 | the real links help every GNN (+0.04 to +0.12 vs a rewired graph) |
| **Zero-day**, real traffic | **XGBoost + 12 entropy features** | **0.848** | 78% of attackers found, 0.1% false alarms; GraphSAGE 0.458 |
| **Zero-day**, best GNN | Edge-aware GNN, log-compressed features, unweighted loss | 0.692 | 66.0% of attackers found, 0.35% false alarms; was 0.520 ([details](4_device_detection/README.md#edge-aware-gnn-and-threshold-selection-train_edge_aware_gnnpy-4-seeds-zero-day-mcc)) |
| **New network** (ToN-IoT → BoT-IoT) | **XGBoost + MLP, stacked** | **0.828** | GraphSAGE 0.659, MLP 0.630; XGBoost alone 0.461, Random Forest 0.152 |
| Zero-day attack *connections* (edge level) | GCN | 0.777 | 90.6% of attack connections found |
| Compression | GraphSAGE, 8-bit | – | 47 KB → **12 KB**; connection model 173 KB → 40 KB; Random Forest 85.2 MB |
| **ARM Cortex-M4F board** (80 MHz) | GraphSAGE, 8-bit | – | **40–54 ms per window**, **82 of 82** device decisions equal to PyTorch |

## Main findings

1. **Zero-day on the same network:** XGBoost with entropy features is best. The graph does not help here: a rewired or random graph does as well as the real one (GraphSAGE 0.441 real, 0.445 rewired, 0.512 random).
2. **Why the graph does not help:** 98% of a zero-day attacker's neighbours are normal devices (heterophily), so averaging over neighbours hides it.
3. **Entropy features** describe how a device spreads its traffic over destinations, ports and protocols. They raise every model on zero-day, for example XGBoost 0.733 → 0.848 and Random Forest 0.372 → 0.654.
4. **GNNs can be made much better on zero-day:** passing the connection features along every message (edge-aware GNN), log-compressing the inputs and dropping the class weights lifts the best GNN to 0.692. The MLP gains as much (0.718), so this gain comes from the inputs and the loss, not from the graph.
5. **New network:** the trees collapse (XGBoost 0.461, Random Forest 0.152), while GraphSAGE (0.659) and MLP (0.630) transfer. Stacking XGBoost with the MLP gives the best result, 0.828.
6. **No single model wins both tests.** Combining models helps on a new network but hurts on zero-day. The rule chosen in advance (the average) did not win either test.
7. **The GNN fits on a microcontroller:** GraphSAGE with 8-bit weights runs on a 32 KB-RAM Cortex-M4F at about 2.3 ms per device, far faster than the 16 minutes a window covers.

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

The 8-bit GraphSAGE runs in plain C on a Tiva C LaunchPad. Real zero-day test windows are stored in flash; the board builds each window's neighbour lists, runs both GraphSAGE layers, times them with the DWT cycle counter and checks every decision against PyTorch. Details: [`7_edge_deployment/arm_cortex/`](7_edge_deployment/arm_cortex/).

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

No dataset needed: the demo uses one real test window stored in [`7_edge_deployment/results/`](7_edge_deployment/results/).

```bash
pip install -r requirements.txt
python 7_edge_deployment/demo.py
```
```
Window 502: 724 devices, 5 sending zero-day attacks
  zero-day attackers found : 5 of 5
  false alarms             : 2 of 719 normal devices
```

ARM check on a PC, no board needed:

```bash
cd 7_edge_deployment/arm_cortex/firmware
gcc -O2 -o host_test host_test.c gnn_infer.c -lm && ./host_test      # prints PASS
```

Unit tests: `PYTHONPATH=src python -m unittest discover -s tests`.

---

## Reproducing the experiments

**Setup:** Python 3.10, CPU only, run every command from the repository root. Exact package versions are pinned in [`requirements.txt`](requirements.txt).

```bash
pip install -r requirements.txt           # PyTorch, PyTorch Geometric, scikit-learn, XGBoost, ...
pip install -r requirements-tflite.txt    # only for TensorFlow Lite, in a separate environment
```

All our results are already in the steps' `results/` folders, so any step can be checked without running it. [`scripts/run_all.ps1`](scripts/run_all.ps1) (Windows) and [`scripts/run_all.sh`](scripts/run_all.sh) run every step in order with the settings we used. Steps 2, 4, 5 and the compression in step 6 take hours on a laptop CPU. The datasets are not in the repository: see [step 2](2_data_preparation/README.md#getting-the-datasets).

| Step | Commands and full results |
|---|---|
| 1 | [`1_synthetic_network/README.md`](1_synthetic_network/README.md#how-to-run) |
| 2 | [`2_data_preparation/README.md`](2_data_preparation/README.md#how-to-run) |
| 3 | [`3_entropy_features/README.md`](3_entropy_features/README.md#how-to-run) |
| 4 | [`4_device_detection/README.md`](4_device_detection/README.md#results) and the commands under each section |
| 5 | [`5_connection_classification/README.md`](5_connection_classification/README.md) |
| 6 | [`6_evaluation_optimization/README.md`](6_evaluation_optimization/README.md#how-to-run) |
| 7 | [`7_edge_deployment/README.md`](7_edge_deployment/README.md#how-to-run) |

The core commands, in order:

```bash
# 1 synthetic network
python 1_synthetic_network/build_network.py
python 1_synthetic_network/train_and_compare.py
# 2 real data (path to the downloaded NF-ToN-IoT-v3 zip)
python 2_data_preparation/prepare_dataset.py path/to/NF-ToN-IoT-v3.zip
python 2_data_preparation/build_device_graphs.py
python 2_data_preparation/check_leakage.py
# 3 entropy features
python 2_data_preparation/prepare_dataset.py path/to/NF-ToN-IoT-v3.zip --ports-only
python 3_entropy_features/add_entropy_features.py
# 4 devices: known attacks, zero-day, graph ablation, new network, hybrid
python 4_device_detection/train_device_models.py --protocols temporal --test-start 0.6 --unseen-only --tag zd60
python 4_device_detection/graph_ablation.py --tag zd60 --protocols random temporal --test-start 0.6 --unseen-only
python 4_device_detection/cross_dataset_devices.py
python 4_device_detection/hybrid_model.py
# 5 connections
python 5_connection_classification/train_connection_models.py --protocols temporal --val-mode train_windows \
       --test-start 0.6 --unseen-only --epochs 30 --patience 5 --drop-features MIN_TTL MAX_TTL --tag zd60
# 6 evaluation and compression
python 6_evaluation_optimization/collect_results.py
python 6_evaluation_optimization/compress_models.py --test-start 0.6 --unseen-only --tag zd60
python 6_evaluation_optimization/train_demo_model.py
# 7 edge
python 7_edge_deployment/arm_cortex/export_model_c.py
```

---

## Code map

| Idea | File | Where |
|---|---|---|
| Building the synthetic network | `1_synthetic_network/build_network.py` | the whole file |
| GCN and GAT (synthetic) | `1_synthetic_network/models.py` | `class GCN`, `class GAT` |
| Cross-validation | `1_synthetic_network/train_and_compare.py` | `RepeatedStratifiedKFold` |
| Early stopping on the synthetic network | `1_synthetic_network/models.py` | `train_gnn_early_stop` |
| Building a graph from real traffic | `2_data_preparation/build_device_graphs.py` | the loop over windows in `main` |
| Connection features per link | `2_data_preparation/build_edge_features.py` | the whole file |
| Removing the TTL shortcut | `2_data_preparation/check_ttl.py` | the whole file |
| Leakage audit | `2_data_preparation/check_leakage.py` | the whole file |
| Heterophily (who the attackers' neighbours are) | `2_data_preparation/check_heterophily.py` | the whole file |
| Entropy features | `3_entropy_features/add_entropy_features.py`, `src/gnn_iot/features.py` | `entropy_by`, `hist_entropy` |
| GCN, GAT, GraphSAGE (message passing) | `4_device_detection/train_device_models.py` | `class GNN` |
| Zero-day split (train on the past, test on the future) | `4_device_detection/train_device_models.py` | `window_parts` |
| Class weights (attacks are rare) | `4_device_detection/train_device_models.py` | `train_gnn` |
| **Overfitting:** L2 weight decay, dropout, early stopping | `4_device_detection/train_device_models.py` | `train_gnn` and `GNN.forward` (comments mark each one) |
| Training curves (epochs) | `4_device_detection/training_curves.py` | the whole file |
| MCC and false alarms | `4_device_detection/train_device_models.py` | `metrics` |
| SepGNN (own features and neighbours kept apart) | `4_device_detection/train_device_models.py` | `GNN`, the `"sep"` branch |
| XGBoost and the rewired / random graphs | `4_device_detection/graph_ablation.py` | `xgb_fit`, `rewire_degree_preserving`, `random_same_count` |
| Hybrid: mean / max / stacking | `4_device_detection/hybrid_model.py` | `combine` |
| Cross-dataset test | `4_device_detection/cross_dataset_devices.py` | `run_models` |
| Edge-aware GNN, validation and LOAO thresholds | `4_device_detection/train_edge_aware_gnn.py` | `best_threshold`, `at_threshold` |
| Multi-class and anomaly detection | `4_device_detection/multiclass_and_anomaly.py` | the whole file |
| Connection model (E-GraphSAGE) | `5_connection_classification/train_connection_models.py` | `class EdgeGNN`, `train_neural` |
| Pruning | `6_evaluation_optimization/compress_models.py` | `prune_model` |
| 8-bit quantization | `6_evaluation_optimization/compression.py` | `quantize_int8` |
| TensorFlow Lite | `6_evaluation_optimization/convert_to_tflite.py` | the whole file |
| Gateway simulation | `6_evaluation_optimization/gateway_simulation.py` | the loop over test windows |
| Cost of cloud vs edge detection | `6_evaluation_optimization/cost_scenario.py` | `main` (steps 1 to 6) |
| Finding a result file in any step's `results/` | `6_evaluation_optimization/outputs.py` | `find` |
| Confidence intervals | `6_evaluation_optimization/confidence.py` | the whole file |
| Neo4j | `6_evaluation_optimization/neo4j/export_to_neo4j.py`, `import.cypher` | |
| Prometheus metrics | `7_edge_deployment/live_monitoring/live_detector.py` | the `Gauge` / `Counter` definitions |
| Model export to C headers | `7_edge_deployment/arm_cortex/export_model_c.py` | the whole file |
| GraphSAGE in C (neighbour lists, 2 layers, softmax) | `7_edge_deployment/arm_cortex/firmware/gnn_infer.c` | `build_neighbours`, `gnn_forward` |
| Board program (clock, UART, cycle counter, LEDs) | `7_edge_deployment/arm_cortex/firmware/main_tm4c.c` | `main` |
| LCD demo (model re-run live) | `7_edge_deployment/arm_cortex/firmware/main_tm4c.c`, `edubase_lcd.c` | `lcd_demo` |

## Verification and reproducibility

- **Saved results reproduce:** the leakage audit, the entropy graph ablation and the hybrid were re-run from scratch and match the saved files (leakage audit byte-identical; graph ablation 40/40 rows and hybrid 96/96 rows with ΔMCC = 0). After the move to the seven step folders, the evaluation scripts, the demo, the cost scenario, the Neo4j and C export and the board check were re-run and produced the same files. Record: [`6_evaluation_optimization/results/reproduction_check.txt`](6_evaluation_optimization/results/reproduction_check.txt).
- **One split for every script:** the zero-day split is defined once (`window_parts`) and asserts that the test period starts at 60% or later, so test traffic can never overlap training traffic.
- **Leakage audit:** no link crosses windows, test traffic is entirely later in time, no test attacker is a copy of a training device ([`2_data_preparation/results/leakage_audit.txt`](2_data_preparation/results/leakage_audit.txt)).
- **Thresholds:** every threshold other than 0.5 is chosen on training-period data only (validation windows or leave-one-attack-type-out); the test windows are never used for any choice.
- **Seeds:** the real-traffic models are trained with 4 seeds (exceptions under Limitations); the tables report the mean, and [`6_evaluation_optimization/results/mcc_ci.csv`](6_evaluation_optimization/results/mcc_ci.csv) gives confidence intervals.
- **C against PyTorch:** `host_test.c` (on a PC) and `check_board_output.py` (on the board) compare every device's probability and decision with the PyTorch reference in [`7_edge_deployment/results/arm_reference.csv`](7_edge_deployment/results/arm_reference.csv).
- **CI:** [`.github/workflows/ci.yml`](.github/workflows/ci.yml) compiles every Python file and runs the unit tests on every push to main and every pull request.

## Limitations

| Done and measured | Not done |
|---|---|
| Training and testing on two real NetFlow datasets (lab testbeds) | Capture from a live production network |
| Zero-day test on later, unseen attack types | Attackers that are entirely new machines inside NF-ToN-IoT-v3 (95.7% were seen in training) |
| New-network test, device level | New-network test at the connection level |
| 4 seeds for the real-traffic models | The connection-level GCN and GAT use 2 seeds; compressing every device model (step 6) uses 1 seed |
| Gateway timing on a laptop CPU (one core) | Timing on real gateway hardware |
| Cost scenario from the measured data size and model sizes | Measured cloud or hardware costs (prices are assumptions) |
| Live dashboard replaying recorded windows | Live traffic into the dashboard |
| GraphSAGE inference on a TM4C123GH6PM (Tiva C LaunchPad): 4 stored windows (at most 64 devices and 512 links each, limited by 32 KB RAM), 82/82 decisions equal to PyTorch, 40–54 ms per window | Building graphs from raw flows on the microcontroller; the entropy-feature or edge-aware model on the board (it uses the 92 base features); training on the board |

## Authors

Jana Wasfi and Elaf Qattan. College of Computer Science and Engineering, Taibah University, Madinah, Saudi Arabia.

## License

Code: MIT ([`LICENSE`](LICENSE)). The NF-ToN-IoT-v3 and NF-BoT-IoT-v3 datasets belong to their authors; please cite them if you use them.
