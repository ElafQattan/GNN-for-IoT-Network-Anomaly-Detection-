# GNN for Zero-Day Attack Detection in IoT Networks

**Graph neural networks that find hacked IoT devices in real network traffic, including attacks never seen in training.**

![Python 3.10](https://img.shields.io/badge/python-3.10-blue)
![PyTorch Geometric](https://img.shields.io/badge/PyTorch%20Geometric-2.8-orange)

A course project at Taibah University.
- **The idea:** when an IoT device is hacked, it starts talking to devices it normally ignores. A graph neural network (GNN) looks at each device together with the devices it talks to.
- **The question:** does a GNN catch hacked devices better than models that look at each device alone? Above all for **zero-day attacks**, the attack types it never saw in training.

![No single model wins both tests](figures/zd_summary.png)

## Overview

- **Data:** 27.5 million real network flows (NF-ToN-IoT-v3).
  - Every 50,000 flows (about 16 minutes) become one graph: devices are nodes, and two devices that talked are linked.
  - Each device gets 92 traffic features, and 12 entropy features later on.
- **Two hard tests:**
  1. **Zero-day:** train on the first 60% of the traffic, test on attack types that only appear later.
  2. **New network:** train on NF-ToN-IoT-v3, test on NF-BoT-IoT-v3 (other devices, other attackers).
- **Models:**
  - GNNs: GCN, GAT, GraphSAGE.
  - Baselines: MLP, Logistic Regression, Decision Tree, Random Forest, XGBoost.
- **Measure:** MCC. Only 1 to 3% of the devices attack, so accuracy hides missed attackers.
- **From model to device:** the model is made small for an IoT gateway, replayed live in Grafana, and ported to C for an ARM microcontroller.

## Timeline

Each stage answered one question, and its answer started the next stage.

```mermaid
flowchart TD
  S1["1 Synthetic network"] -->|"GNN uses the links<br/>MCC 0.81 vs 0.21 without them"| S2["2 Real data"]
  S2 -->|"85% repeated flows, TTL shortcut:<br/>split by time, drop TTL"| S3["3 Find hacked devices"]
  S3 -->|"device level works:<br/>go finer"| S4["4 Classify connections"]
  S4 -->|"GNNs work but must<br/>fit a gateway"| S5["5 Model optimization"]
  S5 --> S6["6 Results and 7 Neo4j"]
  S6 -->|"audit the zero-day result:<br/>graph does not help,<br/>96% same attacker machines"| S8["8 New network"]
  S8 -->|"trees collapse:<br/>why, and how to fix it?"| S3b["3 Entropy features + hybrid"]
  S5 -->|"12 KB device model"| S9["9 Live monitoring"]
  S9 --> S10["10 ARM Cortex-M4F"]
```

| Stage | Question | What we found | So next |
|---|---|---|---|
| [1. Synthetic network](01_synthetic_network/) | Can a GNN use links that other models ignore? | GAT MCC 0.812; the same GAT without links 0.207; Random Forest 0.030 | It works on data we built, so test it on real traffic |
| [2. Real data](02_real_data/) | Is the real data safe to learn from? | 85% of the flows are repeats. TTL alone gives MCC 0.674 because it recognises the attackers' computers | Split by time (the zero-day test) and remove TTL |
| [3. Find hacked devices](03_find_hacked_devices/) | Which model finds hacked devices, also zero-day ones? | Random Forest has 98.9% accuracy but finds only 17%. Zero-day MCC: GraphSAGE 0.441, MLP 0.478 | Rank by MCC; then go to single connections |
| [4. Classify connections](04_classify_connections/) | Can we flag each attack connection? | Zero-day: GCN finds 90.6% of attack connections, Random Forest 79.3% | The models work, but they must fit a small gateway |
| [5. Model optimization](05_model_optimization/) | Can the model fit an IoT gateway? | Connection model 173 KB → 40 KB with no loss; device model 47 KB → 12 KB; a Random Forest needs 85 MB | The 12 KB model goes to live monitoring and the microcontroller |
| [6. Results](06_results/), [7. Neo4j](07_neo4j/) | How sure are the numbers? What does a window look like? | 95% confidence intervals over 4 seeds; one real window as a Neo4j graph | Audit the zero-day result itself |
| [3b. Graph ablation](03_find_hacked_devices/#3b-does-the-graph-help) | Do the real links help, and is XGBoost better? | Known attacks: real links help (+0.04 to +0.12). Zero-day: they do not, and **XGBoost reaches 0.733** | Test on another network; find out why the graph fails |
| [8. New network](08_cross_dataset/) | Does it work on devices and attackers never seen? | Trees collapse (XGBoost 0.394, Random Forest 0.150); MLP 0.605 and GraphSAGE 0.549 hold up | Find features that carry over |
| [3c–3e. Entropy + hybrid](03_find_hacked_devices/#3c-why-the-graph-fails-on-zero-day) | Why does the graph fail, and what fixes it? | 98% of an attacker's neighbours are normal. With entropy: **zero-day XGBoost 0.848**, new network GraphSAGE 0.659. XGBoost + MLP stacked: **0.828** on the new network | The best model depends on the test |
| [9. Live monitoring](09_live_monitoring/) | Can the detector run live? | Replay in Grafana; median 2.5 ms per window | Go smaller: a microcontroller |
| [10. ARM Cortex-M4F](10_arm_cortex/) | Does it fit a chip with 32 KB RAM? | C code: 23 KB flash, 18 KB RAM, same decisions as PyTorch on a PC | Board timing (needs the LaunchPad) |

## Results

MCC, mean of 4 seeds. Zero-day = NF-ToN-IoT-v3, attack types never seen in training. New network = train on NF-ToN-IoT-v3, test on NF-BoT-IoT-v3.

| Model | Zero-day | Zero-day + entropy | New network | New network + entropy |
|---|---|---|---|---|
| XGBoost | 0.733 | **0.848** | 0.394 | 0.461 |
| Random Forest | 0.372 | 0.654 | 0.150 | 0.152 |
| MLP (no graph) | 0.478 | 0.540 | **0.605** | 0.630 |
| GraphSAGE | 0.441 | 0.458 | 0.549 | **0.659** |
| GCN | 0.261 | - | 0.271 | 0.529 |
| XGBoost + MLP, stacked | - | 0.598 | - | **0.828** |

**Which model when:**
- Traffic like the training network: **XGBoost with entropy features**.
- A network never seen: **GraphSAGE or MLP with entropy**, or XGBoost + MLP stacked.

![Real links help on known attacks, not on zero-day](figures/zd_graph_ablation.png)

## Try It

No dataset needed:

```bash
pip install -r requirements.txt
python 05_model_optimization/demo.py
```
```
Window 502: 724 devices, 5 sending zero-day attacks
  zero-day attackers found : 5 of 5
  false alarms             : 2 of 719 normal devices
```

**With the datasets:**
- Download them ([`data/README.md`](data/README.md)), then run [`scripts/run_all.ps1`](scripts/run_all.ps1) or [`scripts/run_all.sh`](scripts/run_all.sh).
- You don't need to run anything to check a step: every result is already in [`results/`](results/) (index: [`results/README.md`](results/README.md)).
- [`results/reproduction_check.txt`](results/reproduction_check.txt) records the main results rerun from scratch, with identical numbers.

## Repository

```
01_synthetic_network/    1  the course task on a 100-device network we built
02_real_data/            2  real traffic: checks, leakage audit, device graphs, entropy features
03_find_hacked_devices/  3  finding hacked devices: models, graph ablation, entropy, hybrid
04_classify_connections/ 4  classifying every connection
05_model_optimization/   5  pruning, 8-bit, TensorFlow Lite, gateway speed, demo
06_results/              6  collects results, confidence intervals, figures
07_neo4j/                7  one real window as a Neo4j graph
08_cross_dataset/        8  test on a network never seen (NF-BoT-IoT-v3)
09_live_monitoring/      9  live replay: detector -> Prometheus -> Grafana
10_arm_cortex/           10 GraphSAGE in C for the Tiva C LaunchPad

results/   every result file (index in results/README.md), training logs in results/logs/
figures/   every figure          models/   the small trained models
data/      how to get the data   scripts/  run_all.ps1 / run_all.sh
```

<details>
<summary><b>Where each idea is in the code</b></summary>

| Idea | File | Where |
|---|---|---|
| GCN and GAT on the synthetic network | `01_synthetic_network/models.py` | `class GCN`, `class GAT`, `train_gnn_early_stop` |
| Building a graph from real traffic | `02_real_data/build_device_graphs.py` | the loop over windows in `main` |
| TTL shortcut | `02_real_data/check_ttl.py` | the whole file |
| Leakage audit | `02_real_data/check_leakage.py` | the whole file |
| Heterophily | `02_real_data/check_heterophily.py` | the whole file |
| Entropy features | `02_real_data/add_entropy_features.py` | `entropy_by`, `hist_entropy` |
| GCN, GAT, GraphSAGE, SepGNN | `03_find_hacked_devices/train_device_models.py` | `class GNN` |
| Zero-day split | `03_find_hacked_devices/train_device_models.py` | `window_parts` |
| Class weights, weight decay, dropout, early stopping | `03_find_hacked_devices/train_device_models.py` | `train_gnn` |
| MCC and false alarms | `03_find_hacked_devices/train_device_models.py` | `metrics` |
| XGBoost, rewired and random graphs | `03_find_hacked_devices/graph_ablation.py` | `xgb_fit`, `rewire_degree_preserving`, `random_same_count` |
| Hybrid: mean, max, stacking | `03_find_hacked_devices/hybrid_model.py` | `combine` |
| Connection model (E-GraphSAGE) | `04_classify_connections/train_connection_models.py` | `class EdgeGNN`, `train_neural` |
| Pruning | `05_model_optimization/compress_models.py` | `prune_model` |
| 8-bit quantization and model size | `05_model_optimization/compression.py` | `quantize_int8`, `storage_bytes` |
| TensorFlow Lite | `05_model_optimization/convert_to_tflite.py` | the whole file |
| Gateway simulation | `05_model_optimization/gateway_simulation.py` | the loop over test windows |
| Confidence intervals | `06_results/confidence.py` | the whole file |
| Cross-dataset test | `08_cross_dataset/cross_dataset_devices.py` | `run_models` |
| Prometheus metrics | `09_live_monitoring/live_detector.py` | the `Gauge` / `Counter` definitions |
| GraphSAGE in C | `10_arm_cortex/firmware/gnn_infer.c` | `gnn_forward` |

</details>

## Limitations

- Both datasets come from lab testbeds. Inside NF-ToN-IoT-v3 most zero-day attackers are machines that already attacked in training, which is why stage 8 tests a second network.
- The new-network test covers devices, not single connections.
- Live monitoring replays recorded traffic; it is not a capture from a live network.
- Gateway speed was measured on a laptop CPU. The microcontroller code is verified on a PC; its board timing needs a run on the LaunchPad.

## Authors

Jana Wasfi and Elaf Qattan, supervised by Dr. Wael G. Alheadary. College of Computer Science and Engineering, Taibah University, Madinah, Saudi Arabia.

## License

Code: MIT ([`LICENSE`](LICENSE)). NF-ToN-IoT-v3 and NF-BoT-IoT-v3 belong to their authors; see [`data/README.md`](data/README.md).
