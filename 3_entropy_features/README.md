# 3 · Entropy feature engineering

Twelve Shannon-entropy features per device that describe **how** a device spreads its traffic, not **who** it talks to. They are the main fix for zero-day attacks: they raise every model on attack types never seen in training (XGBoost 0.733 → **0.848** MCC).

- [Files](#files)
- [Method: Shannon entropy](#method-shannon-entropy)
- [How to run](#how-to-run)
- [Results](#results)
- [results/ and figures/](#results-and-figures)

## Files

| File | What it does |
|---|---|
| `add_entropy_features.py` | Adds the 12 entropy features to every device of every window; writes a copy of the graphs with 92 + 12 = 104 features (`node_graphs_entropy.npz`). Labels are never used. |

The experiments with these features use the model scripts of step 4 on the entropy graphs; their results are saved here (any run whose tag contains `entropy`).

## Method: Shannon entropy

**Why.** A zero-day attack is a type the model has never seen, so features that describe one attack type do not transfer. What many attack types share is the *shape* of the traffic: a DoS sends everything to one target, a scan spreads its flows over many devices or ports, normal devices sit in between. Entropy measures exactly this spread, independently of which addresses or ports are used. It also does not need the neighbours to look like the attacker, which matters because 98% of a zero-day attacker's neighbours are normal (step 2, heterophily).

**Formula.** For one device and one category (for example destination port), let $p_i$ be the share of the device's flows with value $i$:

$$H = -\sum_i p_i \log_2 p_i \quad \text{(bits)}$$

$H = 0$ when every flow has the same value; $H = \log_2 k$ when the flows are spread evenly over $k$ values.

**Worked example.** A device sends 8 flows in a window.

| Destinations of the 8 flows | $p_i$ | $H$ |
|---|---|---|
| all 8 to one device (DoS, brute force) | 1 | $-1 \cdot \log_2 1 = 0$ bits |
| 2 each to 4 devices | 1/4 each | $-4 \cdot \tfrac14 \log_2 \tfrac14 = 2$ bits |
| 1 each to 8 devices (scan) | 1/8 each | $-8 \cdot \tfrac18 \log_2 \tfrac18 = 3$ bits |

**The 12 features** (every flow weighted equally; code: `entropy_by`, `hist_entropy`):

| Group | Feature | Meaning |
|---|---|---|
| Flows the device sends | `out_H_dst_ip` | spread over destination devices |
| | `out_H_dst_port` | spread over destination ports |
| | `out_H_src_port` | spread over its own source ports |
| | `out_H_l7_proto` | spread over application protocols |
| Flows the device receives | `in_H_src_ip` | spread over the devices that contact it |
| | `in_H_dst_port` | spread over its ports that are contacted |
| | `in_H_src_port` | spread over the senders' source ports |
| Neighbours | `nb_H_degree` | entropy of its neighbours' degrees |
| | `nb_diff_H_dst_ip` | its `out_H_dst_ip` minus its neighbours' mean |
| | `nb_diff_H_dst_port` | its `out_H_dst_port` minus its neighbours' mean |
| Whole window | `win_H_degree` | entropy of the degree distribution of the window graph |
| | `win_dH_degree` | change of `win_H_degree` since the previous window |

The `nb_diff_` features compare a device with its own neighbours, so an attacker among normal neighbours stands out instead of being averaged away.

## How to run

The ToN-IoT cache was made before ports were stored, so the ports are extracted first in the same order (the script checks the order). The BoT-IoT cache already has them.

```bash
python 2_data_preparation/prepare_dataset.py path/to/NF-ToN-IoT-v3.zip --ports-only
python 3_entropy_features/add_entropy_features.py
python 3_entropy_features/add_entropy_features.py --cache data_raw/nf-bot-iot-v3/nf_bot_iot_v3_cache.npz \
       --graphs data_raw/nf-bot-iot-v3/node_graphs.npz --out data_raw/nf-bot-iot-v3/node_graphs_entropy.npz

# experiments with the entropy features (results saved in 3_entropy_features/results/)
python 2_data_preparation/check_leakage.py --tag _entropy --graphs data_raw/nf-ton-iot-v3/node_graphs_entropy.npz
python 4_device_detection/graph_ablation.py --tag zd60_entropy --protocols random temporal --test-start 0.6 --unseen-only \
       --gnns sage sep --null-graphs rewired --graphs data_raw/nf-ton-iot-v3/node_graphs_entropy.npz
python 4_device_detection/cross_dataset_devices.py --tag _entropy --ton data_raw/nf-ton-iot-v3/node_graphs_entropy.npz \
       --bot data_raw/nf-bot-iot-v3/node_graphs_entropy.npz
```

## Results

**Attackers sit at the extremes in both datasets.** For example, source-port entropy is 8.6 for attackers vs 0.2 for normal devices in ToN-IoT, and 10.8 vs 0.2 in BoT-IoT.

**Not a shortcut.** The leakage audit on these features: the strongest single entropy feature is `in_H_dst_port` (MCC 0.661). It reflects many open connections, which is behaviour, not a machine identity like TTL.

**Effect on every model** (4 seeds, MCC; 92 = base features from step 2, 104 = with entropy):

<p align="center"><img src="figures/zd_entropy.png" width="600"></p>

| Model | Zero-day, 92 | Zero-day, 104 | New network, 92 | New network, 104 |
|---|---|---|---|---|
| XGBoost | 0.733 | **0.848** | 0.394 | 0.461 |
| XGBoost + neighbour mean | 0.764 | 0.827 | 0.369 | 0.371 |
| Random Forest | 0.372 | 0.654 | 0.150 | 0.152 |
| Decision Tree | 0.522 | 0.591 | 0.251 | 0.069 |
| Logistic regression | 0.427 | 0.455 | 0.330 | 0.163 |
| MLP | 0.478 | 0.540 | 0.605 | 0.630 |
| SepGNN | 0.485 | 0.530 | 0.502 | 0.574 |
| GraphSAGE, real graph | 0.441 | 0.458 | 0.549 | **0.659** |
| GraphSAGE, rewired graph | 0.445 | 0.535 | – | – |
| GCN | 0.261 | – | 0.271 | 0.529 |
| GAT | 0.269 | – | 0.312 | 0.377 |

(– = not run in that setting. The 92-feature numbers are in [`4_device_detection/results/`](../4_device_detection/results/).)

- **Zero-day:** entropy raises every model. XGBoost with entropy is the best zero-day model: MCC 0.848, 78% of attackers found, 0.1% false alarms (+0.115, paired p = 0.02).
- **New network:** it helps the neural and graph models (GCN +0.26, GraphSAGE +0.11, GAT +0.07, MLP +0.03), leaves the trees low (XGBoost 0.394 → 0.461, Random Forest unchanged) and makes the Decision Tree and logistic regression worse.
- **Inside one network, the real links still do not help on zero-day:** GraphSAGE on a rewired graph (0.535) does as well as on the real one (0.458).

## results/ and figures/

| File | Made by | What is in it |
|---|---|---|
| `results/graph_ablation_zd60_entropy.csv` (+ `_rewiring`) | `4_device_detection/graph_ablation.py --tag zd60_entropy` | All models with the entropy features, known and zero-day |
| `results/cross_dataset_devices_entropy.csv` | `4_device_detection/cross_dataset_devices.py --tag _entropy` | Train ToN-IoT, test BoT-IoT, with entropy |
| `results/cross_dataset_devices_per_class_entropy.csv` | same | Share of attackers found per BoT-IoT attack type |
| [`results/leakage_audit_entropy.txt`](results/leakage_audit_entropy.txt), `.csv` | `2_data_preparation/check_leakage.py --tag _entropy` | Single-feature scores of the entropy features |
| `results/logs/` | the runs above | Training logs |
| `figures/zd_entropy.png` | `6_evaluation_optimization/zero_day_figures.py` | Zero-day MCC with and without entropy |

The entropy graphs themselves (`node_graphs_entropy.npz`) are large and stay in `data_raw/`.

**Next:** [step 4, compromised-device detection](../4_device_detection/).
