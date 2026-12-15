# Step 3 - Finding the hacked devices (node classification)

The course task on real traffic: for every device in every window, is it hacked?

| File | What it does | Output |
|---|---|---|
| `train_device_models.py` | Trains GCN, GAT, GraphSAGE and 4 baselines; tests on known attacks and on zero-day attacks | `results/node_classification_*.csv` |
| `training_curves.py` | Loss and MCC after every epoch, and the epoch early stopping keeps | `figures/training_curves.png` |
| `graph_ablation.py` | Does the graph itself help? GNNs on the real, a rewired and a random graph, against LR, Decision Tree, RF, **XGBoost**, XGBoost + neighbour mean and MLP | `results/graph_ablation_*.csv` |

**Where to look in `train_device_models.py`:**
- the three GNNs: `class GNN`
- the zero-day split (train on the first 60% of the time): `window_parts`
- class weights and overfitting (weight decay, dropout, early stopping): `train_gnn`
- MCC and false alarms: `metrics`

**Result (zero-day):** GraphSAGE finds 70% of the hacked devices, Random Forest 17%.

## Does the graph help? (`graph_ablation.py`, 4 seeds, MCC)

The GNNs are trained three times:
- **real:** who talked to whom.
- **rewired:** every device keeps its number of links, but the partners are shuffled.
- **random:** the same number of links, between random devices.

| Model | Known attacks (random split) | Zero-day attacks |
|---|---|---|
| XGBoost + neighbour mean | **0.927** | **0.764** |
| XGBoost | 0.916 | 0.733 |
| Random Forest | 0.914 | 0.372 |
| Decision Tree | 0.855 | 0.522 |
| GraphSAGE, real graph | 0.809 | 0.441 |
| GraphSAGE, rewired graph | 0.766 | 0.445 |
| GraphSAGE, random graph | 0.733 | 0.512 |
| MLP (no graph) | 0.801 | 0.478 |
| Logistic regression | 0.774 | 0.427 |
| GCN, real / rewired / random | 0.622 / 0.509 / 0.589 | 0.261 / 0.255 / 0.385 |
| GAT, real / rewired / random | 0.627 / 0.509 / 0.672 | 0.269 / 0.197 / 0.423 |

**Known attacks:**
- The real links carry information. Every GNN is better on the real graph than on the rewired one: GCN +0.11, GAT +0.12, GraphSAGE +0.04, all with p < 0.02 (paired t-test over 4 seeds).
- Adding the mean of the neighbours' features also helps XGBoost.

**Zero-day attacks:**
- The real links do not help. The real graph is no better than the rewired one, and worse than a random graph.
- XGBoost is clearly the best model here.

**Without the 7 shortcut candidates** found by `2_real_data/check_leakage.py` (`--tag zd60_noshortcut`, both directions, 14 features), the zero-day results stay the same: XGBoost 0.729, GraphSAGE 0.461, MLP 0.479. So these features are not what the models rely on.

Accuracy is not used to compare models, because only about 1.4% of the zero-day test devices attack. The Random Forest reaches 98.9% accuracy while finding only 17% of the attackers. We rank by **MCC** and also report recall, false-alarm rate, PR-AUC, ROC-AUC, F1, the confusion counts, training time and inference time per device (all in the CSV).

```bash
python 3_find_hacked_devices/graph_ablation.py --tag zd60 --protocols random temporal --test-start 0.6 --unseen-only
```

## Fixing zero-day: entropy features and a heterophily-aware GNN

**Why the graph fails on zero-day:**
- 94% (training period) to 98% (test period) of an attacker's neighbours are normal victims. Averaging over neighbours dilutes the attacker's own signal.
- The share of links involving attackers falls from 55% to 15.5% between the periods.

We tried two fixes (4 seeds, MCC):
- **Entropy features** (`2_real_data/add_entropy_features.py`).
- **SepGNN** (`GNN("sep")` in `train_device_models.py`): the device's own features, its 1-hop and its 2-hop neighbours go through separate channels and are only joined at the end (the H2GCN idea).

| Model | Zero-day, 92 features | Zero-day, + entropy | Change (paired p) |
|---|---|---|---|
| XGBoost | 0.733 | **0.848** | +0.115 (p = 0.02) |
| Random Forest | 0.372 | 0.654 | +0.282 (p = 0.07) |
| MLP | 0.478 | 0.540 | +0.062 (p = 0.03) |
| SepGNN | 0.485 | 0.530 | +0.046 (p = 0.35) |
| GraphSAGE (real graph) | 0.441 | 0.458 | +0.016 (p = 0.25) |
| GraphSAGE (rewired graph) | - | 0.535 | |

- **Entropy helps zero-day:** XGBoost with entropy is the best zero-day model (0.848 MCC, 78% of attackers found, 0.1% false alarms).
- **SepGNN is not significantly better than GraphSAGE** (0.485 vs 0.441, p = 0.17).
- **Inside one network, the real links still do not help on zero-day:** the rewired graph is as good or better.

```bash
python 3_find_hacked_devices/graph_ablation.py --tag zd60_entropy --protocols random temporal --test-start 0.6 --unseen-only \
       --gnns sage sep --null-graphs rewired --graphs data_raw/nf-ton-iot-v3/node_graphs_entropy.npz
```

