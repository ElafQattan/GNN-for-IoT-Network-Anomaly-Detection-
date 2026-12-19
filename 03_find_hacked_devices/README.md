# Step 3 - Finding the hacked devices (node classification)

The course task on real traffic: for every device in every window, is it hacked?

| File | What it does | Output |
|---|---|---|
| `train_device_models.py` | Trains GCN, GAT, GraphSAGE and 4 baselines; tests on known attacks and on zero-day attacks | `results/node_classification_*.csv` |
| `training_curves.py` | Loss and MCC after every epoch, and the epoch early stopping keeps | `figures/training_curves.png` |
| `train_edge_aware_gnn.py` | Edge-aware GNN (connection features in every message) against GraphSAGE, SepGNN and MLP; threshold 0.5, validation threshold and leave-one-attack-type-out (LOAO) threshold | `results/edge_aware_gnn_*.csv` |
| `threshold_baselines.py` | Logistic regression, Random Forest and XGBoost with the same two thresholds (fair comparison) | `results/threshold_baselines_zd60.csv` |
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

<p align="center"><img src="../figures/zd_graph_ablation.png" width="700"></p>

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

**Without the 7 shortcut candidates** found by `02_real_data/check_leakage.py` (`--tag zd60_noshortcut`, both directions, 14 features), the zero-day results stay the same: XGBoost 0.729, GraphSAGE 0.461, MLP 0.479. So these features are not what the models rely on.

Accuracy is not used to compare models, because only about 1.4% of the zero-day test devices attack. The Random Forest reaches 98.9% accuracy while finding only 17% of the attackers. We rank by **MCC** and also report recall, false-alarm rate, PR-AUC, ROC-AUC, F1, the confusion counts, training time and inference time per device (all in the CSV).

```bash
python 03_find_hacked_devices/graph_ablation.py --tag zd60 --protocols random temporal --test-start 0.6 --unseen-only
```

## Fixing zero-day: entropy features and a heterophily-aware GNN

**Why the graph fails on zero-day** (`02_real_data/check_heterophily.py`):

<p align="center"><img src="../figures/zd_heterophily.png" width="640"></p>

- 94% (training period) to 98% (test period) of an attacker's neighbours are normal victims. Averaging over neighbours dilutes the attacker's own signal.
- The share of links involving attackers falls from 55% to 15.5% between the periods.

We tried two fixes (4 seeds, MCC):
- **Entropy features** (`02_real_data/add_entropy_features.py`).
- **SepGNN** (`GNN("sep")` in `train_device_models.py`): the device's own features, its 1-hop and its 2-hop neighbours go through separate channels and are only joined at the end (the H2GCN idea).

<p align="center"><img src="../figures/zd_entropy.png" width="600"></p>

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
python 03_find_hacked_devices/graph_ablation.py --tag zd60_entropy --protocols random temporal --test-start 0.6 --unseen-only \
       --gnns sage sep --null-graphs rewired --graphs data_raw/nf-ton-iot-v3/node_graphs_entropy.npz
```

## Hybrid: XGBoost + GraphSAGE (`hybrid_model.py`, 4 seeds, MCC)

XGBoost wins zero-day (0.848) and GraphSAGE wins the new network (0.659), so we tried combining them.
The combination rules were fixed before testing:
- **mean**: average of the attack probabilities. This was declared the main rule.
- **max**: flag a device if any model flags it.
- **stack**: logistic regression on the models' outputs, fitted on validation devices only.

Scenarios:
- **zeroday**: ToN-IoT, unseen attack types.
- **newnet**: train on ToN-IoT, test on all of BoT-IoT.

<p align="center"><img src="../figures/zd_hybrid.png" width="860"></p>

| Model | Zero-day | New network |
|---|---|---|
| XGBoost alone | **0.848** | 0.461 |
| GraphSAGE alone | 0.458 | 0.659 |
| MLP alone | 0.540 | 0.630 |
| XGBoost + GraphSAGE (mean, main rule) | 0.625 | 0.653 |
| XGBoost + GraphSAGE (max) | 0.534 | 0.721 |
| XGBoost + GraphSAGE (stack) | 0.531 | 0.776 ± 0.106 |
| XGBoost + MLP (mean) | 0.765 | 0.595 |
| XGBoost + MLP (stack) | 0.598 | **0.828 ± 0.031** (recall 87%, false alarms 5%) |
| XGBoost + GraphSAGE + MLP (max) | 0.495 | 0.776 |

- **No single combination wins both scenarios.** The main rule (mean) is worse than XGBoost alone on zero-day and about equal to GraphSAGE on the new network.
- **On the new network, stacking is the best result so far** (XGBoost + MLP 0.828). The stacker is fitted on ToN-IoT validation devices only; BoT-IoT is never seen in training.
- **On zero-day, any combination hurts.** XGBoost alone stays best, because the weaker model adds false alarms.
- **Adding GraphSAGE to the stack does not beat adding the MLP** (0.776 vs 0.828, with a large spread).

```bash
python 03_find_hacked_devices/hybrid_model.py --seeds 4      # ~3 min, writes results/hybrid_model.csv
```

## Edge-aware GNN and threshold selection (`train_edge_aware_gnn.py`, 4 seeds, zero-day MCC)

Two changes aimed at the weak zero-day results of the GNNs (92 device features, no entropy):

1. **Edge-aware GNN.** Every message from a neighbour also carries the features of the connection itself
   (`02_real_data/build_edge_features.py`), aggregated with mean and max, plus a separate own-feature channel.
   An attacker's own attack flows reach it even when all its neighbours are normal.
2. **Threshold chosen on training-period data.** *Validation threshold*: best MCC on the validation windows.
   *LOAO threshold*: each of the 4 attack types seen in training (scanning, DDoS, DoS, injection) is held out in
   turn, the model is trained without it, and the threshold with the best mean MCC on the held-out types is used.
   The test windows are never used for any choice.

| Model | Threshold 0.5 | Validation threshold | LOAO threshold | Recall (validation thr.) | False alarms (validation thr.) |
|---|---|---|---|---|---|
| **Edge-aware GNN** | **0.520** | **0.632 ± 0.039** | 0.458 | 76.0% | 0.93% |
| SepGNN | 0.463 | 0.561 | 0.402 | 58.8% | 0.71% |
| GraphSAGE | 0.438 | 0.441 ± 0.180 | 0.355 | 47.6% | 0.99% |
| MLP | 0.479 | 0.621 | 0.423 | 55.4% | 0.33% |
| Logistic regression | 0.423 | 0.188 | 0.291 | 21.5% | 1.35% |
| Random Forest | 0.683 | 0.282 | 0.534 | 12.0% | 0.00% |
| XGBoost | 0.726 | **0.744** | 0.690 | 57.4% | 0.03% |

- The edge-aware GNN is the best GNN: 0.520 at threshold 0.5 (highest recall of all models, 80.6%) and 0.632 with the validation threshold, the first GNN above 0.5 on zero-day. XGBoost stays best (0.744).
- The MLP gains almost as much from the threshold (0.621), so part of the gain is the threshold, not the graph.
- The LOAO threshold lowers MCC for every model, the baselines included (`threshold_baselines.py` uses the same folds): held-out types get lower scores, so it picks low thresholds (mostly 0.05-0.37) and false alarms rise to 3-5%. The unseen test attackers look more like known attacks (95.7% are machines that attacked in training).
- The 0.5 column is a rerun; it matches `graph_ablation_zd60_sep_base.csv` up to run-to-run variation except Random Forest, whose zero-day MCC varies strongly between runs (scores of unseen attackers lie near 0.5).
- Known attacks (random split, `results/edge_aware_gnn_random.csv`): edge-aware GNN 0.817 at 0.5 and 0.884 with the validation threshold.

### Log-compressed features and unweighted loss (`--log-features --class-weight-power 0`)

The high validation thresholds above show that the balanced class weights (attacker loss x16.7) and the long tails
of some features push the scores of normal devices up. A second `log1p` on all device and connection features and
plain cross-entropy (no class weights) fix this, with no threshold tuning (`results/edge_aware_gnn_zd60_log.csv`):

| Model | MCC at 0.5 | Validation threshold | Precision | Recall | False alarms |
|---|---|---|---|---|---|
| **Edge-aware GNN** | **0.692 ± 0.053** | 0.688 | 73.5% | **66.0%** | 0.35% |
| SepGNN | 0.665 ± 0.074 | 0.668 | 75.3% | 59.5% | 0.28% |
| GraphSAGE | 0.639 ± 0.056 | 0.640 | 70.6% | 58.9% | 0.35% |
| MLP | 0.718 ± 0.023 | 0.727 | 90.6% | 57.3% | 0.08% |
| XGBoost (above) | 0.726 | 0.744 | 82.3% | 64.7% | 0.20% |

- Every GNN gains 0.17-0.20 MCC at the plain threshold 0.5; the edge-aware GNN is within 0.034 of XGBoost and has the highest recall.
- The MLP gains as much (0.718), so this gain comes from the input scaling and the loss, not from the graph.

```bash
python 02_real_data/build_edge_features.py data_raw/nf-ton-iot-v3/NF-ToN-IoT-v3.csv   # ~30 min, once
python 03_find_hacked_devices/train_edge_aware_gnn.py                                  # ~2 h on CPU (run seeds in parallel with --seeds 0 1 / --seeds 2 3)
python 03_find_hacked_devices/train_edge_aware_gnn.py --log-features --class-weight-power 0 --no-loao --tag zd60_log
python 03_find_hacked_devices/train_edge_aware_gnn.py --models edge --protocol random --tag random
python 03_find_hacked_devices/threshold_baselines.py
```

## Fixing heterophily with a two-hop graph (`homophily_graphs.py`, `train_two_hop_gnn.py`, `xgb_two_hop.py`)

In the original graph an attacker's neighbours are its victims, so averaging over them hides it. Attackers of the
same campaign hit the same victims, so in the **two-hop graph** (two devices are linked when they share a neighbour;
neighbours with more than 200 links are skipped) they become neighbours of each other. The graphs are built without
labels; labels are only used to measure them (`results/homophily_graphs.csv`):

| Graph | Attacker neighbours of attackers | Attacker neighbours of normal devices | Attackers with an attacker neighbour | DDoS attackers |
|---|---|---|---|---|
| Original links | 18.6% | 31.8% | 40.8% | 0.1% |
| Two-hop (shared neighbour) | 21.5% | 9.1% | **95.4%** | **33.9%** |
| kNN on features (k = 10) | 26.2% | 1.9% | 90.9% | 10.2% |

Zero-day device detection, mean of 4 seeds, threshold 0.5 (`results/two_hop_gnn_zd60.csv`, `results/xgb_two_hop_zd60.csv`):

| Model | MCC | Precision | Recall | False alarms |
|---|---|---|---|---|
| Edge-aware GNN (log features, unweighted loss) | 0.692 ± 0.053 | 73.5% | 66.0% | 0.35% |
| Edge-aware GNN + two-hop channel | 0.713 ± 0.062 | 78.4% | 66.2% | 0.30% |
| MLP, no graph | 0.718 ± 0.023 | 90.6% | 57.3% | 0.08% |
| XGBoost, no graph | 0.726 ± 0.032 | 82.3% | 64.7% | 0.20% |
| **XGBoost + two-hop features** | **0.791 ± 0.007** | 91.6% | 68.8% | 0.09% |

- The two-hop graph carries information the device's own features do not: XGBoost improves in every seed (0.784-0.799), the best zero-day result so far.
- The GNN gains less (0.713, on par with the MLP) and varies between seeds (0.622-0.756). A kNN feature graph gave 0.661 in seed 0 and was not run further.

```bash
python 03_find_hacked_devices/homophily_graphs.py
python 03_find_hacked_devices/train_two_hop_gnn.py --variants 2hop --out two_hop_gnn_zd60.csv   # ~20 min per seed on CPU
python 03_find_hacked_devices/xgb_two_hop.py
```

## Research workflow

**Question.** Can the system identify compromised devices during later traffic, including attack types not represented in training?

**Method.** Train GCN, GAT, GraphSAGE and classical baselines on the device graphs from Stage 2. Compare the real graph with rewired and random graphs, then evaluate entropy features, separated-neighbour aggregation, and hybrid combinations.

**Evaluation protocol.** The zero-day split is time-ordered; report MCC alongside recall and false-alarm rate because compromised devices are rare. Cross-network transfer is evaluated separately in Stage 8.

**Key interpretation.** The results documented below show that graph structure helps on known attacks but does not consistently help for zero-day detection within the same network. Entropy features improve XGBoost's zero-day MCC from 0.733 to 0.848 in the reported experiment. Hybrid results must be interpreted by scenario rather than assuming one model wins everywhere.

**Artifacts.** Current training scripts write CSVs to the shared `results/` directory and plots to `figures/`. These output paths are retained to avoid code changes; experiment-specific files are identified in the tables below.


## Methodology hand-off

- **Input:** device graphs and features from [real-data preparation](../02_real_data/README.md).
- **Processing:** establish baselines → run the temporal zero-day evaluation → compare graph and non-graph models → test ablations and hybrid models.
- **Evidence:** report MCC together with recall and false-positive rate; accuracy alone is insufficient for imbalanced attack labels.
- **Interpretation:** keep zero-day performance separate from generalization to a new network; these answer different research questions.
- **Next:** [Step 4 — Connection classification](../04_classify_connections/README.md), then [cross-dataset evaluation](../08_cross_dataset/README.md).

Existing scripts and output paths are unchanged.