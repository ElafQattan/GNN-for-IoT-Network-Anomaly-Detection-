# 4 · Compromised-device detection (node classification, the main zero-day work)

The course task on real traffic: for every device in every window, is it hacked? Tested three ways: known attacks (random split), **zero-day** attacks (later attack types, never seen in training) and **a new network** (train on NF-ToN-IoT-v3, test on NF-BoT-IoT-v3). The definitions are under [Method](#method).

- [Method: tests, models, MCC](#method)
- [Does the graph help?](#does-the-graph-help-graph_ablationpy-4-seeds-mcc)
- [Fixing zero-day: entropy features](#fixing-zero-day-entropy-features-and-a-heterophily-aware-gnn)
- [Hybrid: XGBoost + GraphSAGE / MLP](#hybrid-xgboost--graphsage-hybrid_modelpy-4-seeds-mcc)
- [A network the model has never seen](#a-network-the-model-has-never-seen)
- [Edge-aware GNN and threshold selection](#edge-aware-gnn-and-threshold-selection-train_edge_aware_gnnpy-4-seeds-zero-day-mcc)
- [Attack types and anomaly detection](#attack-types-and-anomaly-detection-multiclass_and_anomalypy-4-seeds)
- [results/ and figures/](#results-and-figures)

| File | What it does |
|---|---|
| `train_device_models.py` | Trains GCN, GAT, GraphSAGE and 4 baselines; tests on known attacks and on zero-day attacks |
| `training_curves.py` | Loss and MCC after every epoch, and the epoch early stopping keeps |
| `graph_ablation.py` | Does the graph itself help? GNNs on the real, a rewired and a random graph, against LR, Decision Tree, RF, **XGBoost**, XGBoost + neighbour mean and MLP |
| `hybrid_model.py` | XGBoost combined with GraphSAGE or the MLP (mean, max, stacking) |
| `cross_dataset_devices.py` | Train on NF-ToN-IoT-v3, test on NF-BoT-IoT-v3 |
| `train_edge_aware_gnn.py` | Edge-aware GNN (connection features on every message) against SepGNN, GraphSAGE, MLP and the trees, with three thresholds (0.5, validation, leave-one-attack-type-out) |
| `threshold_baselines.py` | The same three thresholds for logistic regression, Random Forest and XGBoost |
| `multiclass_and_anomaly.py` | Naming the attack type (multi-class) and anomaly detection trained on normal devices only |

**Where to look in `train_device_models.py`:**
- the three GNNs: `class GNN`
- the zero-day split (train on the first 60% of the time): `window_parts`
- class weights and overfitting (weight decay, dropout, early stopping): `train_gnn`
- MCC and false alarms: `metrics`

## Method

### The three tests

*Code: `window_parts` in `train_device_models.py`, used by every device-level script.*

| Test | Training | Testing | What it measures |
|---|---|---|---|
| **Known attacks** (`known`) | random 60% of the windows (20% validation) | the other 20% | the usual benchmark; optimistic, because 85% of the flows repeat |
| **Zero-day** (`zd60`) | windows that start in the first 60% of the traffic in time (25% of them for validation) | windows that start at 60% or later | new attack types, later in time |
| **New network** (`ton->bot`) | NF-ToN-IoT-v3 (zero-day training windows) | all of NF-BoT-IoT-v3 | other testbed, other devices, other attackers |

**Zero-day definition used for scoring.** In the zero-day test only normal devices and devices that send an attack type **absent from the training attackers** are scored (`--unseen-only`). Attack-sending devices of a type seen in training stay in the graph (they are real neighbours) but are not counted. `window_parts` asserts that the test starts at 60% or later, so test traffic never overlaps training traffic.

**Caveat found by the leakage audit.** 95.7% of the zero-day test attackers have an IP address that also attacked in training: "zero-day" here means *new attack types from known attacker machines*. This is why the new-network test exists.

### Models

*Code: `class GNN` in `train_device_models.py`; baselines in `graph_ablation.py`.*

All neural models have 2 layers with 64 hidden units, dropout 0.3, Adam (learning rate 0.005, L2 weight decay 5e-4), class weights $w_c = N / (2 N_c)$ because attackers are rare, and early stopping on the validation windows. Features are standardised with the mean and standard deviation of the training devices only.

**GraphSAGE** (mean aggregation, the model used at the edge). For device $v$ with neighbours $\mathcal{N}(v)$:

$$h_v^{(1)} = \mathrm{ReLU}\Big(W_1^{(1)} x_v + W_2^{(1)} \tfrac{1}{|\mathcal{N}(v)|} \textstyle\sum_{u \in \mathcal{N}(v)} x_u + b^{(1)}\Big)$$

$$z_v = W_1^{(2)} h_v^{(1)} + W_2^{(2)} \tfrac{1}{|\mathcal{N}(v)|} \textstyle\sum_{u \in \mathcal{N}(v)} h_u^{(1)} + b^{(2)}, \qquad P(\text{attack}) = \mathrm{softmax}(z_v)_1$$

With 92 inputs: $92 \cdot 64 \cdot 2 + 64 + 64 \cdot 2 \cdot 2 + 2 = 12{,}098$ parameters.

| Model | How it uses the graph |
|---|---|
| GCN | neighbours and the device averaged together, weighted by degree |
| GAT | learned attention weights over the neighbours (4 heads) |
| GraphSAGE | the device and the mean of its neighbours through separate weights |
| SepGNN | own features, 1-hop and 2-hop neighbours in separate channels, joined only at the end (H2GCN idea) |
| MLP | the same network without message passing |
| XGBoost + neighbour mean | XGBoost on the device's features next to the mean of its neighbours' features |
| Logistic regression, linear SVM, Decision Tree, Random Forest, XGBoost | no graph |

**Graph ablation.** Every GNN is also trained on a **rewired** graph (each device keeps its number of links, partners shuffled) and a **random** graph (same number of links between random devices). If the real graph is no better than these, the links carry no information beyond the features.

### Metric: MCC

Attackers are about 2.9% of the devices (1.4% of the scored zero-day test devices), so accuracy rewards calling everything normal: the Random Forest reaches 98.9% accuracy while finding 17% of the zero-day attackers. Every model is ranked by the **Matthews correlation coefficient** at threshold 0.5:

$$\mathrm{MCC} = \frac{TP \cdot TN - FP \cdot FN}{\sqrt{(TP+FP)(TP+FN)(TN+FP)(TN+FN)}}$$

It is 1 for perfect predictions, 0 for guessing, and uses all four cells of the confusion matrix. Recall (attackers found), false-alarm rate, precision, F1, PR-AUC, training and inference time are also saved. Real-traffic results are the mean of 4 seeds; [`6_evaluation_optimization/results/mcc_ci.csv`](../6_evaluation_optimization/results/mcc_ci.csv) gives 95% confidence intervals.

## Results

```bash
python 4_device_detection/train_device_models.py --protocols random --tag known
python 4_device_detection/train_device_models.py --protocols temporal --test-start 0.6 --unseen-only --tag zd60
python 4_device_detection/training_curves.py
```

<p align="center"><img src="figures/fig_timeline.png" width="420"></p>

**Result (zero-day, 92 features):**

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

<p align="center"><img src="figures/training_curves.png" width="760"></p>

The dot on each curve is the epoch that early stopping keeps (GraphSAGE: epoch 187). Training and validation loss stay close, so there is no overfitting.

## Does the graph help? (`graph_ablation.py`, 4 seeds, MCC)

The GNNs are trained three times:
- **real:** who talked to whom.
- **rewired:** every device keeps its number of links, but the partners are shuffled.
- **random:** the same number of links, between random devices.

<p align="center"><img src="figures/zd_graph_ablation.png" width="700"></p>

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

**Without the 7 shortcut candidates** found by `../2_data_preparation/check_leakage.py` (`--tag zd60_noshortcut`, both directions, 14 features), the zero-day results stay the same: XGBoost 0.729, GraphSAGE 0.461, MLP 0.479. So these features are not what the models rely on.

Accuracy is not used to compare models, because only about 1.4% of the zero-day test devices attack. The Random Forest reaches 98.9% accuracy while finding only 17% of the attackers. We rank by **MCC** and also report recall, false-alarm rate, PR-AUC, ROC-AUC, F1, the confusion counts, training time and inference time per device (all in the CSV).

```bash
python 4_device_detection/graph_ablation.py --tag zd60 --protocols random temporal --test-start 0.6 --unseen-only
```

## Fixing zero-day: entropy features and a heterophily-aware GNN

**Why the graph fails on zero-day** (`../2_data_preparation/check_heterophily.py`):

<p align="center"><img src="../2_data_preparation/figures/zd_heterophily.png" width="640"></p>

- 94% (training period) to 98% (test period) of an attacker's neighbours are normal victims. Averaging over neighbours dilutes the attacker's own signal.
- The share of links involving attackers falls from 55% to 15.5% between the periods.

We tried two fixes (4 seeds, MCC):
- **Entropy features** ([step 3](../3_entropy_features/README.md#method-shannon-entropy): formula, worked example, the 12 features; their result files are in [`3_entropy_features/results/`](../3_entropy_features/results/)).
- **SepGNN** (`GNN("sep")` in `train_device_models.py`): the device's own features, its 1-hop and its 2-hop neighbours go through separate channels and are only joined at the end (the H2GCN idea).

<p align="center"><img src="../3_entropy_features/figures/zd_entropy.png" width="600"></p>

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
python 4_device_detection/graph_ablation.py --tag zd60_entropy --protocols random temporal --test-start 0.6 --unseen-only \
       --gnns sage sep --null-graphs rewired --graphs data_raw/nf-ton-iot-v3/node_graphs_entropy.npz
```

## Hybrid: XGBoost + GraphSAGE (`hybrid_model.py`, 4 seeds, MCC)

XGBoost wins zero-day (0.848) and GraphSAGE wins the new network (0.659), so we tried combining them.
The combination rules were fixed before testing, and **mean** was declared the main rule. With $p_1, \dots, p_k$ the attack probabilities of the combined models:

| Rule | Combined probability |
|---|---|
| mean | $\frac{1}{k}\sum_m p_m$ |
| max | $\max_m p_m$ (flag a device if any model flags it) |
| stack | logistic regression (balanced class weights) on $\mathrm{logit}(p_m)$, fitted on ToN-IoT **validation** devices only |

Scenarios:
- **zeroday**: ToN-IoT, unseen attack types.
- **newnet**: train on ToN-IoT, test on all of BoT-IoT.

<p align="center"><img src="figures/zd_hybrid.png" width="860"></p>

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
python 4_device_detection/hybrid_model.py --seeds 4      # ~3 min, writes results/hybrid_model.csv
```

## A network the model has never seen

The leakage audit ([`2_data_preparation`](../2_data_preparation/)) showed that, inside NF-ToN-IoT-v3, 96% of the zero-day test attackers are machines that already attacked during training. Does the detector also work on **other devices and other attackers**?

**NF-BoT-IoT-v3** comes from a different testbed (the UNSW Bot-IoT lab) but the same NetFlow v3 pipeline: the same 46 flow features, and the same 92 device features after `build_device_graphs.py`. So a model trained on ToN-IoT can be tested on it **without any change or retraining**.

| | NF-ToN-IoT-v3 (training) | NF-BoT-IoT-v3 (test) |
|---|---|---|
| Flows | 27,520,260 | 16,933,808 |
| Normal flows | 61% | 0.3% |
| Attack types | 9 (DDoS, DoS, scanning, XSS, password, injection, backdoor, MITM, ransomware) | 4 (DDoS, DoS, reconnaissance, theft) |
| Device snapshots (50,000-flow windows) | 59,951 in 551 windows | 4,387 in 339 windows |
| Attacking devices | 2.9% | 36.5% |

`cross_dataset_devices.py` runs two settings: **ton->bot** (train on ToN-IoT, test on all of BoT-IoT) and **bot->bot** (train and test inside BoT-IoT, as a reference).

### Results (4 seeds, MCC ± std)

| Model | ton->bot (new network) | bot->bot (same network) |
|---|---|---|
| **MLP** | **0.605 ± 0.019** | 0.995 |
| **GraphSAGE** | **0.549 ± 0.033** | 0.985 |
| XGBoost | 0.394 ± 0.135 | 0.993 |
| XGBoost + neighbour mean | 0.369 ± 0.059 | 0.994 |
| Logistic regression | 0.330 ± 0.209 | 0.993 |
| GAT | 0.312 ± 0.074 | 0.905 |
| GCN | 0.271 ± 0.032 | 0.805 |
| Decision Tree | 0.251 ± 0.228 | 0.977 |
| Random Forest | 0.150 ± 0.005 | 0.993 |

Recall per BoT-IoT attack type (ton->bot, mean over seeds):

| Model | DDoS | DoS | Reconnaissance | Theft |
|---|---|---|---|---|
| MLP | 56% | 64% | 83% | 50% |
| GraphSAGE | 51% | 47% | 71% | 44% |
| XGBoost | 17% | 24% | 69% | 25% |
| Random Forest | 0% | 0.5% | 27% | 0% |

**What this shows:**
- **Inside one network every model looks excellent** (bot->bot: almost every model is above 0.97), so a single-dataset result says little.
- **On a new network the tree models fall apart.** The Random Forest finds 3.5% of the attackers, and XGBoost drops from 0.73 (zero-day on ToN-IoT) to 0.39. XGBoost still *ranks* devices well (PR-AUC 0.90), but the threshold it learned on ToN-IoT does not transfer.
- **The neural models transfer best:** MLP first, GraphSAGE second, with the lowest spread between seeds. GCN and GAT transfer badly.
- Together with the zero-day results above, this means:
  - XGBoost is the best choice when test traffic looks like the training network.
  - MLP or GraphSAGE are the safer choice for an unseen network.

```bash
python 2_data_preparation/prepare_dataset.py path/to/NF-BoT-IoT-v3.zip data_raw/nf-bot-iot-v3/nf_bot_iot_v3_cache.npz
python 2_data_preparation/build_device_graphs.py --cache data_raw/nf-bot-iot-v3/nf_bot_iot_v3_cache.npz --out data_raw/nf-bot-iot-v3/node_graphs.npz
python 4_device_detection/cross_dataset_devices.py          # about 15 minutes
```
How to download NF-BoT-IoT-v3: [`2_data_preparation`](../2_data_preparation/README.md#getting-the-datasets).
- **Not tested here:** connection-level models ([step 5](../5_connection_classification/)) across datasets.

### With entropy features (`--tag _entropy`, 4 seeds, MCC on the new network)

<p align="center"><img src="figures/zd_cross_dataset.png" width="640"></p>
<p align="center"><img src="figures/zd_per_attack.png" width="600"></p>

| Model | 92 features | + entropy |
|---|---|---|
| **GraphSAGE** | 0.549 | **0.659 ± 0.099** |
| MLP | 0.605 | 0.630 ± 0.075 |
| SepGNN | 0.502 | 0.574 ± 0.094 |
| GCN | 0.271 | 0.529 ± 0.014 (+0.26, p < 0.001) |
| GAT | 0.312 | 0.377 |
| XGBoost | 0.394 | 0.461 ± 0.025 |
| XGBoost + neighbour mean | 0.369 | 0.371 |
| Logistic regression | 0.330 | 0.163 |
| Random Forest | 0.150 | 0.152 |
| Decision Tree | 0.251 | 0.069 |

- With entropy, GraphSAGE has the highest mean on the unseen network. The difference from MLP is not significant (p = 0.72).
- Entropy helps the graph models most here: GCN gains +0.26 and GraphSAGE +0.11 (p = 0.07).
- The tree models still do not transfer, and the Decision Tree and logistic regression get worse with entropy.

```bash
python 4_device_detection/cross_dataset_devices.py --tag _entropy --ton data_raw/nf-ton-iot-v3/node_graphs_entropy.npz \
       --bot data_raw/nf-bot-iot-v3/node_graphs_entropy.npz
```

## Edge-aware GNN and threshold selection (`train_edge_aware_gnn.py`, 4 seeds, zero-day MCC)

Two changes aimed at the weak zero-day results of the GNNs (92 device features, no entropy):

1. **Edge-aware GNN.** Every message from a neighbour also carries the features of the connection itself
   ([`2_data_preparation/build_edge_features.py`](../2_data_preparation/build_edge_features.py)), aggregated with mean and max, plus a separate own-feature channel.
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
plain cross-entropy (no class weights) fix this, with no threshold tuning ([`results/edge_aware_gnn_zd60_log.csv`](results/edge_aware_gnn_zd60_log.csv)):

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
python 2_data_preparation/build_edge_features.py data_raw/nf-ton-iot-v3/NF-ToN-IoT-v3.csv   # ~30 min, once
python 4_device_detection/train_edge_aware_gnn.py                                  # ~2 h on CPU (run seeds in parallel with --seeds 0 1 / --seeds 2 3)
python 4_device_detection/train_edge_aware_gnn.py --log-features --class-weight-power 0 --no-loao --tag zd60_log
python 4_device_detection/train_edge_aware_gnn.py --models edge --protocol random --tag random
python 4_device_detection/threshold_baselines.py
```

## Attack types and anomaly detection (`multiclass_and_anomaly.py`, 4 seeds)

Two other ways to frame the task, on the 92 device features.

**Multi-class.** The model names the attack type (normal + 9 types) instead of only normal / attack. On known attacks it is scored per type. On zero-day it can only answer with types it has seen, so a device counts as flagged when it gets *any* attack type, scored on normal and unseen-type devices.

| Model | Known: type accuracy | Known: macro-F1 | Known: MCC (attack or not) | Zero-day MCC | Zero-day recall | Zero-day false alarms |
|---|---|---|---|---|---|---|
| XGBoost | 99.5% | 0.900 | 0.916 | **0.634** | 49.5% | 0.1% |
| GraphSAGE | 89.6% | 0.393 | 0.444 | 0.329 | 74.4% | 9.9% |
| MLP | 86.8% | 0.339 | 0.394 | 0.386 | 75.5% | 5.4% |

The multi-class XGBoost is below the binary one on zero-day (0.634 vs 0.733), and the neural models flag too many normal devices.

**Anomaly detection.** Trained on normal devices only, so no attack type is needed at all. The threshold is the 99th percentile of the score of the normal *validation* devices (about 1% false alarms expected); the test is never used to choose it.

| Model | Zero-day MCC | Recall | False alarms | ROC-AUC | PR-AUC |
|---|---|---|---|---|---|
| Autoencoder (92 → 32 → 8 → 32 → 92, reconstruction error) | 0.169 | 36.7% | 4.7% | 0.913 | 0.103 |
| Isolation Forest | 0.057 | 11.1% | 2.4% | 0.952 | 0.123 |

Both rank attackers above most normal devices (ROC-AUC above 0.9), but at the chosen threshold they find few attackers, and with about 1.4% attackers among the scored devices, 2-5% false alarms swamp the alerts. The supervised models above are far better here.

```bash
python 4_device_detection/multiclass_and_anomaly.py
```

## results/ and figures/

Training logs are in [`results/logs/`](results/logs/). Naming: `known` = random split, `zd60` = zero-day test (train on the first 60% of the time, score only unseen attack types), `_final` = known + zero-day merged by `6_evaluation_optimization/collect_results.py`. Runs with the entropy features are saved in [`3_entropy_features/results/`](../3_entropy_features/results/).

| File | Made by | What is in it |
|---|---|---|
| `results/node_classification_{known,zd60,final}.csv` | `train_device_models.py` | Metrics per model and seed |
| `results/node_per_class_{known,zd60,final}.csv` | `train_device_models.py` | Share of attackers found per attack type |
| `results/node_scores_{known,zd60,final}.csv.gz` | `train_device_models.py` | Attack probability of every test device |
| `results/training_curves.csv`, `figures/training_curves.png` | `training_curves.py` | Loss and MCC per epoch |
| `results/graph_ablation_zd60.csv` (+ `_rewiring`) | `graph_ablation.py` | All models, known and zero-day, real / rewired / random graph; how many links rewiring kept |
| `results/graph_ablation_zd60_noshortcut.csv` | `graph_ablation.py --drop-features ...` | Zero-day without the 7 strongest single features |
| `results/graph_ablation_zd60_sep_base.csv` | `graph_ablation.py --gnns sage sep` | SepGNN on the 92 base features |
| [`results/hybrid_model.csv`](results/hybrid_model.csv) | `hybrid_model.py` | XGBoost + GraphSAGE / MLP, zero-day and new network |
| `results/cross_dataset_devices{,_sep_base}.csv` | `cross_dataset_devices.py` | ton->bot and bot->bot |
| `results/cross_dataset_devices_per_class{,_sep_base}.csv` | `cross_dataset_devices.py` | Share of attackers found per BoT-IoT attack type |
| `results/edge_aware_gnn_zd60.csv`, `_zd60_log.csv`, `_random.csv` | `train_edge_aware_gnn.py` | Edge-aware GNN and the other models with three thresholds; log features; known attacks |
| `results/threshold_baselines_zd60.csv` | `threshold_baselines.py` | Logistic regression, Random Forest, XGBoost with the three thresholds |
| `results/multiclass.csv`, `multiclass_per_type.csv` | `multiclass_and_anomaly.py` | Attack-type classification, overall and per type |
| `results/anomaly_detection.csv` | `multiclass_and_anomaly.py` | Isolation Forest and autoencoder |
| `figures/fig_timeline.png`, `fig_confusion.png`, `fig_mcc.png` | `6_evaluation_optimization/main_figures.py` | The zero-day split in time, confusion matrices, MCC known vs zero-day |
| `figures/zd_graph_ablation.png`, `zd_cross_dataset.png`, `zd_per_attack.png`, `zd_hybrid.png` | `6_evaluation_optimization/zero_day_figures.py` | Graph ablation, new network, per attack type, hybrid |

**Next:** [step 5, connection classification](../5_connection_classification/).
