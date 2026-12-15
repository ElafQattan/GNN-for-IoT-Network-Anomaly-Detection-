# 3. Find hacked devices

For every device in every window: is it hacked? This is the main stage. We came back to it three times, and each time the reason came from a later stage.

**Comes from:** [2. Real data](../02_real_data/): device graphs, a time split and no TTL.
**Leads to:** [4. Classify connections](../04_classify_connections/) (3a), [8. New network](../08_cross_dataset/) (3b), and the final choice of model (3e).

| Part | Question | Answer |
|---|---|---|
| [3a](#3a-gnns-against-the-baselines) | Do GNNs find hacked devices in real traffic, also zero-day ones? | They find 62–70%, but an MLP without the graph does as well |
| [3b](#3b-does-the-graph-help) | Do the real links help, and how good is XGBoost? | Known attacks: yes. Zero-day: no, and XGBoost is far better (0.733) |
| [3c](#3c-why-the-graph-fails-on-zero-day) | Why does the graph not help on zero-day? | 98% of an attacker's neighbours are normal victims |
| [3d](#3d-the-fix-entropy-features) | What fixes it? | Entropy features: XGBoost 0.848 on zero-day |
| [3e](#3e-hybrid-combining-models) | Can one combined model win both tests? | No: combining helps on a new network, hurts on zero-day |

---

## 3a. GNNs against the baselines

**Why these choices:**
- **Three GNNs**, the three standard ways to combine neighbours:
  - GCN: a plain average.
  - GAT: learned weights per neighbour.
  - GraphSAGE: the device's own features kept apart from the neighbours' mean.
- **Baselines** that ignore the links: MLP, Logistic Regression, Linear SVM, Random Forest. The MLP is the key one: the same network as GraphSAGE, but without the graph.
- **Zero-day test:**
  - Train on the first 60% of the traffic (25% of it for validation), test on the last 40%.
  - Score only normal devices and devices sending **attack types never seen in training**.
  - The time split comes from stage 2 (85% repeated flows).
- **Class weights:** only about 3% of devices attack. Without weights a model can call everything normal and still look good.
- **Against overfitting:**
  - Weight decay (L2) and dropout.
  - Early stopping on the validation windows: the best epoch is kept, and training stops after 30 epochs without improvement (at most 300).
- **4 seeds** for every model, so a lucky run cannot decide a ranking.

![Zero-day timeline](../figures/fig_timeline.png)

**Results (zero-day, mean of 4 seeds):**

| Model | Accuracy | Hacked devices found | False alarms | MCC |
|---|---|---|---|---|
| GraphSAGE | 97.2% | 70% | 2.4% | 0.441 |
| GAT | 92.5% | 66% | 7.2% | 0.269 |
| GCN | 93.7% | 62% | 5.8% | 0.261 |
| MLP (no graph) | 97.7% | 70% | 1.9% | 0.478 |
| Random Forest | 98.9% | 17% | 0.0% | 0.372 |
| Linear SVM | 97.0% | 67% | 2.6% | 0.412 |
| Logistic regression | 97.1% | 70% | 2.6% | 0.427 |

![Training curves](../figures/training_curves.png)

- **Accuracy misleads:** the Random Forest has the highest accuracy (98.9%) but finds only 17% of the attackers. From here on, models are ranked by **MCC**, which is high only when a model finds the attackers *and* raises few false alarms.
- **No overfitting:** training and validation loss stay close. The dot marks the epoch early stopping keeps (GraphSAGE: 187).
- **GraphSAGE is the best GNN, but the MLP without a graph is as good.**

**Conclusion → next:**
- The device level works. So stage 4 goes finer: it classifies each single connection.
- But does the graph help at all? We came back to this question in 3b.

---

## 3b. Does the graph help?

**Why:**
- If a GNN is only as good as an MLP, the links may add nothing. To test this, every GNN is trained three times:
  - **real:** who talked to whom.
  - **rewired:** every device keeps its number of links, but the partners are shuffled. Only the "who" is destroyed.
  - **random:** the same number of links, between random devices.
- We also add **XGBoost**, the strongest model for tabular data, with and without the mean of the neighbours' features. A GNN should beat it before we call the graph useful.

![Real vs rewired vs random graph](../figures/zd_graph_ablation.png)

| Model | Known attacks (random split) | Zero-day |
|---|---|---|
| XGBoost + neighbour mean | **0.927** | **0.764** |
| XGBoost | 0.916 | 0.733 |
| Random Forest | 0.914 | 0.372 |
| Decision Tree | 0.855 | 0.522 |
| GraphSAGE, real / rewired / random graph | 0.809 / 0.766 / 0.733 | 0.441 / 0.445 / 0.512 |
| MLP (no graph) | 0.801 | 0.478 |
| Logistic regression | 0.774 | 0.427 |
| GCN, real / rewired / random | 0.622 / 0.509 / 0.589 | 0.261 / 0.255 / 0.385 |
| GAT, real / rewired / random | 0.627 / 0.509 / 0.672 | 0.269 / 0.197 / 0.423 |

- **Known attacks: the real links help.** Every GNN is better on the real graph than on the rewired one: GCN +0.11, GAT +0.12, GraphSAGE +0.04, all with p < 0.02 (paired t-test over 4 seeds).
- **Zero-day: they do not.** The real graph is no better than the rewired one, and worse than a random one.
- **XGBoost is clearly the best zero-day model** (0.733).
- **Not a shortcut:** without the 7 suspicious features found in stage 2 (14 with their incoming versions), the results stay the same: XGBoost 0.729, GraphSAGE 0.461, MLP 0.479.

**Conclusion → next:**
- On zero-day the graph does not help, and stage 2 showed that most test attackers are machines seen in training.
- Two questions follow:
  - Does any of this hold on a **different network**? (stage 8)
  - **Why** does the graph fail? (3c)

---

## 3c. Why the graph fails on zero-day

**Why we looked:** GNNs assume that neighbours look alike. We measured whether that is true for attackers (`02_real_data/check_heterophily.py`).

![Attackers' neighbours are normal](../figures/zd_heterophily.png)

- **93.8%** (training period) and **98.3%** (test period) of an attacker's neighbours are normal devices: its victims.
- Averaging over the neighbours therefore mixes the attacker's own signal with normal traffic. This is called **heterophily**.
- Links joining an attacker to a normal device fall from 55.4% of all links to 15.5% between the periods. So the link pattern learned in training does not exist in the test period.

**Conclusion → next:** the fix has to keep the device's **own** signal strong: better features (3d) or a GNN that does not mix the device with its neighbours (SepGNN, 3d).

---

## 3d. The fix: entropy features

**Why these two fixes:**
- **Entropy features** (`02_real_data/add_entropy_features.py`, 12 per device). An attack changes how a device spreads its traffic: a scan reaches many ports, a flood hits one target. Entropy measures this spread directly, whatever the byte counts of a given network.
- **SepGNN** (`GNN("sep")` in `train_device_models.py`):
  - The device's own features, its 1-hop and its 2-hop neighbours go through separate channels and are joined only at the end.
  - This is the H2GCN idea for heterophily: the neighbours can no longer drown the device's own signal.

![Entropy features, zero-day](../figures/zd_entropy.png)

| Model | Zero-day, 92 features | Zero-day, + entropy | Change (paired p) |
|---|---|---|---|
| XGBoost | 0.733 | **0.848** | +0.115 (p = 0.02) |
| Random Forest | 0.372 | 0.654 | +0.282 (p = 0.07) |
| MLP | 0.478 | 0.540 | +0.062 (p = 0.03) |
| SepGNN | 0.485 | 0.530 | +0.046 (p = 0.35) |
| GraphSAGE (real graph) | 0.441 | 0.458 | +0.016 (p = 0.25) |
| GraphSAGE (rewired graph) | - | 0.535 | |

- **Entropy fixes zero-day:** XGBoost with entropy is the best zero-day model (0.848; 78% of attackers found, 0.1% false alarms).
- **SepGNN is not significantly better than GraphSAGE** (0.485 vs 0.441 on 92 features, p = 0.17).
- **Inside one network, the real links still do not help:** the rewired graph is as good or better.
- **On the new network** (stage 8), entropy helps the GNNs most: GraphSAGE 0.549 → 0.659, GCN 0.271 → 0.529.

**Conclusion → next:** XGBoost wins zero-day (0.848) and GraphSAGE wins the new network (0.659). Can one combination win both? (3e)

---

## 3e. Hybrid: combining models

**Why it is done this way** (`hybrid_model.py`):
- XGBoost is combined with GraphSAGE, with the MLP, or with both.
- The combination rules were **fixed before testing**, so the best rule could not be chosen by looking at the test:
  - **mean:** average of the attack probabilities. Declared the main rule.
  - **max:** flag a device if any model flags it.
  - **stack:** logistic regression on the models' outputs, fitted on ToN-IoT validation devices only.
- Both tests are run with the same models:
  - **zeroday:** ToN-IoT, unseen attack types.
  - **newnet:** train on ToN-IoT, test on all of BoT-IoT.

![Hybrid results](../figures/zd_hybrid.png)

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

- **No combination wins both tests.** The main rule (mean) is worse than XGBoost alone on zero-day, and about equal to GraphSAGE on the new network.
- **On the new network, stacking is the best result** (XGBoost + MLP 0.828). BoT-IoT is never seen in training.
- **On zero-day, every combination hurts:** the weaker model adds false alarms.
- **GraphSAGE in the stack does not beat the MLP** (0.776 vs 0.828, with a large spread).

**Final conclusion:**
- Traffic like the training network: **XGBoost with entropy features**.
- A network never seen: **GraphSAGE or MLP with entropy**, or XGBoost + MLP stacked.
- The graph helps on known attacks and on a new network (with entropy). It does not help on new attack types inside the same network.

---

## Files

| File | What it does | Output |
|---|---|---|
| `train_device_models.py` | GCN, GAT, GraphSAGE, SepGNN and baselines; known and zero-day tests (3a) | `results/node_classification_*.csv` |
| `training_curves.py` | Loss and MCC per epoch, and the epoch early stopping keeps | `figures/training_curves.png` |
| `graph_ablation.py` | Real / rewired / random graph against LR, Decision Tree, RF, XGBoost, MLP (3b, 3d) | `results/graph_ablation_*.csv` |
| `hybrid_model.py` | XGBoost + GraphSAGE / MLP, three rules fixed in advance, both tests (3e) | `results/hybrid_model.csv` |

**Where to look in `train_device_models.py`:** the GNNs are in `class GNN`, the zero-day split in `window_parts`, class weights and overfitting control in `train_gnn`, MCC and false alarms in `metrics`.

## Run

```bash
python 03_find_hacked_devices/train_device_models.py --protocols random --tag known                                # 3a
python 03_find_hacked_devices/train_device_models.py --protocols temporal --test-start 0.6 --unseen-only --tag zd60
python 03_find_hacked_devices/training_curves.py
python 03_find_hacked_devices/graph_ablation.py --tag zd60 --protocols random temporal --test-start 0.6 --unseen-only  # 3b
python 03_find_hacked_devices/graph_ablation.py --tag zd60_entropy --protocols random temporal --test-start 0.6 --unseen-only \
       --gnns sage sep --null-graphs rewired --graphs data_raw/nf-ton-iot-v3/node_graphs_entropy.npz                    # 3d
python 03_find_hacked_devices/hybrid_model.py --seeds 4                                                                 # 3e, ~3 min
```
