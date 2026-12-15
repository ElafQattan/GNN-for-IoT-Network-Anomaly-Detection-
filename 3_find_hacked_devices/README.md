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
