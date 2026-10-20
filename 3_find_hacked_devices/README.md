# Step 3 - Finding the hacked devices (node classification)

The course task on real traffic: for every device in every window, is it hacked?

| File | What it does | Output |
|---|---|---|
| `train_device_models.py` | Trains GCN, GAT, GraphSAGE and 4 baselines; tests on known attacks and on zero-day attacks | `results/node_classification_*.csv` |
| `training_curves.py` | Loss and MCC after every epoch, and the epoch early stopping keeps | `figures/training_curves.png` |

**Where to look in `train_device_models.py`:**
- the three GNNs: `class GNN`
- the zero-day split (train on the first 60% of the time): `window_parts`
- class weights and overfitting (weight decay, dropout, early stopping): `train_gnn`
- MCC and false alarms: `metrics`

**Result (zero-day):** GraphSAGE finds 70% of the hacked devices, Random Forest 17%.
