# Step 1 - The synthetic network (the course task)

A small network we built ourselves, where we know which devices are hacked. It answers one question: **does a GNN find hacked devices better than models that ignore the links?**

| File | What it does | Output |
|---|---|---|
| `build_network.py` | Builds 100 devices and 200 links with NetworkX; 15 devices are hacked and linked more to each other | `data/synthetic/*.npy` |
| `models.py` | The two GNNs (GCN, GAT) and the training function | - |
| `train_and_compare.py` | GCN and GAT against Random Forest and SVM, 5-fold cross-validation x 5 | `results/synthetic_results.csv` |
| `synthetic_figures.py` | The network, the training curves and the confusion matrices | `figures/synthetic_*.png` |

**Result:** GAT 94.8% accuracy, GCN 93.6%, Random Forest 83.0%, SVM 71.8%. Without the links, GAT falls to 71.2%: the links are what helps.

```bash
python 1_synthetic_network/build_network.py
python 1_synthetic_network/train_and_compare.py      # about 1 minute
python 1_synthetic_network/synthetic_figures.py
```
