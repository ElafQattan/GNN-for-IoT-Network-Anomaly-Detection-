# 1 · Synthetic network generation

A small network we built ourselves, where we know which devices are hacked. It answers one question before any real traffic is used: **does a GNN find hacked devices better than models that ignore the links?**

- [Files](#files)
- [Method](#method)
- [How to run](#how-to-run)
- [Results](#results)
- [results/ and figures/](#results-and-figures)

## Files

| File | What it does |
|---|---|
| `build_network.py` | Builds 100 devices and 200 links with NetworkX; 15 devices are hacked and linked more to each other |
| `models.py` | The two GNNs (GCN, GAT), fixed-epoch training and training with early stopping |
| `train_and_compare.py` | GCN and GAT (with early stopping) against Random Forest and SVM, 5-fold cross-validation x 5 |
| `more_synthetic_models.py` | The models of the real-data steps (GraphSAGE, SepGNN, MLP, logistic regression, linear SVM, Decision Tree, XGBoost, XGBoost + neighbour mean) on the same folds |
| `synthetic_figures.py` | The network, the training curves and the confusion matrices |
| `data/` | The network itself: `node_features.npy`, `node_labels.npy`, `edge_list.npy` |

## Method

- **Network.** 100 devices, 200 links. The 15 hacked devices are linked more to each other than to normal devices, and their own features look almost normal, so the clue is in the links.
- **Protocol.** Stratified 5-fold cross-validation repeated 5 times (25 folds, `random_state=42`), the same folds for every model.
- **Early stopping.** 20% of each training fold is held out. Training stops when the loss on these devices has not improved for 20 epochs; the model is then retrained on the whole training fold for that many epochs. The test fold is never used for any choice.
- **Metric.** MCC (defined in [step 4](../4_device_detection/README.md#metric-mcc)), with recall and accuracy.
- **Link check.** GAT is also trained with the links removed. If it falls, the links are what helps.

## How to run

```bash
python 1_synthetic_network/build_network.py
python 1_synthetic_network/train_and_compare.py       # about 2 minutes
python 1_synthetic_network/more_synthetic_models.py
python 1_synthetic_network/synthetic_figures.py
```

## Results

<p align="center"><img src="figures/synthetic_network.png" width="420"></p>

**GCN and GAT against the classic baselines** (MCC, mean of 25 folds):

| Model | MCC | Recall | Accuracy |
|---|---|---|---|
| GAT | **0.812** | 92% | 94.0% |
| GCN | 0.769 | 85% | 93.4% |
| SVM | 0.162 | 43% | 71.8% |
| Random Forest | 0.030 | 5% | 83.0% |
| GAT without the links | 0.207 | 60% | 65.2% |

Without the links GAT falls to MCC 0.207, so the links are what helps. The GNNs pass the 90% accuracy target.

**The models of the real-data steps** (`more_synthetic_models.py`, same 25 folds):

| Model | MCC | Recall | Accuracy |
|---|---|---|---|
| GraphSAGE | 0.774 | 87% | 93.4% |
| SepGNN | 0.696 | 87% | 90.0% |
| XGBoost + neighbour mean | 0.472 | 52% | 87.0% |
| Logistic regression | 0.256 | 63% | 69.6% |
| Linear SVM | 0.225 | 60% | 68.2% |
| MLP | 0.159 | 55% | 63.2% |
| XGBoost | 0.120 | 21% | 79.6% |
| Decision Tree | 0.090 | 43% | 64.8% |

Every model that sees the links (the GNNs, and XGBoost with the neighbour mean) beats every model that does not.

<p align="center"><img src="figures/synthetic_curves.png" width="700"></p>

**Overfitting fix.** The first version trained a fixed 150 epochs. At epoch 150 GAT had a training loss of 0.098 and a validation loss of 0.339: it was overfitting. With early stopping the losses at the kept epoch are close: GAT 0.111 vs 0.182 (epoch 48 on average), GCN 0.100 vs 0.169 (epoch 95). The old results stay in `results/synthetic_results_fixed150.csv` (GAT MCC 0.829); the difference is well within the spread between folds.

## results/ and figures/

| File | Made by | What is in it |
|---|---|---|
| [`results/synthetic_results.csv`](results/synthetic_results.csv) | `train_and_compare.py` | Test metrics per fold and model |
| [`results/synthetic_results_more.csv`](results/synthetic_results_more.csv) | `more_synthetic_models.py` | The same for the real-data models |
| `results/synthetic_curves.csv` | `train_and_compare.py` | Training and validation loss per epoch |
| `results/synthetic_predictions.csv` | `train_and_compare.py` | Test prediction of every device |
| `results/synthetic_results_fixed150.csv` | the earlier version | Fixed 150 epochs, kept for comparison |
| `figures/synthetic_network.png` | `build_network.py` | The network |
| `figures/synthetic_curves.png`, `synthetic_confusion.png`, `synthetic_features.png`, `synthetic_message.png` | `synthetic_figures.py` | Training curves, confusion matrices, features, message passing |

**Next:** [step 2, real-world data preparation](../2_data_preparation/).
