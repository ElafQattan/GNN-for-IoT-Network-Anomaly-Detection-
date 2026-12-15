# 1. Synthetic network

The course task: a small network we built ourselves, where we know exactly which devices are hacked.

**Leads to:** [2. Real data](../02_real_data/).

## The question

Does a GNN find hacked devices better than models that ignore the links between devices?

## What we did and why

- **Built a network** (`build_network.py`, NetworkX): 100 devices, 200 links, and 15 hacked devices.
  - The hacked devices are linked more to each other.
  - Their own features look almost normal.
  - So the clue is in the links. This is the case a GNN is made for, and a model that sees one device at a time should miss it.
- **Two GNNs:**
  - **GCN** averages the neighbours.
  - **GAT** learns how much each neighbour matters.
- **Baselines:** Random Forest and SVM on the same features, plus **GAT with the links removed**. The last one shows whether the links themselves help.
- **Fair testing:**
  - 5-fold cross-validation, repeated 5 times (25 folds).
  - Folds are stratified, so each one has hacked devices.
- **Against overfitting:**
  - The first version trained for a fixed 150 epochs and overfitted: GAT training loss 0.098 vs validation loss 0.339.
  - Now 20% of every training fold is held out. Training stops when the loss on it has not improved for 20 epochs, then the model is retrained on the whole training fold for that many epochs.
  - The test fold is never used for these choices.

<p align="center"><img src="../figures/synthetic_network.png" width="420"></p>

## Results

MCC, mean of 25 folds:

| Model | MCC | Hacked devices found | Accuracy |
|---|---|---|---|
| GAT | **0.812** | 92% | 94.0% |
| GCN | 0.769 | 85% | 93.4% |
| SVM | 0.162 | 43% | 71.8% |
| Random Forest | 0.030 | 5% | 83.0% |
| GAT without the links | 0.207 | 60% | 65.2% |

<p align="center"><img src="../figures/synthetic_curves.png" width="700"></p>

- **The GNNs pass the 90% accuracy target**, and they are the only models that find the hacked devices.
- **Random Forest has 83% accuracy but finds only 5% of the hacked devices.** Accuracy can look good while the model misses almost every attacker, so from here on we compare by **MCC**.
- **Overfitting is fixed:** at the kept epoch the losses are close.
  - GAT: 0.111 training vs 0.182 validation, epoch 48 on average.
  - GCN: 0.100 vs 0.169, epoch 95.
  - The fixed-150-epoch results stay in `results/synthetic_results_fixed150.csv` (GAT MCC 0.829); the difference is within the spread between folds.

## Conclusion → next stage

- **The links are what helps:** without them GAT falls from 0.812 to 0.207.
- But this network was built so that the links matter.
- **Next:** does the same hold on **real traffic**, where nobody decided that hacked devices are linked?

## Files

| File | What it does | Output |
|---|---|---|
| `build_network.py` | Builds the network | `data/synthetic/*.npy` |
| `models.py` | GCN, GAT, and training with early stopping (`train_gnn_early_stop`) | - |
| `train_and_compare.py` | GCN and GAT against Random Forest and SVM, 5 × 5-fold cross-validation | `results/synthetic_results.csv`, `synthetic_curves.csv`, `synthetic_predictions.csv` |
| `synthetic_figures.py` | Network, training curves, confusion matrices | `figures/synthetic_*.png` |

## Run

```bash
python 01_synthetic_network/build_network.py
python 01_synthetic_network/train_and_compare.py      # about 2 minutes
python 01_synthetic_network/synthetic_figures.py
```
