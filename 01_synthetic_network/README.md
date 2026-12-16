# Step 1 - The synthetic network (the course task)

A small network we built ourselves, where we know which devices are hacked. It answers one question: **does a GNN find hacked devices better than models that ignore the links?**

| File | What it does | Output |
|---|---|---|
| `build_network.py` | Builds 100 devices and 200 links with NetworkX; 15 devices are hacked and linked more to each other | `data/synthetic/*.npy` |
| `models.py` | The two GNNs (GCN, GAT), fixed-epoch training and training with early stopping | - |
| `train_and_compare.py` | GCN and GAT (with early stopping) against Random Forest and SVM, 5-fold cross-validation x 5 | `results/synthetic_results.csv`, `synthetic_curves.csv`, `synthetic_predictions.csv` |
| `synthetic_figures.py` | The network, the training curves and the confusion matrices | `figures/synthetic_*.png` |

**Result (MCC, mean of 25 folds):**

| Model | MCC | Recall | Accuracy |
|---|---|---|---|
| GAT | 0.812 | 92% | 94.0% |
| GCN | 0.769 | 85% | 93.4% |
| SVM | 0.162 | 43% | 71.8% |
| Random Forest | 0.030 | 5% | 83.0% |
| GAT without the links | 0.207 | 60% | 65.2% |

Without the links GAT falls to MCC 0.207, so the links are what helps.

**Overfitting fix.** The first version trained a fixed 150 epochs. At epoch 150 GAT had a training loss of 0.098 and a validation loss of 0.339: it was overfitting. Now 20% of every training fold is held out:
- Training stops when the loss on these held-out devices has not improved for 20 epochs.
- The model is then retrained on the whole training fold for that many epochs.
- The test fold is never used for any of these choices.

At the kept epoch the losses are close: GAT 0.111 vs 0.182 (epoch 48 on average), GCN 0.100 vs 0.169 (epoch 95). The old results stay in `results/synthetic_results_fixed150.csv` (GAT MCC 0.829). The difference is well within the spread between folds.

```bash
python 01_synthetic_network/build_network.py
python 01_synthetic_network/train_and_compare.py      # about 2 minutes
python 01_synthetic_network/synthetic_figures.py
```

## Research workflow

**Purpose.** Validate the graph-learning idea in a controlled network where the compromised devices are known.

**Method.** Generate a synthetic graph, train graph models and non-graph baselines, and compare them using cross-validation. The held-out test fold is not used to choose the stopping epoch.

**Evaluation.** Matthews correlation coefficient (MCC), recall, and accuracy are reported together; the link-removal comparison checks whether the graph structure contributes useful information.

**Stage outputs.** The scripts currently write to the shared `data/synthetic/`, `results/`, and `figures/` locations. These paths are intentionally unchanged to avoid breaking existing runs. The relevant result files are listed above.


## Methodology hand-off

This is the controlled validation stage; it is not the final claim about real-world detection.

- **Input:** a generated graph with known compromised-device labels.
- **Processing:** graph construction → GCN/GAT training → non-graph baselines → held-out evaluation.
- **Evidence to inspect:** `results/synthetic_results.csv`, `results/synthetic_curves.csv`, and `figures/synthetic_*.png`.
- **Interpretation:** the link-removal ablation tests whether graph structure helps in this synthetic setting. Do not generalize this result to real traffic without the next stages.
- **Next:** [Step 2 — Real-world data preparation](../02_real_data/README.md), where data quality, temporal leakage, and entropy features are examined.

The scripts and their output paths remain in their existing locations; this documentation change does not alter code or test files.

## Artifact location

This stage folder includes stage-local copies of relevant outputs from the repository-level `results/` directory (and, where applicable, `figures/`). The repository-level files remain the canonical outputs for compatibility with existing scripts. If experiments are rerun, compare these copies with the current shared outputs before relying on them.
