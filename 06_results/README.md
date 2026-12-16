# Step 6 - Results and figures

These scripts only read `results/`, so they run in seconds without the dataset.

| File | What it does | Output |
|---|---|---|
| `collect_results.py` | Puts all runs together | `results/*_final.csv` |
| `confidence.py` | 95% confidence intervals over the 4 seeds; how sure each model is | `results/mcc_ci.csv`, `confidence_summary.csv` |
| `main_figures.py` | The main result figures | `figures/fig_*.png` |
| `zero_day_figures.py` | The zero-day figures: summary, why the graph fails, entropy, new network, per attack type, hybrid | `figures/zd_*.png` |
| `extra_figures.py` | Seed spread, model size and gateway speed | `figures/mcc_spread.png`, ... |

## How to read the results

This stage consolidates outputs from the earlier experiments; it is not a separate training method. Start with `collect_results.py`, then use `confidence.py` for uncertainty across seeds, and the figure scripts for visual comparisons.

**Reporting rule.** Interpret metrics in the context of the split and task: node detection, connection classification, zero-day detection, and cross-dataset transfer are different evaluation settings and should not be compared as if they were the same test.

The generated CSVs and figures continue to use the existing shared `results/` and `figures/` paths. They are not moved in this documentation-only pass.


## Methodology role

This directory is the synthesis and reporting stage, not a replacement for the per-experiment evidence.

- Trace each headline result back to the experiment stage that produced it.
- Keep device-level and connection-level metrics separate.
- Report MCC and class-sensitive measures alongside accuracy, and state the split/dataset for each result.
- Treat the top-level `results/` files as shared outputs; their locations are retained so existing scripts continue to work.

**Research sequence:** begin with the [synthetic baseline](../01_synthetic_network/README.md), follow the real-data and detection stages, compare transfer in [cross-dataset evaluation](../08_cross_dataset/README.md), then review [optimization](../05_model_optimization/README.md) and [deployment](../10_arm_cortex/README.md).

## Artifact location

This stage folder includes stage-local copies of relevant outputs from the repository-level `results/` directory (and, where applicable, `figures/`). The repository-level files remain the canonical outputs for compatibility with existing scripts. If experiments are rerun, compare these copies with the current shared outputs before relying on them.
