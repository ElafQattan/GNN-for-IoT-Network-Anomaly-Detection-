# Step 6 - Results and figures

These scripts only read `results/`, so they run in seconds without the dataset.

| File | What it does | Output |
|---|---|---|
| `collect_results.py` | Puts all runs together | `results/*_final.csv` |
| `confidence.py` | 95% confidence intervals over the 4 seeds; how sure each model is | `results/mcc_ci.csv`, `confidence_summary.csv` |
| `paper_figures.py` | The figures of the paper | `figures/fig_*.png` |
| `extra_figures.py` | Seed spread, model size and gateway speed | `figures/mcc_spread.png`, ... |
