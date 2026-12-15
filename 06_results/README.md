# Step 6 - Results and figures

These scripts only read `results/`, so they run in seconds without the dataset.

| File | What it does | Output |
|---|---|---|
| `collect_results.py` | Puts all runs together | `results/*_final.csv` |
| `confidence.py` | 95% confidence intervals over the 4 seeds; how sure each model is | `results/mcc_ci.csv`, `confidence_summary.csv` |
| `main_figures.py` | The main result figures | `figures/fig_*.png` |
| `zero_day_figures.py` | The zero-day figures: summary, why the graph fails, entropy, new network, per attack type, hybrid | `figures/zd_*.png` |
| `extra_figures.py` | Seed spread, model size and gateway speed | `figures/mcc_spread.png`, ... |
