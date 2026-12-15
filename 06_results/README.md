# 6. Results and figures

Collects every run, measures how sure the numbers are, and draws all figures. These scripts only read `results/`, so they run in seconds without the dataset.

**Comes from:** stages 1–5, and later 3b–3e and 8.
**Leads to:** the audit of the zero-day result ([3b](../03_find_hacked_devices/#3b-does-the-graph-help)), because the intervals showed how close the models are.

## The question

With 4 seeds per model, which differences are real and which are noise?

## What we did and why

- **95% confidence intervals** over the 4 seeds for every model (`confidence.py`, t-distribution). A ranking is only trusted when the intervals do not overlap, or when a paired test across the seeds says so.
- **Calibration** (`confidence_summary.csv`): how sure each model is when it is right and when it is wrong. A gateway alert threshold only works if the probabilities mean something.
- **One script per group of figures**, all reading the saved CSV files, so every figure can be redrawn without training anything.

## Results

Zero-day, MCC with 95% interval (4 seeds, 92 features):

| Model | MCC | 95% interval |
|---|---|---|
| MLP | 0.478 | 0.435 – 0.521 |
| GraphSAGE | 0.441 | 0.359 – 0.524 |
| Logistic regression | 0.427 | 0.371 – 0.483 |
| Random Forest | 0.372 | **0.060 – 0.683** |
| GAT | 0.269 | 0.121 – 0.418 |
| GCN | 0.261 | 0.222 – 0.300 |

![MCC spread across seeds](../figures/mcc_spread.png)

- **MLP, GraphSAGE and Logistic regression overlap:** on zero-day, none of them is clearly better.
- **The Random Forest changes a lot from seed to seed** (0.06 to 0.68), so one run of it says little.
- **GCN and GAT are clearly below.**

## Conclusion → next stage

The GNN is not clearly better than an MLP on zero-day. That is a reason to audit the result instead of reporting it: do the links help at all, and is a stronger non-graph model (XGBoost) even better? → [3b](../03_find_hacked_devices/#3b-does-the-graph-help).

## Files

| File | What it does | Output |
|---|---|---|
| `collect_results.py` | Puts all runs together | `results/*_final.csv` |
| `confidence.py` | 95% confidence intervals; how sure each model is | `results/mcc_ci.csv`, `confidence_summary.csv` |
| `main_figures.py` | Overview, graph, timeline, MCC and confusion figures | `figures/fig_*.png` |
| `extra_figures.py` | Seed spread, model size and gateway speed | `figures/mcc_spread.png`, `edge_tradeoff.png`, `gateway_speed.png`, ... |
| `zero_day_figures.py` | Zero-day figures: summary, heterophily, graph ablation, entropy, new network, per attack type, hybrid | `figures/zd_*.png` |

## Run

```bash
python 06_results/collect_results.py
python 06_results/confidence.py
python 06_results/main_figures.py
python 06_results/extra_figures.py
python 06_results/zero_day_figures.py
```
