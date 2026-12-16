# Research figures

This folder holds the figures referenced by the root README and the experiment-stage READMEs. The plotting scripts remain beside their experiment code; the shared output location is kept unchanged so existing commands and relative paths continue to work.

## Figure generation

Run these commands from the repository root:

```bash
python 01_synthetic_network/synthetic_figures.py
python 03_find_hacked_devices/training_curves.py
python 06_results/main_figures.py
python 06_results/extra_figures.py
python 06_results/zero_day_figures.py
```

The scripts generate figures for the synthetic baseline, training behaviour, model comparisons, entropy features, cross-dataset results, edge deployment, and monitoring. For the meaning and interpretation of each figure, see the README of the corresponding experiment stage.

**Path compatibility:** figures are not moved into individual experiment folders because current documentation and scripts refer to this shared directory.