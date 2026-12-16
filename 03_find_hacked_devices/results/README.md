# Compromised-device detection: result files

This stage's current scripts write CSVs to the repository-level results/ directory. Existing paths are retained to keep code and tests unchanged.

Relevant outputs include node_classification_*.csv, graph_ablation_*.csv, and hybrid_model.csv. Use the experiment tables in the [stage README](../README.md) to interpret the split, metric, model, and feature setting for each result.

## Artifact location

This stage folder includes stage-local copies of relevant outputs from the repository-level `results/` directory (and, where applicable, `figures/`). The repository-level files remain the canonical outputs for compatibility with existing scripts. If experiments are rerun, compare these copies with the current shared outputs before relying on them.
