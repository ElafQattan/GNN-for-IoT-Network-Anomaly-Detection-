# Monitoring replay outputs

The monitoring detector writes alert logs to the repository-level results/ directory. The replay is based on recorded traffic, not a live production capture. See the [stage README](../README.md) for how to start the dashboard and interpret alert CSVs.

## Artifact location

This stage folder includes stage-local copies of relevant outputs from the repository-level `results/` directory (and, where applicable, `figures/`). The repository-level files remain the canonical outputs for compatibility with existing scripts. If experiments are rerun, compare these copies with the current shared outputs before relying on them.
