# Connection-classification results

The connection model currently writes result tables into the repository-level results/ directory. See the [stage README](../README.md) and [run script](../../scripts/run_all.ps1) for the task and run sequence. Paths remain unchanged to avoid editing the training code or tests.

## Artifact location

This stage folder includes stage-local copies of relevant outputs from the repository-level `results/` directory (and, where applicable, `figures/`). The repository-level files remain the canonical outputs for compatibility with existing scripts. If experiments are rerun, compare these copies with the current shared outputs before relying on them.
