# Cross-dataset result files

The cross-dataset experiment currently writes CSVs to the repository-level results/ directory. Read the [stage README](../README.md) alongside result filenames to distinguish ToN-to-BoT transfer from within-dataset reference runs and entropy-feature variants. Existing output paths are preserved.

## Artifact location

This stage folder includes stage-local copies of relevant outputs from the repository-level `results/` directory (and, where applicable, `figures/`). The repository-level files remain the canonical outputs for compatibility with existing scripts. If experiments are rerun, compare these copies with the current shared outputs before relying on them.
