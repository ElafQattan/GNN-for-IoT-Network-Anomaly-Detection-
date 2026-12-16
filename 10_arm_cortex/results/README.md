# ARM board verification outputs

Board output and timing files are currently stored in the repository-level results/ directory. The firmware checks compare device decisions against the PyTorch reference; timing covers GNN inference on pre-built graphs, not raw-flow graph construction. See the [stage README](../README.md) for board setup and interpretation.

## Artifact location

This stage folder includes stage-local copies of relevant outputs from the repository-level `results/` directory (and, where applicable, `figures/`). The repository-level files remain the canonical outputs for compatibility with existing scripts. If experiments are rerun, compare these copies with the current shared outputs before relying on them.
