# Real-data preparation: audit outputs

The scripts in this stage currently write audit files to the repository-level results/ directory. This index keeps the stage's outputs discoverable without moving files or changing executable paths.

- data_audit.txt — missing-value and repeated-flow checks.
- ttl_shortcut.txt — TTL-only shortcut investigation.
- heterophily.csv — attacker-neighbour label distribution.
- leakage_audit.txt and leakage_audit.csv — temporal split and leakage checks.

See the [Stage 2 README](../README.md) for the script-to-output mapping and interpretation.

## Artifact location

This stage folder includes stage-local copies of relevant outputs from the repository-level `results/` directory (and, where applicable, `figures/`). The repository-level files remain the canonical outputs for compatibility with existing scripts. If experiments are rerun, compare these copies with the current shared outputs before relying on them.
