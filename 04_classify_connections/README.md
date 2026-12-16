# Step 4 - Classifying single connections (edge classification)

Here every connection (flow) is classified as normal or attack, using the two devices at its ends.

| File | What it does | Output |
|---|---|---|
| `train_connection_models.py` | Trains GraphSAGE, GCN and GAT (E-GraphSAGE style) and the baselines; known and zero-day tests | `results/nf_ton_iot_v3_results_*.csv` |

**Where to look:** the model is `class EdgeGNN`; training with class weights, weight decay and early stopping is `train_neural`.

**Result (zero-day):** GCN finds 90.6% of the attack connections, Random Forest 79.3%.

This step takes several hours (6 runs); the exact commands are in [`scripts/run_all.ps1`](../scripts/run_all.ps1).

## Research workflow

**Question.** Can the detector classify each individual flow, rather than assigning one label to a device snapshot?

**Method.** Train edge/connection models and classical baselines using the connection features and endpoint information. Evaluate on the existing known-attack and time-ordered zero-day protocols.

**Metrics.** Compare attack recall and MCC with false-alarm behaviour; high recall alone does not establish that a model is reliable.

**Artifacts.** The current training script writes result tables to the shared `results/` directory. Its code and output paths are unchanged.


## Methodology hand-off

- **Input:** traffic/graph features and connection-level labels from the prepared dataset.
- **Processing:** train and evaluate connection classifiers separately from device-level detection.
- **Evidence:** use connection-level metrics and the result files referenced in this directory's existing documentation.
- **Interpretation:** connection classification predicts whether an individual connection is malicious; device detection predicts whether a device is compromised. Do not combine their scores as if they were the same task.
- **Next:** [Cross-dataset evaluation](../08_cross_dataset/README.md) tests transfer to a different network.

Existing scripts and output paths are unchanged.