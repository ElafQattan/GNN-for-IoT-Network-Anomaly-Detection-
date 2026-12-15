# 4. Classify connections

Every single connection (flow) is labelled normal or attack, using the flow itself and the two devices at its ends.

**Comes from:** [3. Find hacked devices](../03_find_hacked_devices/) (3a): the device level works.
**Leads to:** [5. Model optimization](../05_model_optimization/): the connection model is the one made small for the gateway.

## The question

A device alert says *who* is hacked; a connection alert says *which traffic* to block. Can a GNN flag the single attack connections of zero-day attacks?

## What we did and why

- **Model (E-GraphSAGE style, `class EdgeGNN`):**
  1. An encoder turns every flow into a vector.
  2. Each device (IP) starts as the mean of its sent and received flows. Devices have no features of their own, so their traffic describes them.
  3. Two graph layers mix every device with its neighbours.
  4. A flow is classified from the flow itself plus its two end devices.
- **Same model, three graph layers:** GraphSAGE, GCN and GAT, with everything else identical. So the comparison is about the graph layer only.
- **Baselines on the flow alone:**
  - Random Forest, Logistic Regression, Linear SVM.
  - The same network without the graph (MLP), which shows what the graph adds.
  - A Random Forest with graph features added.
- **Same rules as stage 3:**
  - Zero-day time split (test from 60% of the traffic, unseen attack types only).
  - TTL removed, class weights, weight decay, dropout.
  - Early stopping on validation windows (stop after 5 epochs without improvement).

```
  training E-GNN (graph)...
    epoch 01 | train 0.4140 | val 0.3143 | 88s
    epoch 08 | train 0.1891 | val 0.2206 | 88s      # lowest validation loss: this model is kept
    epoch 13 | train 0.1449 | val 0.2491 | 89s      # 5 epochs without improvement: training stops
```

## Results

| Model | Known attacks: MCC | Zero-day: MCC | Zero-day: attacks found | Zero-day: alerts correct |
|---|---|---|---|---|
| GCN | 0.936 | **0.777** | **90.6%** | 87.4% |
| GraphSAGE (E-GraphSAGE) | 0.932 | 0.676 | 74.8% | 89.8% |
| GAT | 0.935 | 0.566 | 64.6% | 86.4% |
| Random Forest | 0.889 | 0.773 | 79.3% | **95.9%** |
| Random Forest + graph features | **0.957** | 0.729 | 74.4% | 95.6% |
| Logistic regression | 0.753 | 0.685 | 81.0% | 86.3% |
| Linear SVM | 0.757 | 0.664 | 77.8% | 86.6% |
| MLP (no graph) | 0.863 | 0.656 | 71.5% | 90.3% |

- **The graph helps at this level:** every GNN beats the same network without the graph, on known attacks (0.93 vs 0.86) and, for GCN and GraphSAGE, on zero-day.
- **GCN finds the most zero-day attack connections** (90.6%), with an MCC close to the Random Forest.
- **The Random Forest raises the fewest wrong alerts** (95.9% of its alerts are right).
- GCN and GAT use fewer seeds (1 on known attacks, 2 on zero-day): each run takes about 1.5 minutes per epoch on 27.5 million flows.

## Conclusion → next stage

- GNNs can flag single attack connections, and here the graph helps.
- But the model runs on a PC, and its best rival, the Random Forest, needs 85 MB.
- **Next:** can a GNN this good fit on an IoT gateway? (stage 5)

## Files

| File | What it does | Output |
|---|---|---|
| `train_connection_models.py` | E-GraphSAGE / GCN / GAT and the baselines; known and zero-day tests | `results/nf_ton_iot_v3_results_*.csv`, `..._per_class_*.csv` |

**Where to look:** the model is `class EdgeGNN`; training with class weights, weight decay and early stopping is in `train_neural`.

## Run

```bash
python 04_classify_connections/train_connection_models.py --protocols temporal --val-mode train_windows \
       --test-start 0.6 --unseen-only --epochs 30 --patience 5 --drop-features MIN_TTL MAX_TTL --tag zd60
```
The other runs (known attacks, GCN/GAT, linear models) are in [`scripts/run_all.ps1`](../scripts/run_all.ps1). This stage takes several hours.
