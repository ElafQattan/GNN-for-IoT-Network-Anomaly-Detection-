# 5 · Connection classification (edge classification)

Here every connection (flow) is classified as normal or attack, using the two devices at its ends.

| File | What it does |
|---|---|
| `train_connection_models.py` | Trains GraphSAGE, GCN and GAT (E-GraphSAGE style) and the baselines (Random Forest, MLP, linear SVM, logistic regression); known and zero-day tests |

## Method

*Code: `class EdgeGNN` in `train_connection_models.py`.*

The flows are cut into windows of 50,000 in time order; in each window every IP address is a node and every flow $(u \to v)$ is an edge with its 44 features $f_{uv}$ (TTL removed). IP addresses have no features of their own, so:

1. Each flow is encoded by a 2-layer MLP: $e_{uv} = \mathrm{MLP}(f_{uv}) \in \mathbb{R}^{64}$.
2. A node starts as the mean embedding of the flows it sends and of the flows it receives: $h_v^{(0)} = \big[\mathrm{mean}_{u} e_{vu} \,\Vert\, \mathrm{mean}_{u} e_{uv}\big]$.
3. Two graph layers (GraphSAGE, GCN or GAT, everything else identical) give $h_v^{(2)}$.
4. The flow is classified from both ends and itself: $\hat y_{uv} = \mathrm{softmax}\big(\mathrm{MLP}([h_u^{(2)} \Vert h_v^{(2)} \Vert e_{uv}])\big)$.

The zero-day split is the same idea as in step 4: training and validation windows from the first 60% of the time (`--val-mode train_windows`), test from 60% on, scoring only normal flows and attack types never seen in training (`--unseen-only`). Class weights, weight decay and early stopping on the validation windows as in step 4; MCC is the main metric.

**Where to look:** the model is `class EdgeGNN`; training with class weights, weight decay and early stopping is `train_neural`.

```bash
python 5_connection_classification/train_connection_models.py --protocols temporal --val-mode train_windows \
       --test-start 0.6 --unseen-only --epochs 30 --patience 5 --drop-features MIN_TTL MAX_TTL --tag zd60
```
```
  training E-GNN (graph)...
    epoch 01 | train 0.4140 | val 0.3143 | 88s
    epoch 08 | train 0.1891 | val 0.2206 | 88s      # lowest validation loss: this model is kept
    epoch 13 | train 0.1449 | val 0.2491 | 89s      # 5 epochs without improvement: training stops
```
This takes several hours per run (6 runs); the exact commands are in [`scripts/run_all.ps1`](../scripts/run_all.ps1).

## Result (zero-day attack connections)

| Model | MCC | Attacks found | Alerts correct |
|---|---|---|---|
| GCN | 0.777 | 90.6% | 87.4% |
| GraphSAGE | 0.676 | 74.8% | 89.8% |
| GAT | 0.566 | 64.6% | 86.4% |
| Random Forest | 0.773 | 79.3% | 95.9% |
| Logistic regression | 0.685 | 81.0% | 86.3% |
| Linear SVM | 0.664 | 77.8% | 86.6% |
| MLP | 0.656 | 71.5% | 90.3% |

## results/

Training logs are in [`results/logs/`](results/logs/).

| File | Made by | What is in it |
|---|---|---|
| `results/nf_ton_iot_v3_results_<tag>.csv` | `train_connection_models.py --tag <tag>` | Metrics per model and seed. Known attacks: `no_ttl_random_long`, `real_linear`, `real_random_gat_gcn`; zero-day: `zd60`, `zd60_linear`, `zd60_gat_gcn` |
| `results/nf_ton_iot_v3_per_class_<tag>.csv` | same | Share of attack connections found per attack type |
| `results/nf_ton_iot_v3_results_final.csv`, `nf_ton_iot_v3_per_class_final.csv` | `6_evaluation_optimization/collect_results.py` | The six runs merged |

**Not tested:** connection-level models on the new network (NF-BoT-IoT-v3); the new-network test is device-level only ([step 4](../4_device_detection/README.md#a-network-the-model-has-never-seen)). The connection-level GCN and GAT use 2 seeds.

**Next:** [step 6, evaluation and optimization](../6_evaluation_optimization/).
