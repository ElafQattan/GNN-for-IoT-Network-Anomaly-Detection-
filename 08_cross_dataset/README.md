# Step 8: Cross-dataset test (a network the model has never seen)

The leakage audit in step 2 showed that, inside NF-ToN-IoT-v3, 96% of the zero-day test attackers are machines that already attacked during training. Does the detector also work on **other devices and other attackers**?

**NF-BoT-IoT-v3** comes from a different testbed (the UNSW Bot-IoT lab) but the same NetFlow v3 pipeline: the same 46 flow features, and the same 92 device features after `build_device_graphs.py`. So a model trained on ToN-IoT can be tested on it **without any change or retraining**.

| | NF-ToN-IoT-v3 (training) | NF-BoT-IoT-v3 (test) |
|---|---|---|
| Flows | 27,520,260 | 16,933,808 |
| Normal flows | 61% | 0.3% |
| Attack types | 9 (DDoS, DoS, scanning, XSS, password, injection, backdoor, MITM, ransomware) | 4 (DDoS, DoS, reconnaissance, theft) |
| Device snapshots (50,000-flow windows) | 59,951 in 551 windows | 4,387 in 339 windows |
| Attacking devices | 2.9% | 36.5% |

| File | What it does | Output |
|---|---|---|
| `cross_dataset_devices.py` | **ton->bot:** train on ToN-IoT, test on all of BoT-IoT. **bot->bot:** train and test inside BoT-IoT (reference) | `results/cross_dataset_devices.csv`, `..._per_class.csv` |

## Results (4 seeds, MCC ± std)

| Model | ton->bot (new network) | bot->bot (same network) |
|---|---|---|
| **MLP** | **0.605 ± 0.019** | 0.995 |
| **GraphSAGE** | **0.549 ± 0.033** | 0.985 |
| XGBoost | 0.394 ± 0.135 | 0.993 |
| XGBoost + neighbour mean | 0.369 ± 0.059 | 0.994 |
| Logistic regression | 0.330 ± 0.209 | 0.993 |
| GAT | 0.312 ± 0.074 | 0.905 |
| GCN | 0.271 ± 0.032 | 0.805 |
| Decision Tree | 0.251 ± 0.228 | 0.977 |
| Random Forest | 0.150 ± 0.005 | 0.993 |

Recall per BoT-IoT attack type (ton->bot, mean over seeds):

| Model | DDoS | DoS | Reconnaissance | Theft |
|---|---|---|---|---|
| MLP | 56% | 64% | 83% | 50% |
| GraphSAGE | 51% | 47% | 71% | 44% |
| XGBoost | 17% | 24% | 69% | 25% |
| Random Forest | 0% | 0.5% | 27% | 0% |

**What this shows:**
- **Inside one network every model looks excellent** (bot->bot: almost every model is above 0.97), so a single-dataset result says little.
- **On a new network the tree models fall apart.** The Random Forest finds 3.5% of the attackers, and XGBoost drops from 0.73 (zero-day on ToN-IoT) to 0.39. XGBoost still *ranks* devices well (PR-AUC 0.90), but the threshold it learned on ToN-IoT does not transfer.
- **The neural models transfer best:** MLP first, GraphSAGE second, with the lowest spread between seeds. GCN and GAT transfer badly.
- Together with step 3, this means:
  - XGBoost is the best choice when test traffic looks like the training network.
  - MLP or GraphSAGE are the safer choice for an unseen network.

```bash
python 02_real_data/prepare_dataset.py path/to/NF-BoT-IoT-v3.zip data_raw/nf-bot-iot-v3/nf_bot_iot_v3_cache.npz
python 02_real_data/build_device_graphs.py --cache data_raw/nf-bot-iot-v3/nf_bot_iot_v3_cache.npz --out data_raw/nf-bot-iot-v3/node_graphs.npz
python 08_cross_dataset/cross_dataset_devices.py          # about 15 minutes
```
Download: NF-BoT-IoT-v3 from the University of Queensland NetFlow datasets page (https://staff.itee.uq.edu.au/marius/NIDS_datasets/); see [`data/README.md`](../data/README.md).
- The CSV contains infinite bytes-per-second values for zero-length flows. `prepare_dataset.py` sets them to 0, like missing values; NF-ToN-IoT-v3 has none.
- **Not tested here:** connection-level (step 4) models across datasets.

## With entropy features (`--tag _entropy`, 4 seeds, MCC on the new network)

<p align="center"><img src="../figures/zd_cross_dataset.png" width="640"></p>
<p align="center"><img src="../figures/zd_per_attack.png" width="600"></p>

| Model | 92 features | + entropy |
|---|---|---|
| **GraphSAGE** | 0.549 | **0.659 ± 0.099** |
| MLP | 0.605 | 0.630 ± 0.075 |
| SepGNN | 0.502 | 0.574 ± 0.094 |
| GCN | 0.271 | 0.529 ± 0.014 (+0.26, p < 0.001) |
| XGBoost | 0.394 | 0.461 ± 0.025 |
| Random Forest | 0.150 | 0.152 |

- With entropy, GraphSAGE has the highest mean on the unseen network. The difference from MLP is not significant (p = 0.72).
- Entropy helps the graph models most here: GCN gains +0.26 and GraphSAGE +0.11 (p = 0.07).
- The tree models still do not transfer.

```bash
python 08_cross_dataset/cross_dataset_devices.py --tag _entropy --ton data_raw/nf-ton-iot-v3/node_graphs_entropy.npz \
       --bot data_raw/nf-bot-iot-v3/node_graphs_entropy.npz
```

## Research workflow

**Question.** Does a detector trained on NF-ToN-IoT-v3 generalize to devices and attack distributions in NF-BoT-IoT-v3?

**Method.** Prepare the second dataset with the same feature/graph pipeline, train only on the source network, and evaluate on the target network without retraining on target labels. The within-target experiment is a reference point, not the cross-dataset result.

**Interpretation.** Report MCC and attack-specific recall together. A high within-dataset score does not guarantee transfer to a different network; compare the tables below and the entropy-feature experiment separately.

**Artifacts.** Existing commands and scripts write to the shared `data_raw/` and `results/` locations. These paths are retained for compatibility.


## Methodology hand-off

- **Input:** the trained/evaluated pipeline and a separate dataset, NF-BoT-IoT-v3.
- **Processing:** apply the cross-dataset protocol documented above without treating it as the same test as the temporal zero-day split.
- **Evidence:** compare model MCC and class-sensitive metrics, and state clearly which dataset is used for training and which for testing.
- **Interpretation:** a model that performs well on later traffic from one dataset may still fail on a different network; this stage measures that transfer gap.
- **Next:** [Model optimization](../05_model_optimization/README.md) and [ARM Cortex deployment](../10_arm_cortex/README.md).

Existing scripts and output paths are unchanged.