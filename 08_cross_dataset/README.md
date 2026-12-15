# 8. New network

Train on NF-ToN-IoT-v3 and test on NF-BoT-IoT-v3: other devices, other attackers, another lab.

**Comes from:**
- [2. Real data](../02_real_data/): the leakage audit found that 96% of the zero-day test attackers are machines that already attacked in training.
- [3b](../03_find_hacked_devices/#3b-does-the-graph-help): the graph did not help on zero-day.

**Leads to:** [3c–3e](../03_find_hacked_devices/#3c-why-the-graph-fails-on-zero-day): why the models fail, the entropy fix, and the hybrid.

## The question

Inside one dataset a model can learn the attacker machines instead of the attacks. Does the detector also work on **devices and attackers it has never seen**?

## What we did and why

- **Why NF-BoT-IoT-v3:**
  - It comes from a different testbed (UNSW Bot-IoT) but the same NetFlow v3 pipeline. It has the same 46 flow features in the same order, so the same 92 device features.
  - A model trained on ToN-IoT is tested on it **without any change or retraining**.
  - Other datasets (CICIoT2023, for example) have no IP addresses, so no device graph can be built from them.
- **Two settings:**
  - **ton->bot:** train on ToN-IoT, test on all of BoT-IoT. This is the real test.
  - **bot->bot:** train and test inside BoT-IoT. This is the reference: how easy BoT-IoT is on its own.
- **The same models as stage 3**, 4 seeds each, plus per-attack-type recall.

| | NF-ToN-IoT-v3 (training) | NF-BoT-IoT-v3 (test) |
|---|---|---|
| Flows | 27,520,260 | 16,933,808 |
| Normal flows | 61% | 0.3% |
| Attack types | 9 (DDoS, DoS, scanning, XSS, password, injection, backdoor, MITM, ransomware) | 4 (DDoS, DoS, reconnaissance, theft) |
| Device snapshots (50,000-flow windows) | 59,951 in 551 windows | 4,387 in 339 windows |
| Attacking devices | 2.9% | 36.5% |

## Results

**92 features** (4 seeds, MCC ± std):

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

- **Inside one network almost every model looks excellent** (bot->bot above 0.97), so a single-dataset result says little.
- **On a new network the trees fall apart.**
  - The Random Forest finds 3.5% of the attackers.
  - XGBoost drops from 0.733 (zero-day on ToN-IoT) to 0.394. It still *ranks* devices well (PR-AUC 0.90), but the threshold it learned on ToN-IoT does not carry over.
- **The neural models transfer best:** MLP first, GraphSAGE second. GCN and GAT transfer badly.

**With the 12 entropy features** (added after this result, see 3d):

![New network, before and after entropy](../figures/zd_cross_dataset.png)

| Model | 92 features | + entropy |
|---|---|---|
| **GraphSAGE** | 0.549 | **0.659 ± 0.099** |
| MLP | 0.605 | 0.630 ± 0.075 |
| SepGNN | 0.502 | 0.574 ± 0.094 |
| GCN | 0.271 | 0.529 ± 0.014 (+0.26, p < 0.001) |
| XGBoost | 0.394 | 0.461 ± 0.025 |
| Random Forest | 0.150 | 0.152 |

![Attackers found per attack type](../figures/zd_per_attack.png)

- **Entropy helps the graph models most:** GCN +0.26, GraphSAGE +0.11 (p = 0.07).
- **GraphSAGE now has the highest mean,** but the difference from the MLP is not significant (p = 0.72).
- **The trees still do not transfer.**
- **Per attack type:** MLP and GraphSAGE find 56–85% of the DDoS, DoS and reconnaissance attackers; XGBoost finds 21–59%.

## Conclusion → next stage

- The result of stage 3 depends on the test. XGBoost wins inside the training network; MLP and GraphSAGE win on a new one.
- With entropy, the graph model is at its best on a new network.
- This led to two questions:
  - Why does the graph fail inside one network? (3c)
  - Can one combined model win both tests? (3e)

## Files

| File | What it does | Output |
|---|---|---|
| `cross_dataset_devices.py` | ton->bot and bot->bot for all models (`--ton`, `--bot`, `--tag`) | `results/cross_dataset_devices*.csv`, `..._per_class*.csv` |

## Run

```bash
python 02_real_data/prepare_dataset.py path/to/NF-BoT-IoT-v3.zip data_raw/nf-bot-iot-v3/nf_bot_iot_v3_cache.npz
python 02_real_data/build_device_graphs.py --cache data_raw/nf-bot-iot-v3/nf_bot_iot_v3_cache.npz --out data_raw/nf-bot-iot-v3/node_graphs.npz
python 08_cross_dataset/cross_dataset_devices.py          # about 15 minutes
python 02_real_data/add_entropy_features.py --cache data_raw/nf-bot-iot-v3/nf_bot_iot_v3_cache.npz \
       --graphs data_raw/nf-bot-iot-v3/node_graphs.npz --out data_raw/nf-bot-iot-v3/node_graphs_entropy.npz
python 08_cross_dataset/cross_dataset_devices.py --tag _entropy --ton data_raw/nf-ton-iot-v3/node_graphs_entropy.npz \
       --bot data_raw/nf-bot-iot-v3/node_graphs_entropy.npz
```

- **Download:** NF-BoT-IoT-v3 from the University of Queensland NetFlow datasets page; see [`data/README.md`](../data/README.md).
- **Infinite values:** the CSV has infinite bytes-per-second values for zero-length flows. `prepare_dataset.py` sets them to 0, like missing values; NF-ToN-IoT-v3 has none.
- **Not tested here:** connection-level models (stage 4) across datasets.
