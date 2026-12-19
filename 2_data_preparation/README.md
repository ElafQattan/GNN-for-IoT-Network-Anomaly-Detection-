# 2 · Real-world data preparation

Clean the NF-ToN-IoT-v3 traffic, check it for leakage, and build one device graph per window. The checks here decide how the models in steps 3–5 may be tested.

- [Files](#files)
- [Method: from flows to device graphs](#method-from-flows-to-device-graphs)
- [How to run](#how-to-run)
- [Results](#results)
- [results/ and figures/](#results-and-figures)
- [Getting the datasets](#getting-the-datasets)

## Files

| File | What it does |
|---|---|
| `prepare_dataset.py` | Reads the raw CSV and saves it in one compact file (`data_raw/.../nf_ton_iot_v3_cache.npz`); `--ports-only` saves the port columns used by step 3 |
| `check_data.py` | Checks for missing values and repeated flows |
| `check_ttl.py` | Shows that the TTL field alone gives MCC 0.674 (it recognises the attackers' computers), so we remove it |
| `build_device_graphs.py` | Cuts the traffic into windows of 50,000 flows; in each window a device is a node and two devices that talked are linked (`--cache`/`--out` for other datasets) |
| `check_leakage.py` | Leakage audit of the zero-day split: time order, links across windows, exact repeats, same attacker machines, single-feature shortcuts |
| `build_edge_features.py` | Connection features for every link of every window: the mean of the 44 log-scaled flow features in each direction and the flow count in each direction (90 values); checks that they add up to the device features. Used by the edge-aware GNN in step 4 |
| `check_heterophily.py` | Who the attackers' neighbours are, in the training and the zero-day test period (why the graph does not help on zero-day) |

## Method: from flows to device graphs

- The flows (NetFlow v3, 46 numeric features each, TTL removed) are sorted by time and cut into **windows of 50,000 flows** (about 16 minutes of NF-ToN-IoT-v3 traffic). A window plays the role of one time step: 551 windows in NF-ToN-IoT-v3, 339 in NF-BoT-IoT-v3.
- In each window every IP address is a **node** $v$. Its **92 features** are the mean of the 46 flow features $f$ over the flows it sent, $S_v$, and over the flows it received, $R_v$:

$$x_v = \Big[\ \tfrac{1}{|S_v|}\textstyle\sum_{f \in S_v} f \ \ \Big\Vert\ \ \tfrac{1}{|R_v|}\textstyle\sum_{f \in R_v} f\ \Big] \in \mathbb{R}^{92}$$

- Two devices that exchanged at least one flow in the window are joined by an undirected **link**. Each window is a separate graph, so no link crosses windows or the train/test boundary.
- **Label:** a device is *attack-sending* in a window if it sent at least one attack flow in that window. Labels are never used to build features or links.
- **Connection features** (`build_edge_features.py`): for a link $(u,v)$ the 44 flow features (TTL removed, $\log(1+x)$) are averaged over the flows $u \to v$ and over the flows $v \to u$, plus the two flow counts: $e_{uv} \in \mathbb{R}^{90}$. The windows are the same as above (stable sort by flow start time, blocks of 50,000), and the script checks that the edge sums give back the device features.
- **Heterophily** (`check_heterophily.py`): for every attacker, the share of its neighbours that are normal devices, in the training period and in the zero-day test period.

## How to run

```bash
python 2_data_preparation/prepare_dataset.py path/to/NF-ToN-IoT-v3.zip
python 2_data_preparation/check_data.py path/to/NF-ToN-IoT-v3.zip
python 2_data_preparation/check_ttl.py
python 2_data_preparation/build_device_graphs.py
python 2_data_preparation/check_leakage.py
python 2_data_preparation/check_heterophily.py
python 2_data_preparation/build_edge_features.py data_raw/nf-ton-iot-v3/NF-ToN-IoT-v3.csv     # ~30 min, once; for step 4's edge-aware GNN
```
```
Saved 27,520,260 flows x 46 features
unique feature vectors: 4,046,898 of 27,520,260 (85.3% of rows are repeats of an earlier row)
random    TTL-only depth-3 tree: MCC = 0.674
node_graphs.npz: 59,951 devices in 551 windows, 92 features, 2.94% attack-sending, 74,999 links
```

## Results

**Repeats:** 85% of the flows are repeats, so a random train/test split makes results look too good. This is why we test on later traffic (the zero-day test, step 4).

**TTL shortcut:** the TTL field alone reaches MCC 0.674 because it recognises the attackers' computers, so it is removed from every model.

**Leakage audit (`check_leakage.py`):**
```
1. Split integrity      last TRAIN/VAL flow time <= first TEST flow time : True
                        links joining two different windows              : 0
2. Exact repeats        TEST attackers identical to a TRAIN device       : 0.0%
3. Identity overlap     TEST attackers whose IP was an attacker in TRAIN : 95.7%   (24 attacker IPs in TRAIN, 14 in TEST)
4. Shortcut features    7 of 92 single features reach MCC > 0.5 on the zero-day test
                        (retransmissions, ICMP type, DNS TTL answer; best 0.572)
```
- The split itself is clean.
- But "zero-day" here means **new attack types from the same attacker machines**. This is why [step 4](../4_device_detection/README.md#a-network-the-model-has-never-seen) also tests on a different network.
- The 7 strong single features are plausible attack behaviour (scans cause ICMP errors and retransmissions). Removing them (and their incoming versions) barely changes the results.

**Heterophily (`check_heterophily.py`):** 93.8% of an attacker's neighbours are normal in the training period and 98.3% in the zero-day test period, and the share of attacker-to-normal links falls from 55.4% to 15.5%. A GNN that averages over neighbours therefore dilutes an attacker's own signal; [step 3](../3_entropy_features/) adds features that do not depend on this averaging, and step 4 tries an edge-aware GNN.

<p align="center"><img src="figures/fig_graph.png" width="420">&nbsp;&nbsp;<img src="figures/zd_heterophily.png" width="520"></p>

## results/ and figures/

| File | Made by | What is in it |
|---|---|---|
| [`results/data_audit.txt`](results/data_audit.txt) | `check_data.py` | Missing values and repeated flows |
| [`results/ttl_shortcut.txt`](results/ttl_shortcut.txt) | `check_ttl.py` | The TTL shortcut |
| [`results/leakage_audit.txt`](results/leakage_audit.txt), `leakage_audit.csv` | `check_leakage.py` | Split integrity, repeats, attacker identity, single-feature scores |
| [`results/heterophily.csv`](results/heterophily.csv) | `check_heterophily.py` | Who the attackers' neighbours are, training vs test period |
| `figures/fig_graph.png` | `6_evaluation_optimization/main_figures.py` | One real window as a device graph |
| `figures/zd_heterophily.png` | `6_evaluation_optimization/zero_day_figures.py` | Attackers' neighbours, training vs test period |

The prepared data, the graphs and the connection features (`edge_features.npz`) are large and stay in `data_raw/` (not in Git).

## Getting the datasets

**NF-ToN-IoT-v3** (main dataset): the NetFlow version of the ToN-IoT testbed, 27,520,260 flows over six days, about 61% normal traffic and nine attack types. **NF-BoT-IoT-v3** (the new-network test): the same NetFlow v3 format and features from a different testbed (Bot-IoT), 16,933,808 flows, 99.7% attacks (DDoS, DoS, reconnaissance, theft). Both are open access on the University of Queensland NetFlow datasets page (https://staff.itee.uq.edu.au/marius/NIDS_datasets/). They are **not** in this repository (about 5.5 GB once prepared).

```bash
python 2_data_preparation/prepare_dataset.py path/to/NF-ToN-IoT-v3.zip
python 2_data_preparation/prepare_dataset.py path/to/NF-BoT-IoT-v3.zip data_raw/nf-bot-iot-v3/nf_bot_iot_v3_cache.npz
python 2_data_preparation/build_device_graphs.py --cache data_raw/nf-bot-iot-v3/nf_bot_iot_v3_cache.npz --out data_raw/nf-bot-iot-v3/node_graphs.npz
```
The BoT-IoT CSV contains infinite bytes-per-second values for zero-length flows; `prepare_dataset.py` sets them to 0, like missing values (NF-ToN-IoT-v3 has none).

You do **not** need the datasets to read the results (every step's `results/` folder) or to run the demo (`python 7_edge_deployment/demo.py`).

- M. Luay, S. Layeghy, S. Hosseininoorbin, M. Sarhan, N. Moustafa, and M. Portmann, "Temporal analysis of NetFlow datasets for network intrusion detection systems," arXiv:2503.04404, 2025.
- A. Alsaedi, N. Moustafa, Z. Tari, A. Mahmood, and A. Anwar, "TON_IoT telemetry dataset: A new generation dataset of IoT and IIoT for data-driven intrusion detection systems," IEEE Access, vol. 8, pp. 165130-165150, 2020.
- N. Koroniotis, N. Moustafa, E. Sitnikova, and B. Turnbull, "Towards the development of realistic botnet dataset in the Internet of Things for network forensic analytics: Bot-IoT dataset," Future Generation Computer Systems, vol. 100, pp. 779-796, 2019.

**Next:** [step 3, entropy feature engineering](../3_entropy_features/).
