# 2. Real data

From 27.5 million real network flows to one graph of devices per time window, and the checks that make the results trustworthy.

**Comes from:** [1. Synthetic network](../01_synthetic_network/): the GNN works on a network we built.
**Leads to:** [3. Find hacked devices](../03_find_hacked_devices/). The checks here are what decide how stage 3 splits the data.

## The question

Can we learn safely from real traffic? A model can score high by memorising repeats or recognising a machine instead of learning attack behaviour.

## What we did and why

- **Dataset: NF-ToN-IoT-v3.**
  - 27.5 million flows from a smart-city IoT testbed, six days, 9 attack types.
  - NetFlow v3 format: the same 53 fields as other public datasets, so the same code can later read NF-BoT-IoT-v3 (stage 8).
  - How to download it: [`data/README.md`](../data/README.md).
- **Data checks** (`check_data.py`, `check_ttl.py`):
  - **85% of the flows are exact repeats** of an earlier flow. With a random split, the test set is mostly copies of training flows, so results look too good. → We split **by time**: train on the past, test on the future (the zero-day test of stage 3).
  - **TTL alone gives MCC 0.674** with a depth-3 tree. It does not describe an attack; it recognises the attackers' operating systems. → We **remove TTL**.
- **Device graphs** (`build_device_graphs.py`):
  - The traffic is cut into windows of 50,000 flows, about 16 minutes each, and every window is one graph.
  - A device is a node, and two devices that talked are linked.
  - Each device gets **92 features**: the average of its sent and its received flows over 44 flow fields (log-scaled), plus 4 counts.
  - A device is labelled an attacker if it sent attack traffic in that window.
  - Why windows: a gateway sees traffic as it arrives, so it must decide every few minutes. A model that sees the whole six days at once could not run on a gateway.
- **Leakage audit** (`check_leakage.py`). It checks the zero-day split itself, using the same split function as training:

```
1. Split integrity      last TRAIN/VAL flow time <= first TEST flow time : True
                        links joining two different windows              : 0
2. Exact repeats        TEST attackers identical to a TRAIN device       : 0.0%
3. Identity overlap     TEST attackers whose IP was an attacker in TRAIN : 95.7%   (24 attacker IPs in TRAIN, 14 in TEST)
4. Shortcut features    7 of 92 single features reach MCC > 0.5 on the zero-day test
                        (retransmissions, ICMP type, DNS TTL answer; best 0.572)
```

- **Entropy features** (`add_entropy_features.py`), added later, after stage 8. These are 12 numbers per device:
  - How spread out its traffic is: Shannon entropy over destination devices, destination ports, source ports and application protocols, sent and received.
  - How different it is from its neighbours.
  - How unequal the links of the whole window are.
  - Why: an attack changes *how* a device spreads its traffic (a scan touches many ports, a flood one target). That should look the same on any network, unlike raw byte counts.
- **Heterophily check** (`check_heterophily.py`), also added later: who an attacker's neighbours are. It explains a result of stage 3.

## Results

| Check | Result | Decision |
|---|---|---|
| Repeated flows | 85% of rows repeat an earlier row | Test on later traffic, not a random split |
| TTL | MCC 0.674 alone | Removed |
| Graphs | 59,951 device snapshots in 551 windows, 2.94% attacking, 74,999 links | Input for stages 3, 8, 9, 10 |
| Split integrity | Test strictly after training, no link across windows, no copied device | The zero-day split is clean |
| Same attacker machines | 95.7% of test attackers were attackers in training | Test on a different network (stage 8) |
| Strong single features | 7 of 92 above MCC 0.5 | Plausible attack behaviour (scans cause ICMP errors and retransmissions); removing them changes nothing (stage 3) |
| Entropy features | Source-port entropy 8.6 for attackers vs 0.2 for normal devices in ToN-IoT; 10.8 vs 0.2 in BoT-IoT | The strongest one alone reaches MCC 0.661 (`in_H_dst_port`, many open connections): behaviour, not a machine identity like TTL |

<p align="center"><img src="../figures/fig_graph.png" width="420"></p>

## Conclusion → next stage

- The data is usable, but only with a **time split** and **without TTL**.
- The split is clean. However, "zero-day" here means new attack types from the **same attacker machines**. This leads to the second-network test in stage 8.
- **Next:** train the models on these device graphs (stage 3).

## Files

| File | What it does | Output |
|---|---|---|
| `prepare_dataset.py` | Reads the raw CSV into one compact file (`--ports-only`: ports for the entropy features) | `data_raw/.../nf_ton_iot_v3_cache.npz` |
| `check_data.py` | Missing values and repeated flows | `results/data_audit.txt` |
| `check_ttl.py` | The TTL shortcut | `results/ttl_shortcut.txt` |
| `build_device_graphs.py` | Device graphs per window (`--cache` / `--out` for other datasets) | `data_raw/.../node_graphs.npz` |
| `check_leakage.py` | Leakage audit of the zero-day split | `results/leakage_audit.txt`, `.csv` |
| `add_entropy_features.py` | The 12 entropy features | `data_raw/.../node_graphs_entropy.npz` |
| `check_heterophily.py` | Who the attackers' neighbours are | `results/heterophily.csv` |

## Run

```bash
python 02_real_data/prepare_dataset.py path/to/NF-ToN-IoT-v3.zip
python 02_real_data/check_data.py path/to/NF-ToN-IoT-v3.zip
python 02_real_data/check_ttl.py
python 02_real_data/build_device_graphs.py
python 02_real_data/check_leakage.py
python 02_real_data/prepare_dataset.py path/to/NF-ToN-IoT-v3.zip --ports-only
python 02_real_data/add_entropy_features.py
python 02_real_data/check_heterophily.py
```
