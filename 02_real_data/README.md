# Step 2 - The real data and the graphs

We use NF-ToN-IoT-v3: 27.5 million network flows from a smart-city IoT testbed (how to download it: [`data/README.md`](../data/README.md)).

| File | What it does | Output |
|---|---|---|
| `prepare_dataset.py` | Reads the raw CSV and saves it in one compact file | `data_raw/.../nf_ton_iot_v3_cache.npz` |
| `check_data.py` | Checks for missing values and repeated flows | `results/data_audit.txt` |
| `check_ttl.py` | Shows that the TTL field alone gives MCC 0.674 (it recognises the attackers' computers), so we remove it | `results/ttl_shortcut.txt` |
| `build_device_graphs.py` | Cuts the traffic into windows of 50,000 flows; in each window a device is a node and two devices that talked are linked (`--cache`/`--out` for other datasets) | `data_raw/.../node_graphs.npz` |
| `add_entropy_features.py` | 12 entropy features per device: how its flows spread over destination devices, ports and protocols, compared with its neighbours, and for the whole window | `data_raw/.../node_graphs_entropy.npz` |
| `check_heterophily.py` | Who the attackers' neighbours are, in the training and the zero-day test period (why the graph does not help on zero-day) | `results/heterophily.csv` |
| `check_leakage.py` | Leakage audit of the zero-day split: time order, links across windows, exact repeats, same attacker machines, single-feature shortcuts | `results/leakage_audit.txt`, `leakage_audit.csv` |

**What we learned:** 85% of the flows are repeats, so a random train/test split makes results look too good. This is why we test on later traffic (zero-day test, step 3).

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
- But "zero-day" here means **new attack types from the same attacker machines**. This is why step 8 tests on a different network.
- The 7 strong single features are plausible attack behaviour (scans cause ICMP errors and retransmissions). Removing them (and their incoming versions) barely changes the results; see step 3.

**Entropy features (`add_entropy_features.py`).** Shannon entropy of a device's flows over destination devices, destination ports, source ports and application protocols (sent and received), its neighbours' degrees and its difference from its neighbours, plus the degree entropy of the whole window. Attackers sit at the extremes in both datasets. For example, source-port entropy is 8.6 for attackers vs 0.2 for normal devices in ToN-IoT, and 10.8 vs 0.2 in BoT-IoT. The ToN-IoT cache was made before ports were stored, so `prepare_dataset.py --ports-only` extracts them in the same order and the script checks the order. The leakage audit on these features (`--tag _entropy`): the strongest single entropy feature is `in_H_dst_port` (MCC 0.661). It reflects many open connections, which is behaviour, not a machine identity like TTL.

