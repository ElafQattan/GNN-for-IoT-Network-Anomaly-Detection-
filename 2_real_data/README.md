# Step 2 - The real data and the graphs

We use NF-ToN-IoT-v3: 27.5 million network flows from a smart-city IoT testbed (how to download it: [`data/README.md`](../data/README.md)).

| File | What it does | Output |
|---|---|---|
| `prepare_dataset.py` | Reads the raw CSV and saves it in one compact file | `data_raw/.../nf_ton_iot_v3_cache.npz` |
| `check_data.py` | Checks for missing values and repeated flows | `results/data_audit.txt` |
| `check_ttl.py` | Shows that the TTL field alone gives MCC 0.674 (it recognises the attackers' computers), so we remove it | `results/ttl_shortcut.txt` |
| `build_device_graphs.py` | Cuts the traffic into windows of 50,000 flows; in each window a device is a node and two devices that talked are linked (`--cache`/`--out` for other datasets) | `data_raw/.../node_graphs.npz` |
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
