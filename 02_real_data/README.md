# Step 2 - The real data and the graphs

We use NF-ToN-IoT-v3: 27.5 million network flows from a smart-city IoT testbed (how to download it: [`data/README.md`](../data/README.md)).

| File | What it does | Output |
|---|---|---|
| `prepare_dataset.py` | Reads the raw CSV and saves it in one compact file | `data_raw/.../nf_ton_iot_v3_cache.npz` |
| `check_data.py` | Checks for missing values and repeated flows | `results/data_audit.txt` |
| `check_ttl.py` | Shows that the TTL field alone gives MCC 0.674 (it recognises the attackers' computers), so we remove it | `results/ttl_shortcut.txt` |
| `build_device_graphs.py` | Cuts the traffic into windows of 50,000 flows; in each window a device is a node and two devices that talked are linked (`--cache`/`--out` for other datasets) | `data_raw/.../node_graphs.npz` |
| `add_entropy_features.py` | 12 entropy features per device: how its flows spread over destination devices, ports and protocols, compared with its neighbours, and for the whole window | `data_raw/.../node_graphs_entropy.npz` |
| `build_edge_features.py` | Connection features for every link of every window: mean of the 44 flow features in each direction and the flow counts (90 values); checks that they add up to the device features | `data_raw/.../edge_features.npz` |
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

## Research workflow

**Purpose.** Convert real network-flow records into time-ordered device graphs and verify that the evaluation split does not leak future information.

**Execution order.**
1. Run `prepare_dataset.py` to create the compact cache.
2. Run `check_data.py` and `check_ttl.py` to audit missing/repeated records and shortcut features.
3. Run `build_device_graphs.py` to construct device snapshots from time windows.
4. Run `add_entropy_features.py` to calculate communication-pattern features.
5. Run `check_heterophily.py` and `check_leakage.py` before interpreting model results.

**Entropy definition.** For a categorical communication pattern with observed proportions `p_i`, Shannon entropy is

$$H(X)=-\sum_{i=1}^{k}p_i\log_2 p_i$$

Higher entropy means observations are spread across more categories; lower entropy means they are concentrated. The implementation computes the project's specific communication and neighbourhood statistics; consult `add_entropy_features.py` for the exact feature definitions and edge cases.

**Interpretation.** Entropy features describe behaviour, while the TTL audit illustrates how an apparently strong feature can act as an identity shortcut. The temporal split and leakage checks are prerequisites for the later zero-day and cross-dataset experiments.

**Artifacts.** Existing scripts currently write generated caches to `data_raw/` and audit outputs to the shared `results/`. Paths are preserved so the executable code and tests remain untouched. Stage-specific result links are listed in the table above.


## Methodology hand-off

- **Input:** NF-ToN-IoT-v3 traffic supplied by the dataset owner.
- **Processing:** validate and prepare flows → audit repeated records and TTL leakage → create time-ordered device graphs → compute entropy features.
- **Evidence:** use the data checks, leakage audit, graph summary, and entropy-feature outputs referenced above before interpreting model scores.
- **Decision carried forward:** use temporal evaluation rather than a random flow split, because repeated flows can make a random split misleading.
- **Next:** [Step 3 — Compromised-device detection](../03_find_hacked_devices/README.md).

Existing scripts, data locations, and output paths are unchanged.