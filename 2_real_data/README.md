# Step 2 - The real data and the graphs

We use NF-ToN-IoT-v3: 27.5 million network flows from a smart-city IoT testbed (how to download it: [`data/README.md`](../data/README.md)).

| File | What it does | Output |
|---|---|---|
| `prepare_dataset.py` | Reads the raw CSV and saves it in one compact file | `data_raw/.../nf_ton_iot_v3_cache.npz` |
| `check_data.py` | Checks for missing values and repeated flows | `results/data_audit.txt` |
| `check_ttl.py` | Shows that the TTL field alone gives MCC 0.674 (it recognises the attackers' computers), so we remove it | `results/ttl_shortcut.txt` |
| `build_device_graphs.py` | Cuts the traffic into windows of 50,000 flows; in each window a device is a node and two devices that talked are linked | `data_raw/.../node_graphs.npz` |

**What we learned:** 85% of the flows are repeats, so a random train/test split makes results look too good. This is why we test on later traffic (zero-day test, step 3).
