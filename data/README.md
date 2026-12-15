# Datasets

## Main dataset: NF-ToN-IoT-v3

The experiments use **NF-ToN-IoT-v3**, the NetFlow version of the ToN-IoT testbed: 27,520,260 flows recorded over six days, about 61% normal traffic and nine attack types. It is published by the University of Queensland together with the other NetFlow-based intrusion detection datasets:

- M. Luay, S. Layeghy, S. Hosseininoorbin, M. Sarhan, N. Moustafa, and M. Portmann, "Temporal analysis of NetFlow datasets for network intrusion detection systems," arXiv:2503.04404, 2025.
- A. Alsaedi, N. Moustafa, Z. Tari, A. Mahmood, and A. Anwar, "TON_IoT telemetry dataset: A new generation dataset of IoT and IIoT for data-driven intrusion detection systems," IEEE Access, vol. 8, pp. 165130-165150, 2020.

The dataset is **not** included in this repository (about 5.5 GB once prepared). Download the NF-ToN-IoT-v3 archive from the authors' dataset page, then run from the repository root:

```bash
python 02_real_data/prepare_dataset.py path/to/NF-ToN-IoT-v3.zip
```

This writes `data_raw/nf-ton-iot-v3/nf_ton_iot_v3_cache.npz` (time-sorted flows, features, labels, IP addresses), which every other script reads. `02_real_data/build_device_graphs.py` then builds the device graphs in `data_raw/nf-ton-iot-v3/node_graphs.npz`.

## Second dataset for the cross-dataset test: NF-BoT-IoT-v3 (step 8)

Same NetFlow v3 format and features, recorded in a different testbed (Bot-IoT): 16,933,808 flows, 99.7% attacks (DDoS, DoS, reconnaissance, theft). It is open access on the same University of Queensland page (https://staff.itee.uq.edu.au/marius/NIDS_datasets/), as a 73 MB zip with one 3.8 GB CSV.

```bash
python 02_real_data/prepare_dataset.py path/to/NF-BoT-IoT-v3.zip data_raw/nf-bot-iot-v3/nf_bot_iot_v3_cache.npz
python 02_real_data/build_device_graphs.py --cache data_raw/nf-bot-iot-v3/nf_bot_iot_v3_cache.npz --out data_raw/nf-bot-iot-v3/node_graphs.npz
```
- N. Koroniotis, N. Moustafa, E. Sitnikova, and B. Turnbull, "Towards the development of realistic botnet dataset in the Internet of Things for network forensic analytics: Bot-IoT dataset," Future Generation Computer Systems, vol. 100, pp. 779-796, 2019.

## Synthetic network

The synthetic network of step 1 is small and is included in `data/synthetic/`.

You do **not** need the dataset to look at the results (`results/`), the figures (`figures/`) or to run the demo (`python 05_model_optimization/demo.py`).
