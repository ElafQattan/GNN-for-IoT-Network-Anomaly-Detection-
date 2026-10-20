# Dataset: NF-ToN-IoT-v3

The experiments use **NF-ToN-IoT-v3**, the NetFlow version of the ToN-IoT testbed: 27,520,260 flows recorded over six days, about 61% normal traffic and nine attack types. It is published by the University of Queensland together with the other NetFlow-based intrusion detection datasets:

- M. Luay, S. Layeghy, S. Hosseininoorbin, M. Sarhan, N. Moustafa, and M. Portmann, "Temporal analysis of NetFlow datasets for network intrusion detection systems," arXiv:2503.04404, 2025.
- A. Alsaedi, N. Moustafa, Z. Tari, A. Mahmood, and A. Anwar, "TON_IoT telemetry dataset: A new generation dataset of IoT and IIoT for data-driven intrusion detection systems," IEEE Access, vol. 8, pp. 165130-165150, 2020.

The dataset is **not** included in this repository (about 5.5 GB once prepared). Download the NF-ToN-IoT-v3 archive from the authors' dataset page, then run from the repository root:

```bash
python src/prepare_nf_ton_iot.py path/to/NF-ToN-IoT-v3.zip
```

This writes `data_raw/nf-ton-iot-v3/nf_ton_iot_v3_cache.npz` (time-sorted flows, features, labels, IP addresses), which every other script reads. `src/node_dataset.py` then builds the device graphs in `data_raw/nf-ton-iot-v3/node_graphs.npz`.

You do **not** need the dataset to look at the results (`results/`), the figures (`figures/`) or to run the demo (`python src/demo_graphsage.py`).
