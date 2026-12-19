# Results

Every number in the READMEs comes from a file here. Training logs are in [`logs/`](logs/).

**Naming:**
- `zd60` = zero-day test (train on the first 60% of the traffic, test on unseen attack types).
- `known` = random split (attack types seen in training).
- `_entropy` = with the 12 entropy features.
- `_final` = merged by `06_results/collect_results.py`.

## Zero-day work (the main results)

| File | Made by | What is in it |
|---|---|---|
| `graph_ablation_zd60.csv` | `03_find_hacked_devices/graph_ablation.py` | All models, known and zero-day, with the real, rewired and random graph |
| `graph_ablation_zd60_rewiring.csv` | same | How many real links survive rewiring |
| `graph_ablation_zd60_noshortcut.csv` | same, `--drop-features ...` | Zero-day without the 7 strongest single features |
| `graph_ablation_zd60_sep_base.csv` | same, `--gnns sage sep` | SepGNN on the 92 base features |
| `graph_ablation_zd60_entropy.csv` (+ `_rewiring`) | same, entropy graphs | All models with the entropy features |
| `edge_aware_gnn_zd60.csv` | `03_find_hacked_devices/train_edge_aware_gnn.py` | Edge-aware GNN, GraphSAGE, SepGNN, MLP; thresholds 0.5 / validation / LOAO; zero-day |
| `edge_aware_gnn_random.csv` | same, `--models edge --protocol random --tag random` | Edge-aware GNN on known attacks |
| `edge_aware_gnn_zd60_log.csv` | same, `--log-features --class-weight-power 0 --no-loao --tag zd60_log` | Same four models with log-compressed features and unweighted loss; zero-day |
| `homophily_graphs.csv` | `03_find_hacked_devices/homophily_graphs.py` | Share of attacker neighbours in the original, two-hop and kNN graphs |
| `two_hop_gnn_zd60.csv` | `03_find_hacked_devices/train_two_hop_gnn.py --variants 2hop` | Edge-aware GNN with a two-hop channel; zero-day |
| `xgb_two_hop_zd60.csv` | `03_find_hacked_devices/xgb_two_hop.py` | XGBoost with and without two-hop neighbour features; zero-day |
| `threshold_baselines_zd60.csv` | `03_find_hacked_devices/threshold_baselines.py` | LR, Random Forest, XGBoost with threshold 0.5, the validation threshold and the LOAO threshold |
| `heterophily.csv` | `02_real_data/check_heterophily.py` | Who the attackers' neighbours are, training vs test period |
| `leakage_audit.txt`, `.csv` (+ `_entropy`) | `02_real_data/check_leakage.py` | Split integrity, repeats, attacker identity, single-feature shortcuts |
| `hybrid_model.csv` | `03_find_hacked_devices/hybrid_model.py` | XGBoost + GraphSAGE / MLP combinations, zero-day and new network |
| `multiclass.csv`, `multiclass_per_type.csv` | `03_find_hacked_devices/multiclass_and_anomaly.py` | Naming the attack type (normal + 9 types): known attacks and zero-day |
| `anomaly_detection.csv` | same | Isolation Forest and autoencoder trained on normal devices only, zero-day |
| `cross_dataset_devices*.csv` | `08_cross_dataset/cross_dataset_devices.py` | Train ToN-IoT, test BoT-IoT (`ton->bot`), and inside BoT-IoT (`bot->bot`) |
| `cross_dataset_devices_per_class*.csv` | same | Share of attackers found per attack type |

## Earlier steps

| File | Made by | What is in it |
|---|---|---|
| `synthetic_results.csv`, `synthetic_curves.csv`, `synthetic_predictions.csv` | `01_synthetic_network/train_and_compare.py` | Synthetic network, early stopping |
| `synthetic_results_more.csv` | `01_synthetic_network/more_synthetic_models.py` | GraphSAGE, SepGNN, MLP, LR, linear SVM, Decision Tree, XGBoost (+ neighbour mean) on the same synthetic folds |
| `compress_device_models.csv` | `05_model_optimization/compress_device_models.py` | Every device model: 8-bit and 50/70/90% pruning (or smaller trees), zero-day MCC, size, ms per window (seed 0) |
| `synthetic_results_fixed150.csv` | the earlier version | Synthetic network, fixed 150 epochs (kept for comparison) |
| `data_audit.txt`, `ttl_shortcut.txt` | `02_real_data/check_data.py`, `check_ttl.py` | Repeated flows; the TTL shortcut |
| `node_classification_*.csv`, `node_per_class_*.csv`, `node_scores_*.csv.gz` | `03_find_hacked_devices/train_device_models.py` | Device-level GNNs and baselines |
| `training_curves.csv` | `03_find_hacked_devices/training_curves.py` | Loss per epoch |
| `nf_ton_iot_v3_results_*.csv`, `nf_ton_iot_v3_per_class_*.csv` | `04_classify_connections/train_connection_models.py` | Connection-level models |
| `edge_demo_*.csv`, `edge_real_*.csv`, `tflite_edge_*.csv` | `05_model_optimization/` | Pruning, 8-bit, TensorFlow Lite, gateway speed |
| `mcc_ci.csv`, `confidence_summary.csv` | `06_results/confidence.py` | 95% confidence intervals |
| `live_alerts_ton.csv` | `09_live_monitoring/live_detector.py` | Alerts from the live replay |
| `arm_reference.csv` | `10_arm_cortex/export_model_c.py` | PyTorch outputs the ARM board must reproduce |
| `arm_board_output.txt` | `10_arm_cortex/check_board_output.py` | Serial output of the Tiva C LaunchPad run (PASS) |
| `arm_board_timing.csv` | `10_arm_cortex/check_board_output.py` | Cycles and ms per test window measured on the board |
