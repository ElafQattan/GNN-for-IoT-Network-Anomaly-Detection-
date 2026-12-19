#!/usr/bin/env bash
# run_all.sh - the 7 steps of the README in order, with the settings we used.
# Run from the repository root:
#   bash scripts/run_all.sh path/to/NF-ToN-IoT-v3.zip path/to/NF-BoT-IoT-v3.zip [python-with-tensorflow]
# Steps 2, 4, 5 and 6 take hours on a laptop CPU; the results of our runs are already in every step's results/ folder.
set -euo pipefail
ZIP="$1"; BOT_ZIP="$2"; TF_PYTHON="${3:-python}"
TON=data_raw/nf-ton-iot-v3; BOT=data_raw/nf-bot-iot-v3
NO_TTL=(--drop-features MIN_TTL MAX_TTL)
TRAIN=(--epochs 30 --patience 5)
ZD=(--protocols temporal --val-mode train_windows --test-start 0.6 --unseen-only)
step() { echo; echo "=== $1 ==="; shift; python "$@"; }

# 1. Synthetic network
step "1a. synthetic network" 1_synthetic_network/build_network.py
step "1b. GCN/GAT vs RF/SVM" 1_synthetic_network/train_and_compare.py
step "1c. synthetic figures" 1_synthetic_network/synthetic_figures.py
step "1d. all real-data models on the synthetic network" 1_synthetic_network/more_synthetic_models.py

# 2. Real-world data preparation (NF-ToN-IoT-v3, and NF-BoT-IoT-v3 for the new-network test)
step "2a. prepare NF-ToN-IoT-v3" 2_data_preparation/prepare_dataset.py "$ZIP"
step "2b. ports for the entropy" 2_data_preparation/prepare_dataset.py "$ZIP" --ports-only
step "2c. data check"            2_data_preparation/check_data.py "$ZIP"
step "2d. TTL check"             2_data_preparation/check_ttl.py
step "2e. device graphs"         2_data_preparation/build_device_graphs.py
step "2f. leakage audit"         2_data_preparation/check_leakage.py
step "2g. heterophily"           2_data_preparation/check_heterophily.py
step "2h. prepare NF-BoT-IoT-v3" 2_data_preparation/prepare_dataset.py "$BOT_ZIP" $BOT/nf_bot_iot_v3_cache.npz
step "2i. BoT-IoT device graphs" 2_data_preparation/build_device_graphs.py --cache $BOT/nf_bot_iot_v3_cache.npz --out $BOT/node_graphs.npz
step "2j. connection features (edge-aware GNN)" 2_data_preparation/build_edge_features.py "$ZIP"

# 3. Entropy feature engineering (results of the entropy runs are saved in 3_entropy_features/results)
step "3a. entropy, ToN-IoT" 3_entropy_features/add_entropy_features.py
step "3b. entropy, BoT-IoT" 3_entropy_features/add_entropy_features.py --cache $BOT/nf_bot_iot_v3_cache.npz --graphs $BOT/node_graphs.npz --out $BOT/node_graphs_entropy.npz
step "3c. leakage audit of the entropy features" 2_data_preparation/check_leakage.py --tag _entropy --graphs $TON/node_graphs_entropy.npz
step "3d. all models with entropy, zero-day" 4_device_detection/graph_ablation.py --tag zd60_entropy --protocols random temporal --test-start 0.6 --unseen-only --gnns sage sep --null-graphs rewired --graphs $TON/node_graphs_entropy.npz
step "3e. all models with entropy, new network" 4_device_detection/cross_dataset_devices.py --tag _entropy --ton $TON/node_graphs_entropy.npz --bot $BOT/node_graphs_entropy.npz

# 4. Compromised-device detection
step "4a. devices, known attacks"  4_device_detection/train_device_models.py --protocols random --tag known
step "4b. devices, zero-day"       4_device_detection/train_device_models.py --protocols temporal --test-start 0.6 --unseen-only --tag zd60
step "4c. training curves"         4_device_detection/training_curves.py
step "4d. graph ablation + XGBoost" 4_device_detection/graph_ablation.py --tag zd60 --protocols random temporal --test-start 0.6 --unseen-only
step "4e. without shortcut candidates" 4_device_detection/graph_ablation.py --tag zd60_noshortcut --protocols temporal --test-start 0.6 --unseen-only --null-graphs --drop-features RETRANSMITTED_OUT_BYTES RETRANSMITTED_OUT_PKTS RETRANSMITTED_IN_BYTES RETRANSMITTED_IN_PKTS DNS_TTL_ANSWER ICMP_TYPE ICMP_IPV4_TYPE
step "4f. new network (ToN -> BoT)" 4_device_detection/cross_dataset_devices.py
step "4g. hybrid models"           4_device_detection/hybrid_model.py
step "4h. naming the attack type, anomaly detection" 4_device_detection/multiclass_and_anomaly.py
step "4i. edge-aware GNN, zero-day (thresholds 0.5 / validation / LOAO)" 4_device_detection/train_edge_aware_gnn.py
step "4j. edge-aware GNN, known attacks" 4_device_detection/train_edge_aware_gnn.py --models edge --protocol random --tag random
step "4k. log features, unweighted loss" 4_device_detection/train_edge_aware_gnn.py --log-features --class-weight-power 0 --no-loao --tag zd60_log
step "4l. tabular baselines with the same thresholds" 4_device_detection/threshold_baselines.py

# 5. Connection classification
step "5a. connections, known: RF, RF+graph, MLP, GraphSAGE" 5_connection_classification/train_connection_models.py --protocols random --seeds 4 --tag no_ttl_random_long "${TRAIN[@]}" "${NO_TTL[@]}"
step "5b. connections, known: SVM, LR" 5_connection_classification/train_connection_models.py --protocols random --seeds 4 --models "SVM (linear)" "Logistic Regression" --tag real_linear "${TRAIN[@]}" "${NO_TTL[@]}"
step "5c. connections, known: GAT, GCN" 5_connection_classification/train_connection_models.py --protocols random --seeds 1 --models "E-GAT (graph)" "E-GCN (graph)" --tag real_random_gat_gcn "${TRAIN[@]}" "${NO_TTL[@]}"
step "5d. connections, zero-day: RF, RF+graph, MLP, GraphSAGE" 5_connection_classification/train_connection_models.py --seeds 4 --tag zd60 "${ZD[@]}" "${TRAIN[@]}" "${NO_TTL[@]}"
step "5e. connections, zero-day: SVM, LR" 5_connection_classification/train_connection_models.py --seeds 4 --models "SVM (linear)" "Logistic Regression" --tag zd60_linear "${ZD[@]}" "${TRAIN[@]}" "${NO_TTL[@]}"
step "5f. connections, zero-day: GAT, GCN" 5_connection_classification/train_connection_models.py --seeds 2 --models "E-GAT (graph)" "E-GCN (graph)" --tag zd60_gat_gcn "${ZD[@]}" "${TRAIN[@]}" "${NO_TTL[@]}"

# 6. Evaluation and optimization
step "6a. pruning + 8-bit" 6_evaluation_optimization/compress_models.py --test-start 0.6 --unseen-only --tag zd60
echo; echo "=== 6b. TensorFlow Lite (TensorFlow environment) ==="
TEST_START=0.6 UNSEEN_ONLY=1 TAG=zd60 "$TF_PYTHON" 6_evaluation_optimization/convert_to_tflite.py
step "6c. gateway"            6_evaluation_optimization/gateway_simulation.py --test-start 0.6 --unseen-only --tag zd60
step "6d. 12 KB device model" 6_evaluation_optimization/train_demo_model.py
step "6e. compress every device model" 6_evaluation_optimization/compress_device_models.py
step "6f. collect results"    6_evaluation_optimization/collect_results.py
step "6g. confidence"         6_evaluation_optimization/confidence.py
step "6h. main figures"       6_evaluation_optimization/main_figures.py
step "6i. result figures"     6_evaluation_optimization/extra_figures.py
step "6j. zero-day figures"   6_evaluation_optimization/zero_day_figures.py
step "6k. Neo4j export"       6_evaluation_optimization/neo4j/export_to_neo4j.py
step "6l. cloud vs edge cost"  6_evaluation_optimization/cost_scenario.py

# 7. Edge deployment and monitoring
step "7a. demo window" 7_edge_deployment/make_demo_window.py
step "7b. demo"        7_edge_deployment/demo.py
step "7c. ARM export"  7_edge_deployment/arm_cortex/export_model_c.py
# 7d. build and flash 7_edge_deployment/arm_cortex/keil/gnn_tm4c.uvprojx in Keil, then:
#     python 7_edge_deployment/arm_cortex/check_board_output.py --port /dev/ttyACM0
# 7e. live monitoring (interactive, Windows): powershell -File 7_edge_deployment/live_monitoring/start_monitoring.ps1
