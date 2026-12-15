#!/usr/bin/env bash
# run_all.sh - every step of the README, folder by folder and with the settings we used.
# Run from the repository root:   bash scripts/run_all.sh path/to/NF-ToN-IoT-v3.zip [python-with-tensorflow] [NF-BoT-IoT-v3.zip]
# Steps 2, 4 and 5a take hours on a laptop CPU; the results of our runs are already in results/.
set -euo pipefail
ZIP="$1"; TF_PYTHON="${2:-python}"; BOT_ZIP="${3:-}"
NO_TTL=(--drop-features MIN_TTL MAX_TTL)
TRAIN=(--epochs 30 --patience 5)
ZD=(--protocols temporal --val-mode train_windows --test-start 0.6 --unseen-only)
step() { echo; echo "=== $1 ==="; shift; python "$@"; }

step "1a. synthetic network"      01_synthetic_network/build_network.py
step "1b. GCN/GAT vs RF/SVM"       01_synthetic_network/train_and_compare.py
step "1c. synthetic figures"       01_synthetic_network/synthetic_figures.py

step "2a. prepare the dataset"  02_real_data/prepare_dataset.py "$ZIP"
step "2b. data check"          02_real_data/check_data.py "$ZIP"
step "2c. TTL check"           02_real_data/check_ttl.py
step "2d. device graphs"        02_real_data/build_device_graphs.py
step "2e. leakage audit"        02_real_data/check_leakage.py
step "2f. heterophily"         02_real_data/check_heterophily.py

step "3a. devices, known attacks"  03_find_hacked_devices/train_device_models.py --protocols random --tag known
step "3b. devices, zero-day"       03_find_hacked_devices/train_device_models.py --protocols temporal --test-start 0.6 --unseen-only --tag zd60
step "3c. training curves"          03_find_hacked_devices/training_curves.py
step "3d. graph ablation + XGBoost" 03_find_hacked_devices/graph_ablation.py --tag zd60 --protocols random temporal --test-start 0.6 --unseen-only
step "3e. without shortcut candidates" 03_find_hacked_devices/graph_ablation.py --tag zd60_noshortcut --protocols temporal --test-start 0.6 --unseen-only --null-graphs --drop-features RETRANSMITTED_OUT_BYTES RETRANSMITTED_OUT_PKTS RETRANSMITTED_IN_BYTES RETRANSMITTED_IN_PKTS DNS_TTL_ANSWER ICMP_TYPE ICMP_IPV4_TYPE

step "4a. connections, known: RF, RF+graph, MLP, GraphSAGE" 04_classify_connections/train_connection_models.py --protocols random --seeds 4 --tag no_ttl_random_long "${TRAIN[@]}" "${NO_TTL[@]}"
step "4b. connections, known: SVM, LR" 04_classify_connections/train_connection_models.py --protocols random --seeds 4 --models "SVM (linear)" "Logistic Regression" --tag real_linear "${TRAIN[@]}" "${NO_TTL[@]}"
step "4c. connections, known: GAT, GCN" 04_classify_connections/train_connection_models.py --protocols random --seeds 1 --models "E-GAT (graph)" "E-GCN (graph)" --tag real_random_gat_gcn "${TRAIN[@]}" "${NO_TTL[@]}"
step "4d. connections, zero-day: RF, RF+graph, MLP, GraphSAGE" 04_classify_connections/train_connection_models.py --seeds 4 --tag zd60 "${ZD[@]}" "${TRAIN[@]}" "${NO_TTL[@]}"
step "4e. connections, zero-day: SVM, LR" 04_classify_connections/train_connection_models.py --seeds 4 --models "SVM (linear)" "Logistic Regression" --tag zd60_linear "${ZD[@]}" "${TRAIN[@]}" "${NO_TTL[@]}"
step "4f. connections, zero-day: GAT, GCN" 04_classify_connections/train_connection_models.py --seeds 2 --models "E-GAT (graph)" "E-GCN (graph)" --tag zd60_gat_gcn "${ZD[@]}" "${TRAIN[@]}" "${NO_TTL[@]}"

step "5a. pruning + 8-bit"  05_model_optimization/compress_models.py --test-start 0.6 --unseen-only --tag zd60
echo; echo "=== 5b. TensorFlow Lite (TensorFlow environment) ==="
TEST_START=0.6 UNSEEN_ONLY=1 TAG=zd60 "$TF_PYTHON" 05_model_optimization/convert_to_tflite.py
step "5c. gateway"          05_model_optimization/gateway_simulation.py --test-start 0.6 --unseen-only --tag zd60

step "6a. collect results"   06_results/collect_results.py
step "6b. confidence"        06_results/confidence.py
step "6c. main figures"     06_results/main_figures.py
step "6d. result figures"    06_results/extra_figures.py
step "6e. zero-day figures"  06_results/zero_day_figures.py
step "7. Neo4j export"       07_neo4j/export_to_neo4j.py
step "5d. demo model"        05_model_optimization/train_demo_model.py
step "5e. demo window"       05_model_optimization/make_demo_window.py
step "5f. demo"              05_model_optimization/demo.py

if [ -n "$BOT_ZIP" ]; then
  step "8a. prepare NF-BoT-IoT-v3"  02_real_data/prepare_dataset.py "$BOT_ZIP" data_raw/nf-bot-iot-v3/nf_bot_iot_v3_cache.npz
  step "8b. BoT-IoT device graphs" 02_real_data/build_device_graphs.py --cache data_raw/nf-bot-iot-v3/nf_bot_iot_v3_cache.npz --out data_raw/nf-bot-iot-v3/node_graphs.npz
  step "8c. cross-dataset test"    08_cross_dataset/cross_dataset_devices.py
fi
step "10. ARM export"         10_arm_cortex/export_model_c.py
# Entropy features + hybrid (need the ports file, see 02_real_data and 03_find_hacked_devices READMEs):
#   add_entropy_features.py for ToN and BoT, then 03_find_hacked_devices/hybrid_model.py
# 9 (live monitoring with Grafana) is interactive: powershell -File 09_live_monitoring/start_monitoring.ps1
