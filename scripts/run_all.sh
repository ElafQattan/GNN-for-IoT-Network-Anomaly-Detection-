#!/usr/bin/env bash
# run_all.sh - every step of the README, folder by folder and with the settings we used.
# Run from the repository root:   bash scripts/run_all.sh path/to/NF-ToN-IoT-v3.zip [python-with-tensorflow]
# Steps 2, 4 and 5a take hours on a laptop CPU; the results of our runs are already in results/.
set -euo pipefail
ZIP="$1"; TF_PYTHON="${2:-python}"
NO_TTL=(--drop-features MIN_TTL MAX_TTL)
TRAIN=(--epochs 30 --patience 5)
ZD=(--protocols temporal --val-mode train_windows --test-start 0.6 --unseen-only)
step() { echo; echo "=== $1 ==="; shift; python "$@"; }

step "1a. synthetic network"      1_synthetic_network/build_network.py
step "1b. GCN/GAT vs RF/SVM"       1_synthetic_network/train_and_compare.py
step "1c. synthetic figures"       1_synthetic_network/synthetic_figures.py

step "2a. prepare the dataset"  2_real_data/prepare_dataset.py "$ZIP"
step "2b. data check"          2_real_data/check_data.py "$ZIP"
step "2c. TTL check"           2_real_data/check_ttl.py
step "2d. device graphs"        2_real_data/build_device_graphs.py

step "3a. devices, known attacks"  3_find_hacked_devices/train_device_models.py --protocols random --tag known
step "3b. devices, zero-day"       3_find_hacked_devices/train_device_models.py --protocols temporal --test-start 0.6 --unseen-only --tag zd60
step "3c. training curves"          3_find_hacked_devices/training_curves.py

step "4a. connections, known: RF, RF+graph, MLP, GraphSAGE" 4_classify_connections/train_connection_models.py --protocols random --seeds 4 --tag no_ttl_random_long "${TRAIN[@]}" "${NO_TTL[@]}"
step "4b. connections, known: SVM, LR" 4_classify_connections/train_connection_models.py --protocols random --seeds 4 --models "SVM (linear)" "Logistic Regression" --tag real_linear "${TRAIN[@]}" "${NO_TTL[@]}"
step "4c. connections, known: GAT, GCN" 4_classify_connections/train_connection_models.py --protocols random --seeds 1 --models "E-GAT (graph)" "E-GCN (graph)" --tag real_random_gat_gcn "${TRAIN[@]}" "${NO_TTL[@]}"
step "4d. connections, zero-day: RF, RF+graph, MLP, GraphSAGE" 4_classify_connections/train_connection_models.py --seeds 4 --tag zd60 "${ZD[@]}" "${TRAIN[@]}" "${NO_TTL[@]}"
step "4e. connections, zero-day: SVM, LR" 4_classify_connections/train_connection_models.py --seeds 4 --models "SVM (linear)" "Logistic Regression" --tag zd60_linear "${ZD[@]}" "${TRAIN[@]}" "${NO_TTL[@]}"
step "4f. connections, zero-day: GAT, GCN" 4_classify_connections/train_connection_models.py --seeds 2 --models "E-GAT (graph)" "E-GCN (graph)" --tag zd60_gat_gcn "${ZD[@]}" "${TRAIN[@]}" "${NO_TTL[@]}"

step "5a. pruning + 8-bit"  5_edge_deployment/compress_models.py --test-start 0.6 --unseen-only --tag zd60
echo; echo "=== 5b. TensorFlow Lite (TensorFlow environment) ==="
TEST_START=0.6 UNSEEN_ONLY=1 TAG=zd60 "$TF_PYTHON" 5_edge_deployment/convert_to_tflite.py
step "5c. gateway"          5_edge_deployment/gateway_simulation.py --test-start 0.6 --unseen-only --tag zd60

step "6a. collect results"   6_results/collect_results.py
step "6b. confidence"        6_results/confidence.py
step "6c. paper figures"     6_results/paper_figures.py
step "6d. result figures"    6_results/extra_figures.py
step "7. Neo4j export"       7_neo4j/export_to_neo4j.py
step "5d. demo model"        5_edge_deployment/train_demo_model.py
step "5e. demo window"       5_edge_deployment/make_demo_window.py
step "5f. demo"              5_edge_deployment/demo.py
