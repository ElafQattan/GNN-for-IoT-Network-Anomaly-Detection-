#!/usr/bin/env bash
# run_all.sh - every step of the README, in the same order and with the settings we used.
# Run from the repository root:   bash scripts/run_all.sh path/to/NF-ToN-IoT-v3.zip [python-with-tensorflow]
# Steps 1-2, 6 and 7 take hours on a laptop CPU; the results of our runs are already in results/.
set -euo pipefail
ZIP="$1"; TF_PYTHON="${2:-python}"
NO_TTL=(--drop-features MIN_TTL MAX_TTL)
TRAIN=(--epochs 30 --patience 5)
ZD=(--protocols temporal --val-mode train_windows --test-start 0.6 --unseen-only)
step() { echo; echo "=== $1 ==="; shift; python "$@"; }

step "1. prepare the dataset"  src/prepare_nf_ton_iot.py "$ZIP"
step "2a. data audit"          src/audit_data.py "$ZIP"
step "2b. TTL check"           src/ttl_shortcut.py
step "3. device graphs"        src/node_dataset.py

step "4a. devices, known attacks"  src/node_classification.py --protocols random --tag known
step "4b. devices, zero-day"       src/node_classification.py --protocols temporal --test-start 0.6 --unseen-only --tag zd60
step "5. training curves"          src/training_curves.py

step "6a. connections, known: RF, RF+graph, MLP, GraphSAGE" src/nf_temporal_gnn.py --protocols random --seeds 4 --tag no_ttl_random_long "${TRAIN[@]}" "${NO_TTL[@]}"
step "6b. connections, known: SVM, LR" src/nf_temporal_gnn.py --protocols random --seeds 4 --models "SVM (linear)" "Logistic Regression" --tag real_linear "${TRAIN[@]}" "${NO_TTL[@]}"
step "6c. connections, known: GAT, GCN" src/nf_temporal_gnn.py --protocols random --seeds 1 --models "E-GAT (graph)" "E-GCN (graph)" --tag real_random_gat_gcn "${TRAIN[@]}" "${NO_TTL[@]}"
step "6d. connections, zero-day: RF, RF+graph, MLP, GraphSAGE" src/nf_temporal_gnn.py --seeds 4 --tag zd60 "${ZD[@]}" "${TRAIN[@]}" "${NO_TTL[@]}"
step "6e. connections, zero-day: SVM, LR" src/nf_temporal_gnn.py --seeds 4 --models "SVM (linear)" "Logistic Regression" --tag zd60_linear "${ZD[@]}" "${TRAIN[@]}" "${NO_TTL[@]}"
step "6f. connections, zero-day: GAT, GCN" src/nf_temporal_gnn.py --seeds 2 --models "E-GAT (graph)" "E-GCN (graph)" --tag zd60_gat_gcn "${ZD[@]}" "${TRAIN[@]}" "${NO_TTL[@]}"

step "7. pruning + 8-bit"  src/edge_real.py --test-start 0.6 --unseen-only --tag zd60
echo; echo "=== 8. TensorFlow Lite (TensorFlow environment) ==="
TEST_START=0.6 UNSEEN_ONLY=1 TAG=zd60 "$TF_PYTHON" src/tflite_edge.py
step "9. gateway"          src/edge_demo.py --test-start 0.6 --unseen-only --tag zd60

step "10a. collect results"   src/build_final_results.py
step "10b. confidence"        src/confidence_scores.py
step "11a. paper figures"     src/paper_figures.py
step "11b. result figures"    src/results_figures.py
step "12. Neo4j export"       src/neo4j_export.py
step "13a. demo model"        src/train_demo_model.py
step "13b. demo window"       src/make_example.py
step "13c. demo"              src/demo_graphsage.py
