#!/usr/bin/env bash
# run_all.sh - every experiment of the paper, in order, with the exact settings we used.
# Run from the repository root:   bash scripts/run_all.sh path/to/NF-ToN-IoT-v3.zip [python-with-tensorflow]
# Steps 1-4 and 9-11 take hours on a laptop CPU; the results of our runs are already in results/.
set -euo pipefail
ZIP="$1"; TF_PYTHON="${2:-python}"
NO_TTL=(--drop-features MIN_TTL MAX_TTL)
TRAIN=(--epochs 30 --patience 5)
ZD=(--protocols temporal --val-mode train_windows --test-start 0.6 --unseen-only)
step() { echo; echo "=== $1 ==="; shift; python "$@"; }

step "0. prepare dataset"  src/prepare_nf_ton_iot.py "$ZIP"
step "1a. data audit"      src/audit_data.py "$ZIP"
step "1b. TTL shortcut"    src/ttl_shortcut.py
step "2. device graphs"    src/node_dataset.py

step "3. devices, known attacks"  src/node_classification.py --protocols random --tag known
step "4. devices, zero-day"       src/node_classification.py --protocols temporal --test-start 0.6 --unseen-only --tag zd60

step "5a. connections, known: RF, RF+graph, MLP, GraphSAGE" src/nf_temporal_gnn.py --protocols random --seeds 4 --tag no_ttl_random_long "${TRAIN[@]}" "${NO_TTL[@]}"
step "5b. connections, known: SVM, LR" src/nf_temporal_gnn.py --protocols random --seeds 4 --models "SVM (linear)" "Logistic Regression" --tag real_linear "${TRAIN[@]}" "${NO_TTL[@]}"
step "5c. connections, known: GAT, GCN" src/nf_temporal_gnn.py --protocols random --seeds 1 --models "E-GAT (graph)" "E-GCN (graph)" --tag real_random_gat_gcn "${TRAIN[@]}" "${NO_TTL[@]}"

step "6a. connections, zero-day: RF, RF+graph, MLP, GraphSAGE" src/nf_temporal_gnn.py --seeds 4 --tag zd60 "${ZD[@]}" "${TRAIN[@]}" "${NO_TTL[@]}"
step "6b. connections, zero-day: SVM, LR" src/nf_temporal_gnn.py --seeds 4 --models "SVM (linear)" "Logistic Regression" --tag zd60_linear "${ZD[@]}" "${TRAIN[@]}" "${NO_TTL[@]}"
step "6c. connections, zero-day: GAT, GCN" src/nf_temporal_gnn.py --seeds 2 --models "E-GAT (graph)" "E-GCN (graph)" --tag zd60_gat_gcn "${ZD[@]}" "${TRAIN[@]}" "${NO_TTL[@]}"

step "9. pruning + 8-bit"  src/edge_real.py --test-start 0.6 --unseen-only --tag zd60
step "10. gateway"         src/edge_demo.py --test-start 0.6 --unseen-only --tag zd60
echo; echo "=== 11. TensorFlow Lite (TensorFlow environment) ==="
TEST_START=0.6 UNSEEN_ONLY=1 TAG=zd60 "$TF_PYTHON" src/tflite_edge.py

step "7. final results"      src/build_final_results.py
step "8. confidence scores"  src/confidence_scores.py
step "12a. paper figures"    src/paper_figures.py
step "12b. result figures"   src/results_figures.py
step "13. Neo4j export"      src/neo4j_export.py
step "14a. demo model"       src/train_demo_model.py
step "14b. demo window"      src/make_example.py
step "15. training curves"   src/training_curves.py
step "demo"                  src/demo_graphsage.py
