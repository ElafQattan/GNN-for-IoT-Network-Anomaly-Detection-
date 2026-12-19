# run_all.ps1 - the 7 steps of the README in order, with the settings we used (same commands as run_all.sh).
# Run from the repository root:
#   powershell -File scripts\run_all.ps1 -Zip path\to\NF-ToN-IoT-v3.zip -BotZip path\to\NF-BoT-IoT-v3.zip [-TfPython python-with-tensorflow]
# Steps 2, 4, 5 and 6 take hours on a laptop CPU; the results of our runs are already in every step's results/ folder.
param([Parameter(Mandatory = $true)][string]$Zip, [Parameter(Mandatory = $true)][string]$BotZip, [string]$TfPython = "python")
$ErrorActionPreference = "Stop"
function Step($name, $cmd) { Write-Host "`n=== $name ===" ; & python @cmd ; if ($LASTEXITCODE) { throw "failed: $name" } }
$TON = "data_raw/nf-ton-iot-v3"; $BOT = "data_raw/nf-bot-iot-v3"
$NO_TTL = @("--drop-features", "MIN_TTL", "MAX_TTL")
$TRAIN = @("--epochs", "30", "--patience", "5")
$ZD = @("--protocols", "temporal", "--val-mode", "train_windows", "--test-start", "0.6", "--unseen-only")

# 1. Synthetic network
Step "1a. synthetic network" @("1_synthetic_network/build_network.py")
Step "1b. GCN/GAT vs RF/SVM" @("1_synthetic_network/train_and_compare.py")
Step "1c. synthetic figures" @("1_synthetic_network/synthetic_figures.py")
Step "1d. all real-data models on the synthetic network" @("1_synthetic_network/more_synthetic_models.py")

# 2. Real-world data preparation (NF-ToN-IoT-v3, and NF-BoT-IoT-v3 for the new-network test)
Step "2a. prepare NF-ToN-IoT-v3" @("2_data_preparation/prepare_dataset.py", $Zip)
Step "2b. ports for the entropy" @("2_data_preparation/prepare_dataset.py", $Zip, "--ports-only")
Step "2c. data check" @("2_data_preparation/check_data.py", $Zip)
Step "2d. TTL check" @("2_data_preparation/check_ttl.py")
Step "2e. device graphs" @("2_data_preparation/build_device_graphs.py")
Step "2f. leakage audit" @("2_data_preparation/check_leakage.py")
Step "2g. heterophily" @("2_data_preparation/check_heterophily.py")
Step "2h. prepare NF-BoT-IoT-v3" @("2_data_preparation/prepare_dataset.py", $BotZip, "$BOT/nf_bot_iot_v3_cache.npz")
Step "2i. BoT-IoT device graphs" @("2_data_preparation/build_device_graphs.py", "--cache", "$BOT/nf_bot_iot_v3_cache.npz", "--out", "$BOT/node_graphs.npz")
Step "2j. connection features (edge-aware GNN)" @("2_data_preparation/build_edge_features.py", $Zip)

# 3. Entropy feature engineering (results of the entropy runs are saved in 3_entropy_features/results)
Step "3a. entropy, ToN-IoT" @("3_entropy_features/add_entropy_features.py")
Step "3b. entropy, BoT-IoT" @("3_entropy_features/add_entropy_features.py", "--cache", "$BOT/nf_bot_iot_v3_cache.npz", "--graphs", "$BOT/node_graphs.npz", "--out", "$BOT/node_graphs_entropy.npz")
Step "3c. leakage audit of the entropy features" @("2_data_preparation/check_leakage.py", "--tag", "_entropy", "--graphs", "$TON/node_graphs_entropy.npz")
Step "3d. all models with entropy, zero-day" @("4_device_detection/graph_ablation.py", "--tag", "zd60_entropy", "--protocols", "random", "temporal", "--test-start", "0.6", "--unseen-only", "--gnns", "sage", "sep", "--null-graphs", "rewired", "--graphs", "$TON/node_graphs_entropy.npz")
Step "3e. all models with entropy, new network" @("4_device_detection/cross_dataset_devices.py", "--tag", "_entropy", "--ton", "$TON/node_graphs_entropy.npz", "--bot", "$BOT/node_graphs_entropy.npz")

# 4. Compromised-device detection
Step "4a. devices, known attacks" @("4_device_detection/train_device_models.py", "--protocols", "random", "--tag", "known")
Step "4b. devices, zero-day" @("4_device_detection/train_device_models.py", "--protocols", "temporal", "--test-start", "0.6", "--unseen-only", "--tag", "zd60")
Step "4c. training curves" @("4_device_detection/training_curves.py")
Step "4d. graph ablation + XGBoost" @("4_device_detection/graph_ablation.py", "--tag", "zd60", "--protocols", "random", "temporal", "--test-start", "0.6", "--unseen-only")
Step "4e. without shortcut candidates" @("4_device_detection/graph_ablation.py", "--tag", "zd60_noshortcut", "--protocols", "temporal", "--test-start", "0.6", "--unseen-only", "--null-graphs", "--drop-features", "RETRANSMITTED_OUT_BYTES", "RETRANSMITTED_OUT_PKTS", "RETRANSMITTED_IN_BYTES", "RETRANSMITTED_IN_PKTS", "DNS_TTL_ANSWER", "ICMP_TYPE", "ICMP_IPV4_TYPE")
Step "4f. new network (ToN -> BoT)" @("4_device_detection/cross_dataset_devices.py")
Step "4g. hybrid models" @("4_device_detection/hybrid_model.py")
Step "4h. naming the attack type, anomaly detection" @("4_device_detection/multiclass_and_anomaly.py")
Step "4i. edge-aware GNN, zero-day (thresholds 0.5 / validation / LOAO)" @("4_device_detection/train_edge_aware_gnn.py")
Step "4j. edge-aware GNN, known attacks" @("4_device_detection/train_edge_aware_gnn.py", "--models", "edge", "--protocol", "random", "--tag", "random")
Step "4k. log features, unweighted loss" @("4_device_detection/train_edge_aware_gnn.py", "--log-features", "--class-weight-power", "0", "--no-loao", "--tag", "zd60_log")
Step "4l. tabular baselines with the same thresholds" @("4_device_detection/threshold_baselines.py")

# 5. Connection classification
Step "5a. connections, known: RF, RF+graph, MLP, GraphSAGE" (@("5_connection_classification/train_connection_models.py", "--protocols", "random", "--seeds", "4", "--tag", "no_ttl_random_long") + $TRAIN + $NO_TTL)
Step "5b. connections, known: SVM, LR" (@("5_connection_classification/train_connection_models.py", "--protocols", "random", "--seeds", "4", "--models", "SVM (linear)", "Logistic Regression", "--tag", "real_linear") + $TRAIN + $NO_TTL)
Step "5c. connections, known: GAT, GCN" (@("5_connection_classification/train_connection_models.py", "--protocols", "random", "--seeds", "1", "--models", "E-GAT (graph)", "E-GCN (graph)", "--tag", "real_random_gat_gcn") + $TRAIN + $NO_TTL)
Step "5d. connections, zero-day: RF, RF+graph, MLP, GraphSAGE" (@("5_connection_classification/train_connection_models.py", "--seeds", "4", "--tag", "zd60") + $ZD + $TRAIN + $NO_TTL)
Step "5e. connections, zero-day: SVM, LR" (@("5_connection_classification/train_connection_models.py", "--seeds", "4", "--models", "SVM (linear)", "Logistic Regression", "--tag", "zd60_linear") + $ZD + $TRAIN + $NO_TTL)
Step "5f. connections, zero-day: GAT, GCN" (@("5_connection_classification/train_connection_models.py", "--seeds", "2", "--models", "E-GAT (graph)", "E-GCN (graph)", "--tag", "zd60_gat_gcn") + $ZD + $TRAIN + $NO_TTL)

# 6. Evaluation and optimization
Step "6a. pruning + 8-bit" @("6_evaluation_optimization/compress_models.py", "--test-start", "0.6", "--unseen-only", "--tag", "zd60")
Write-Host "`n=== 6b. TensorFlow Lite (TensorFlow environment) ==="
$env:TEST_START = "0.6"; $env:UNSEEN_ONLY = "1"; $env:TAG = "zd60"
& $TfPython 6_evaluation_optimization/convert_to_tflite.py ; if ($LASTEXITCODE) { throw "failed: TensorFlow Lite" }
Step "6c. gateway" @("6_evaluation_optimization/gateway_simulation.py", "--test-start", "0.6", "--unseen-only", "--tag", "zd60")
Step "6d. 12 KB device model" @("6_evaluation_optimization/train_demo_model.py")
Step "6e. compress every device model" @("6_evaluation_optimization/compress_device_models.py")
Step "6f. collect results" @("6_evaluation_optimization/collect_results.py")
Step "6g. confidence" @("6_evaluation_optimization/confidence.py")
Step "6h. main figures" @("6_evaluation_optimization/main_figures.py")
Step "6i. result figures" @("6_evaluation_optimization/extra_figures.py")
Step "6j. zero-day figures" @("6_evaluation_optimization/zero_day_figures.py")
Step "6k. Neo4j export" @("6_evaluation_optimization/neo4j/export_to_neo4j.py")
Step "6l. cloud vs edge cost" @("6_evaluation_optimization/cost_scenario.py")

# 7. Edge deployment and monitoring
Step "7a. demo window" @("7_edge_deployment/make_demo_window.py")
Step "7b. demo" @("7_edge_deployment/demo.py")
Step "7c. ARM export" @("7_edge_deployment/arm_cortex/export_model_c.py")
# 7d. build and flash 7_edge_deployment/arm_cortex/keil/gnn_tm4c.uvprojx in Keil, then:
#     python 7_edge_deployment/arm_cortex/check_board_output.py --port COM7
# 7e. live monitoring (interactive): powershell -File 7_edge_deployment/live_monitoring/start_monitoring.ps1
