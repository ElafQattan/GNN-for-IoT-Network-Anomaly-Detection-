# run_all.ps1 - every step of the README, folder by folder and with the settings we used.
# Run from the repository root:   powershell -File scripts\run_all.ps1 -Zip path\to\NF-ToN-IoT-v3.zip
# Steps 2, 4 and 5a take hours on a laptop CPU; the results of our runs are already in results/.
param([Parameter(Mandatory = $true)][string]$Zip, [string]$TfPython = "python", [string]$BotZip = "")
$ErrorActionPreference = "Stop"
function Step($name, $cmd) { Write-Host "`n=== $name ===" ; & python @cmd ; if ($LASTEXITCODE) { throw "failed: $name" } }

$noTtl = @("--drop-features", "MIN_TTL", "MAX_TTL")
$train = @("--epochs", "30", "--patience", "5")
$zd    = @("--protocols", "temporal", "--val-mode", "train_windows", "--test-start", "0.6", "--unseen-only")

Step "1a. synthetic network"      @("01_synthetic_network/build_network.py")
Step "1b. GCN/GAT vs RF/SVM"       @("01_synthetic_network/train_and_compare.py")
Step "1c. synthetic figures"       @("01_synthetic_network/synthetic_figures.py")

Step "2a. prepare the dataset"  @("02_real_data/prepare_dataset.py", $Zip)
Step "2b. data check"          @("02_real_data/check_data.py", $Zip)
Step "2c. TTL check"           @("02_real_data/check_ttl.py")
Step "2d. device graphs"        @("02_real_data/build_device_graphs.py")
Step "2e. leakage audit"        @("02_real_data/check_leakage.py")
Step "2f. heterophily"         @("02_real_data/check_heterophily.py")

Step "3a. devices, known attacks"  @("03_find_hacked_devices/train_device_models.py", "--protocols", "random", "--tag", "known")
Step "3b. devices, zero-day"       @("03_find_hacked_devices/train_device_models.py", "--protocols", "temporal", "--test-start", "0.6", "--unseen-only", "--tag", "zd60")
Step "3c. training curves"          @("03_find_hacked_devices/training_curves.py")
Step "3d. graph ablation + XGBoost" @("03_find_hacked_devices/graph_ablation.py", "--tag", "zd60", "--protocols", "random", "temporal", "--test-start", "0.6", "--unseen-only")
Step "3e. without shortcut candidates" @("03_find_hacked_devices/graph_ablation.py", "--tag", "zd60_noshortcut", "--protocols", "temporal", "--test-start", "0.6", "--unseen-only", "--null-graphs", "--drop-features", "RETRANSMITTED_OUT_BYTES", "RETRANSMITTED_OUT_PKTS", "RETRANSMITTED_IN_BYTES", "RETRANSMITTED_IN_PKTS", "DNS_TTL_ANSWER", "ICMP_TYPE", "ICMP_IPV4_TYPE")

Step "4a. connections, known: RF, RF+graph, MLP, GraphSAGE" (@("04_classify_connections/train_connection_models.py", "--protocols", "random", "--seeds", "4", "--tag", "no_ttl_random_long") + $train + $noTtl)
Step "4b. connections, known: SVM, LR" (@("04_classify_connections/train_connection_models.py", "--protocols", "random", "--seeds", "4", "--models", "SVM (linear)", "Logistic Regression", "--tag", "real_linear") + $train + $noTtl)
Step "4c. connections, known: GAT, GCN" (@("04_classify_connections/train_connection_models.py", "--protocols", "random", "--seeds", "1", "--models", "E-GAT (graph)", "E-GCN (graph)", "--tag", "real_random_gat_gcn") + $train + $noTtl)
Step "4d. connections, zero-day: RF, RF+graph, MLP, GraphSAGE" (@("04_classify_connections/train_connection_models.py", "--seeds", "4", "--tag", "zd60") + $zd + $train + $noTtl)
Step "4e. connections, zero-day: SVM, LR" (@("04_classify_connections/train_connection_models.py", "--seeds", "4", "--models", "SVM (linear)", "Logistic Regression", "--tag", "zd60_linear") + $zd + $train + $noTtl)
Step "4f. connections, zero-day: GAT, GCN" (@("04_classify_connections/train_connection_models.py", "--seeds", "2", "--models", "E-GAT (graph)", "E-GCN (graph)", "--tag", "zd60_gat_gcn") + $zd + $train + $noTtl)

Step "5a. pruning + 8-bit"  @("05_model_optimization/compress_models.py", "--test-start", "0.6", "--unseen-only", "--tag", "zd60")
Write-Host "`n=== 5b. TensorFlow Lite (TensorFlow environment) ==="
$env:TEST_START = "0.6"; $env:UNSEEN_ONLY = "1"; $env:TAG = "zd60"
& $TfPython 05_model_optimization/convert_to_tflite.py ; if ($LASTEXITCODE) { throw "failed: TensorFlow Lite" }
Step "5c. gateway"          @("05_model_optimization/gateway_simulation.py", "--test-start", "0.6", "--unseen-only", "--tag", "zd60")

Step "6a. collect results"   @("06_results/collect_results.py")
Step "6b. confidence"        @("06_results/confidence.py")
Step "6c. main figures"     @("06_results/main_figures.py")
Step "6d. result figures"    @("06_results/extra_figures.py")
Step "6e. zero-day figures"  @("06_results/zero_day_figures.py")
Step "7. Neo4j export"       @("07_neo4j/export_to_neo4j.py")
Step "5d. demo model"        @("05_model_optimization/train_demo_model.py")
Step "5e. demo window"       @("05_model_optimization/make_demo_window.py")
Step "5f. demo"              @("05_model_optimization/demo.py")

if ($BotZip) {
    Step "8a. prepare NF-BoT-IoT-v3"   @("02_real_data/prepare_dataset.py", $BotZip, "data_raw/nf-bot-iot-v3/nf_bot_iot_v3_cache.npz")
    Step "8b. BoT-IoT device graphs"  @("02_real_data/build_device_graphs.py", "--cache", "data_raw/nf-bot-iot-v3/nf_bot_iot_v3_cache.npz", "--out", "data_raw/nf-bot-iot-v3/node_graphs.npz")
    Step "8c. cross-dataset test"     @("08_cross_dataset/cross_dataset_devices.py")
}
Step "10. ARM export"         @("10_arm_cortex/export_model_c.py")
# Entropy features + hybrid (need the ports file, see 02_real_data and 03_find_hacked_devices READMEs):
#   add_entropy_features.py for ToN and BoT, then 03_find_hacked_devices/hybrid_model.py
# 9 (live monitoring with Grafana) is interactive:  powershell -File 09_live_monitoring/start_monitoring.ps1
