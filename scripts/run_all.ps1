# run_all.ps1 - every step of the README, in the same order and with the settings we used.
# Run from the repository root:   powershell -File scripts\run_all.ps1 -Zip path\to\NF-ToN-IoT-v3.zip
# Steps 1-2, 6 and 7 take hours on a laptop CPU; the results of our runs are already in results/.
param([Parameter(Mandatory = $true)][string]$Zip, [string]$TfPython = "python")
$ErrorActionPreference = "Stop"
function Step($name, $cmd) { Write-Host "`n=== $name ===" ; & python @cmd ; if ($LASTEXITCODE) { throw "failed: $name" } }

$noTtl = @("--drop-features", "MIN_TTL", "MAX_TTL")
$train = @("--epochs", "30", "--patience", "5")
$zd    = @("--protocols", "temporal", "--val-mode", "train_windows", "--test-start", "0.6", "--unseen-only")

Step "1. prepare the dataset"  @("src/prepare_nf_ton_iot.py", $Zip)
Step "2a. data audit"          @("src/audit_data.py", $Zip)
Step "2b. TTL check"           @("src/ttl_shortcut.py")
Step "3. device graphs"        @("src/node_dataset.py")

Step "4a. devices, known attacks"  @("src/node_classification.py", "--protocols", "random", "--tag", "known")
Step "4b. devices, zero-day"       @("src/node_classification.py", "--protocols", "temporal", "--test-start", "0.6", "--unseen-only", "--tag", "zd60")
Step "5. training curves"          @("src/training_curves.py")

Step "6a. connections, known: RF, RF+graph, MLP, GraphSAGE" (@("src/nf_temporal_gnn.py", "--protocols", "random", "--seeds", "4", "--tag", "no_ttl_random_long") + $train + $noTtl)
Step "6b. connections, known: SVM, LR" (@("src/nf_temporal_gnn.py", "--protocols", "random", "--seeds", "4", "--models", "SVM (linear)", "Logistic Regression", "--tag", "real_linear") + $train + $noTtl)
Step "6c. connections, known: GAT, GCN" (@("src/nf_temporal_gnn.py", "--protocols", "random", "--seeds", "1", "--models", "E-GAT (graph)", "E-GCN (graph)", "--tag", "real_random_gat_gcn") + $train + $noTtl)
Step "6d. connections, zero-day: RF, RF+graph, MLP, GraphSAGE" (@("src/nf_temporal_gnn.py", "--seeds", "4", "--tag", "zd60") + $zd + $train + $noTtl)
Step "6e. connections, zero-day: SVM, LR" (@("src/nf_temporal_gnn.py", "--seeds", "4", "--models", "SVM (linear)", "Logistic Regression", "--tag", "zd60_linear") + $zd + $train + $noTtl)
Step "6f. connections, zero-day: GAT, GCN" (@("src/nf_temporal_gnn.py", "--seeds", "2", "--models", "E-GAT (graph)", "E-GCN (graph)", "--tag", "zd60_gat_gcn") + $zd + $train + $noTtl)

Step "7. pruning + 8-bit"  @("src/edge_real.py", "--test-start", "0.6", "--unseen-only", "--tag", "zd60")
Write-Host "`n=== 8. TensorFlow Lite (TensorFlow environment) ==="
$env:TEST_START = "0.6"; $env:UNSEEN_ONLY = "1"; $env:TAG = "zd60"
& $TfPython src/tflite_edge.py ; if ($LASTEXITCODE) { throw "failed: TensorFlow Lite" }
Step "9. gateway"          @("src/edge_demo.py", "--test-start", "0.6", "--unseen-only", "--tag", "zd60")

Step "10a. collect results"   @("src/build_final_results.py")
Step "10b. confidence"        @("src/confidence_scores.py")
Step "11a. paper figures"     @("src/paper_figures.py")
Step "11b. result figures"    @("src/results_figures.py")
Step "12. Neo4j export"       @("src/neo4j_export.py")
Step "13a. demo model"        @("src/train_demo_model.py")
Step "13b. demo window"       @("src/make_example.py")
Step "13c. demo"              @("src/demo_graphsage.py")
