# GNN for IoT Network Anomaly Detection: Zero-Day Attacks

Code and results for our ICAISC 2027 paper *"Can Graph Neural Networks Detect Zero-Day Attacks on IoT Devices? A Study on Real Smart-City Traffic"*.

We train graph neural networks (GCN, GAT, GraphSAGE) on the first 60% of a real IoT traffic capture and test them on the last 40%, which contains attack types the models never saw. We compare them with four classical models (MLP, Random Forest, linear SVM, logistic regression) and then compress the best GNN for an IoT gateway.

<p align="center"><img src="figures/fig_overview.png" width="460"></p>

## Results in short

| | Best GNN | Random Forest |
|---|---|---|
| Compromised devices found (zero-day) | GraphSAGE: 70% | 17% |
| Attack connections found (zero-day) | GCN: 90.6% | 79.3% |
| Model size after compression | GraphSAGE: 40 KB | 85.2 MB |

The Random Forest is the best model on attack types it has seen before. On new attack types, the GNNs find many more of them.

## Quick demo (no dataset needed)

```bash
pip install -r requirements.txt
python src/demo_graphsage.py
```
```
Window 502: 724 devices, 5 sending zero-day attacks
GraphSAGE, 8-bit weights, 10.1 ms on one CPU

  zero-day attackers found : 5 of 5
  false alarms             : 2 of 719 normal devices
```
The demo runs our compressed GraphSAGE on one real 16-minute window from the test period ([`examples/sample_window.npz`](examples/)).

---

## Running the project step by step

All results of our runs are already saved in [`results/`](results/) (training logs in [`results/logs/`](results/logs/)), so you can check any step without running it. To run everything at once: [`scripts/run_all.ps1`](scripts/run_all.ps1) (Windows) or [`scripts/run_all.sh`](scripts/run_all.sh) (Linux/macOS). The step numbers below match those scripts.

**Setup.** Python 3.10, CPU only. Run every command from the repository root.
```bash
pip install -r requirements.txt           # PyTorch, PyTorch Geometric, scikit-learn, ...
pip install -r requirements-tflite.txt    # only for step 8, in a separate environment
```

### Step 1. Prepare the dataset

We use NF-ToN-IoT-v3 (download instructions: [`data/README.md`](data/README.md)).
```bash
python src/prepare_nf_ton_iot.py path/to/NF-ToN-IoT-v3.zip
```
```
Saved 27,520,260 flows x 46 features -> data_raw/nf-ton-iot-v3/nf_ton_iot_v3_cache.npz
Unique IPs: 19,555
Time span : 144.6 hours
```
39% of the flows are attacks, spread over nine attack types.

### Step 2. Check the data

```bash
python src/audit_data.py path/to/NF-ToN-IoT-v3.zip
python src/ttl_shortcut.py
```
```
missing     : 0 values in 0 features
unique feature vectors: 4,046,898 of 27,520,260 (85.3% of rows are repeats of an earlier row)
[random split, seed 0] test flows whose exact features also occur in TRAIN: 85.9%

random    TTL-only depth-3 tree: MCC = 0.674
```
What we learned:
- The data has no missing or broken values.
- 85% of the flows are repeats. With a random split, most test flows also appear in training, so random-split scores look better than they really are. This is why we test on a later time period.
- The TTL field alone gives MCC 0.674, because it identifies the attackers' machines rather than the attack. We remove TTL from all models.

Full output: [`results/data_audit.txt`](results/data_audit.txt), [`results/ttl_shortcut.txt`](results/ttl_shortcut.txt).

### Step 3. Build the device graphs

```bash
python src/node_dataset.py
```
```
node_graphs.npz: 59,951 devices in 551 windows, 92 features, 2.94% attack-sending, 74,999 links
```
The traffic is cut into 551 windows of 50,000 flows (about 16 minutes each). In every window, each IP address is a node and two nodes are linked if they exchanged traffic. A node is labelled "attacker" if it sent attack traffic in that window. Below is one real window:

<p align="center"><img src="figures/fig_graph.png" width="460"></p>

### Step 4. Find the attacking devices (node classification)

```bash
python src/node_classification.py --protocols random --tag known                                 # known attacks
python src/node_classification.py --protocols temporal --test-start 0.6 --unseen-only --tag zd60  # zero-day
```
For the zero-day test, the models train on the first 60% of the windows and are tested on the last 40%. Attack types already seen in training are not scored, so only new attack types count.

<p align="center"><img src="figures/fig_timeline.png" width="460"></p>

Output of the zero-day run (4 seeds; other columns removed here; `fpr` = false alarm rate):
```
=== DEVICE CLASSIFICATION, temporal split (mean +/- std over seeds) ===
                      accuracy          mcc           fpr
                          mean      mean    std     mean
GCN                      0.937     0.261  0.024    0.058
GAT                      0.925     0.269  0.093    0.072
GraphSAGE                0.972     0.441  0.052    0.024
MLP                      0.977     0.478  0.027    0.019
Random Forest            0.989     0.372  0.196    0.000
SVM (linear)             0.970     0.412  0.039    0.026
Logistic Regression      0.971     0.427  0.035    0.026
```
The Random Forest has the highest accuracy but finds only 17% of the attackers, because only 1.4% of the test devices are attacking. We therefore compare models by MCC, which is high only when a model finds the attackers and also raises few false alarms.

<p align="center"><img src="figures/fig_confusion.png" width="460"></p>

Full log: [`results/logs/log_node_zd60.txt`](results/logs/log_node_zd60.txt).

### Step 5. Training curves

```bash
python src/training_curves.py      # about 3 minutes
```
This retrains the device models for 300 epochs and records the loss and MCC after every epoch. The dot shows the epoch that early stopping keeps.

<p align="center"><img src="figures/training_curves.png" width="800"></p>

| Model | Epoch kept | Training loss | Validation loss | Validation MCC | Zero-day MCC |
|---|---|---|---|---|---|
| GraphSAGE | 187 | 0.021 | 0.041 | 0.849 | 0.434 |
| GAT | 157 | 0.095 | 0.133 | 0.594 | 0.240 |
| GCN | 287 | 0.124 | 0.164 | 0.602 | 0.242 |
| MLP | 193 | 0.032 | 0.037 | 0.817 | 0.449 |

Training and validation loss stay close, so the models do not overfit. MCC drops from about 0.85 on validation to about 0.44 on zero-day attacks, which shows how much harder new attack types are.

### Step 6. Classify single connections (edge classification)

```bash
python src/nf_temporal_gnn.py --seeds 4 --tag zd60 --protocols temporal --val-mode train_windows \
       --test-start 0.6 --unseen-only --epochs 30 --patience 5 --drop-features MIN_TTL MAX_TTL
```
Here every connection is classified, using the graph around it. This step has six runs (known and zero-day; the run scripts list them all) and takes several hours. While training, it prints one line per epoch and stops when the validation loss has not improved for 5 epochs:
```
  training E-GNN (graph)...
    epoch 01 | train 0.4140 | val 0.3143 | 88s
    epoch 02 | train 0.2751 | val 0.2636 | 87s
    ...
    epoch 08 | train 0.1891 | val 0.2206 | 88s      # lowest validation loss: this model is kept
    ...
    epoch 13 | train 0.1449 | val 0.2491 | 89s      # 5 epochs without improvement: training stops
```
Results on zero-day connections:

| Model | MCC | Attacks found | Alerts correct |
|---|---|---|---|
| GCN | 0.777 | 90.6% | 87.4% |
| GraphSAGE | 0.676 | 74.8% | 89.8% |
| GAT | 0.566 | 64.6% | 86.4% |
| Random Forest | 0.773 | 79.3% | 95.9% |
| Logistic regression | 0.685 | 81.0% | 86.3% |
| Linear SVM | 0.664 | 77.8% | 86.6% |
| MLP | 0.656 | 71.5% | 90.3% |

<p align="center"><img src="figures/fig_mcc.png" width="460"></p>

Full logs: [`results/logs/`](results/logs/) (`log_flow_*.txt`).

### Step 7. Make the model smaller: pruning and 8-bit weights

```bash
python src/edge_real.py --test-start 0.6 --unseen-only --tag zd60
```
```
        model               variant   mcc        KB
E-GNN (graph)            dense FP32 0.583   172.758
E-GNN (graph)                  INT8 0.582   119.959
E-GNN (graph)     pruned 70% + INT8 0.661    39.873
E-GNN (graph)     pruned 90% + INT8 0.550    14.147
Random Forest 100 trees, depth full 0.759 87292.868
Random Forest     10 trees, depth 8 0.703   253.696
```
Pruning removes the 70% smallest weights. Quantization stores each remaining weight as an 8-bit number, q = round(w / s) with s = max|w| / 127. The GraphSAGE model goes from 173 KB to 40 KB and does not lose MCC.

<p align="center"><img src="figures/edge_tradeoff.png" width="560"></p>

### Step 8. Convert to TensorFlow Lite

```bash
TEST_START=0.6 UNSEEN_ONLY=1 TAG=zd60 python src/tflite_edge.py      # TensorFlow environment
```
| Model | Format | Size | MCC (devices, zero-day) |
|---|---|---|---|
| GCN | TFLite, 8-bit weights | 9.7 KB | 0.323 |
| GAT | TFLite, 8-bit weights | 18.8 KB | 0.207 |

The converted models are in [`models/`](models/) and give the same MCC as before conversion.

### Step 9. Run on a simulated gateway

```bash
python src/edge_demo.py --test-start 0.6 --unseen-only --tag zd60
```
```
SIMULATED SMART-CITY GATEWAY (1 CPU core, compressed E-GNN; time = graph building + inference)
  model size                      : 39.9 KB
  test windows processed          : 221 (11,008,104 flows)
  processing time per window      : median 84 ms, max 162 ms
  real-time factor (arrival/proc) : median 4,461x, worst 39.6x  (>1 = keeps up)
```
The 40 KB model processes the test traffic in time order. Even in the busiest window it is 39.6 times faster than the traffic arrives.

<p align="center"><img src="figures/gateway_speed.png" width="560"></p>

### Step 10. Collect the results and measure confidence

```bash
python src/build_final_results.py
python src/confidence_scores.py
```
The first script merges all runs into the `results/*_final.csv` files. The second computes 95% confidence intervals over the seeds and checks how confident each model is (zero-day test, devices):
```
=== temporal: confidence (mean over seeds) ===
                     conf_correct  conf_wrong  p_attackers  p_normal    ece
GraphSAGE                   0.993       0.857        0.686     0.027  0.017
MLP                         0.993       0.812        0.682     0.021  0.012
Random Forest               0.995       0.775        0.284     0.004  0.005
```
`p_attackers` is the average attack probability a model gives to the real attackers. GraphSAGE gives them 0.69 on average, while the Random Forest gives only 0.28, which is why it misses most of them. `ece` is the calibration error: a value close to 0 means the probabilities can be trusted.

Each dot below is one seed:

<p align="center"><img src="figures/mcc_spread.png" width="800"></p>

### Step 11. Draw the figures

```bash
python src/paper_figures.py      # figures/fig_*.png (the paper figures)
python src/results_figures.py    # figures/mcc_spread.png, edge_tradeoff.png, gateway_speed.png
```
These two scripts only read `results/`, so they run in seconds without the dataset.

### Step 12. Export a graph to Neo4j

```bash
python src/neo4j_export.py
```
```
neo4j/: window 504, 278 devices (3 attack-sending: ['Backdoor']), 297 links
```
Import [`neo4j/import.cypher`](neo4j/import.cypher) into Neo4j, then show every attacker and the devices it talked to:
```cypher
MATCH (a:Attacker)-[r:TALKS_TO]-(v:Device) RETURN a, r, v
```

### Step 13. Build the demo model

```bash
python src/train_demo_model.py   # -> models/graphsage_devices_int8.pt
python src/make_example.py       # -> examples/sample_window.npz
python src/demo_graphsage.py
```
The demo window is the test window with the most devices sending new attack types. It was chosen without looking at any model's output.

---

## Files

```
src/        code for every step above
results/    all result files and training logs
figures/    all figures
models/     GraphSAGE 8-bit (PyTorch), GCN and GAT (TensorFlow Lite)
examples/   one real test window for the demo
neo4j/      one window as a Neo4j graph
scripts/    run_all.ps1 / run_all.sh: steps 1-13 in order
data/       how to get the dataset (not included, about 5.5 GB)
```

## Limitations

All results come from one testbed. The connection-level GCN and GAT use two seeds instead of four. Speed was measured on a laptop CPU, not on real IoT hardware.

## Authors

Jana Wasfi and Elaf Qattan, supervised by Dr. Wael Alheadary. College of Computer Science and Engineering, Taibah University, Madinah, Saudi Arabia.

## License

Code: MIT ([`LICENSE`](LICENSE)). The NF-ToN-IoT-v3 dataset belongs to its authors; please cite it if you use it.
