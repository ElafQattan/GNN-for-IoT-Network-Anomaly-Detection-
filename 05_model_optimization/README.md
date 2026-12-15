# 5. Model optimization

Making the GNN small and fast enough to run on an IoT gateway, next to the devices it protects.

**Comes from:** [4. Classify connections](../04_classify_connections/): the GNNs detect attacks, but on a PC.
**Leads to:** [9. Live monitoring](../09_live_monitoring/) and [10. ARM Cortex-M4F](../10_arm_cortex/), which use the small device model made here.

## The question

A home or factory gateway has little memory and a weak CPU. Can a GNN fit there without losing detection, and is it fast enough to keep up with the traffic?

## What we did and why

| Technique | How it works | Why this one |
|---|---|---|
| **Pruning** (`compress_models.py`) | Sets the smallest weights of all layers to zero (global L1 pruning, 50%, 70% or 90%), trains 2 more epochs, then stores only the non-zero weights with their position | Many weights are close to zero and change little; removing them shrinks the model the most |
| **8-bit quantization** (`compression.py`) | Every weight matrix is stored as integers from -127 to 127 plus one scale `s = max\|w\| / 127`, so `w ≈ s · q` | 4 times smaller than 32-bit floats; microcontrollers compute well in 8 bits |
| **TensorFlow Lite** (`convert_to_tflite.py`) | GCN and GAT rebuilt in Keras and converted to `.tflite` | The standard format for edge devices (Android, Raspberry Pi, microcontrollers) |
| **Gateway simulation** (`gateway_simulation.py`) | Replays every test window on **one CPU core** and compares the time to process it with the time the traffic took to arrive | A gateway has to keep up with real time, not only be small |
| **Random Forest of different sizes** | 100, 25 and 10 trees, full or limited depth | The fair comparison: the best non-graph model at flow level, made as small as possible |

The model size is counted the same way for every model (`storage_bytes`): 4 bytes per float, 1 per 8-bit weight, plus 2 bytes of position for each weight kept after pruning.

## Results

**Connection model (E-GraphSAGE, stage 4), zero-day test, seed 0:**

| Variant | Size | MCC |
|---|---|---|
| Full model, 32-bit | 173 KB | 0.583 |
| 8-bit | 120 KB | 0.582 |
| Pruned 50% + 8-bit | 66 KB | 0.584 |
| **Pruned 70% + 8-bit** | **40 KB** | **0.661** |
| Pruned 90% + 8-bit | 14 KB | 0.550 |
| Random Forest, 100 trees | 85.2 MB | 0.759 |
| Random Forest, 25 trees, depth 12 | 3.1 MB | 0.764 |
| Random Forest, 10 trees, depth 8 | 254 KB | 0.703 |

![Model size against MCC](../figures/edge_tradeoff.png)

- **Pruned 70% + 8-bit is 4.3 times smaller with no loss.** Its MCC is even higher, but that is one seed, so we read it as "no loss", not as a gain.
- **At 90% the model starts to lose** (0.550), so 70% is the point we keep.
- **The Random Forest is more accurate here** (0.76), but it needs 85 MB. Even cut to 254 KB, it is still 6 times larger than the GNN.

**Gateway speed** (pruned 70% + 8-bit, one CPU core, all 221 test windows, graph building included):
- Median 84 ms per window of 50,000 flows (162 ms at most).
- In the busiest window the gateway is still **39.6 times faster** than the traffic arrives.

![Gateway speed](../figures/gateway_speed.png)

**TensorFlow Lite** (device level, zero-day): GCN 26 KB → 9.7 KB, GAT 35 KB → 18.8 KB with 8-bit weights, with almost the same MCC as the Keras model (GCN 0.323 → 0.323, GAT 0.205 → 0.207).

**Device model for the next stages** (`train_demo_model.py`): GraphSAGE with 12,098 weights, 47 KB in 32-bit and **12 KB in 8-bit**. It is used by the demo, live monitoring (stage 9) and the microcontroller (stage 10).

## Conclusion → next stage

- A GNN fits on a gateway: 40 KB for connections and 12 KB for devices, against megabytes for a Random Forest.
- It also keeps up with the traffic in real time.
- So the next step is to run it **live** (stage 9), and then on something even smaller: a **microcontroller with 32 KB RAM** (stage 10).

## Files

| File | What it does | Output |
|---|---|---|
| `compression.py` | 8-bit quantization and model size | - |
| `compress_models.py` | Pruning 50/70/90% with and without 8-bit, against Random Forests of different sizes | `results/edge_real_*.csv` |
| `convert_to_tflite.py` | GCN and GAT to TensorFlow Lite (needs `requirements-tflite.txt`) | `models/*.tflite`, `results/tflite_edge_*.csv` |
| `gateway_simulation.py` | The pruned 8-bit connection model on one CPU core, window by window | `results/edge_demo_*.csv` |
| `train_demo_model.py` | Trains and quantizes the 12 KB device model | `models/graphsage_devices_int8.pt` |
| `make_demo_window.py` | Saves one real test window | `examples/sample_window.npz` |
| `demo.py` | The demo (no dataset needed) | prints the attackers it found |

## Run

```bash
python 05_model_optimization/compress_models.py --test-start 0.6 --unseen-only --tag zd60
TEST_START=0.6 UNSEEN_ONLY=1 TAG=zd60 python 05_model_optimization/convert_to_tflite.py    # TensorFlow environment
python 05_model_optimization/gateway_simulation.py --test-start 0.6 --unseen-only --tag zd60
python 05_model_optimization/demo.py
```
