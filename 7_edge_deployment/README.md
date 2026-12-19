# 7 · Edge deployment and monitoring

The 12 KB, 8-bit device GraphSAGE from step 6 running next to the IoT devices: a demo that needs no dataset, a live dashboard that replays real traffic, and a microcontroller.

```
PyTorch GraphSAGE ──► 8-bit, 12 KB (step 6) ──┬──► demo on one real window          demo.py
                                              ├──► Prometheus + Grafana replay      live_monitoring/
                                              └──► C99 on ARM Cortex-M4F + LCD      arm_cortex/
```

- [Files](#files)
- [Method: what runs on the board](#method-what-runs-on-the-board)
- [How to run](#how-to-run)
- [Results](#results)
- [results/ and figures/](#results-and-figures)

## Files

| Part | What it does |
|---|---|
| `demo.py` | **The demo** (no dataset needed): runs the 12 KB model on one stored real zero-day test window and prints the attackers it found |
| `make_demo_window.py` | Saves that window (`results/sample_window.npz`) from the prepared data |
| [`live_monitoring/`](live_monitoring/) | Replays real test windows through the model; Prometheus collects the results and Grafana shows them ([README](live_monitoring/README.md)) |
| [`arm_cortex/`](arm_cortex/) | The model in C99 on a Tiva C LaunchPad (TM4C123GH6PMI, ARM Cortex-M4F, 80 MHz), with an EduBase-V2 LCD; Keil project, firmware, export and check scripts ([README](arm_cortex/README.md)) |

## Method: what runs on the board

*Code: [`arm_cortex/firmware/gnn_infer.c`](arm_cortex/firmware/gnn_infer.c), [`arm_cortex/export_model_c.py`](arm_cortex/export_model_c.py).*

- `export_model_c.py` writes the int8 weights (one scale $s$ per matrix, as in step 6) and 4 real zero-day test windows as C headers. The input features are also stored as int8, with one scale per feature. It also saves the PyTorch probability of every device.
- The C code rebuilds the neighbour lists from the stored links and runs both GraphSAGE layers (92 → 64 → 2, mean aggregation, 12,098 parameters) in single-precision float. The weights stay int8 in flash; each dot product is multiplied by its matrix scale once at the end: $s \cdot \sum_j q_j x_j$.
- The DWT cycle counter times each window at 80 MHz. The board prints a report on the USB serial port, and `check_board_output.py` compares every probability and decision with PyTorch.
- `host_test.c` runs the same C code on a PC, so the check can be repeated without the board.

## How to run

No dataset and no board needed:

```bash
python 7_edge_deployment/demo.py
cd 7_edge_deployment/arm_cortex/firmware
gcc -O2 -o host_test host_test.c gnn_infer.c -lm && ./host_test      # prints PASS
```

With the board and the dashboard:

```bash
python 7_edge_deployment/arm_cortex/export_model_c.py
# build and flash 7_edge_deployment/arm_cortex/keil/gnn_tm4c.uvprojx in Keil µVision (F7, F8), then press RESET
python 7_edge_deployment/arm_cortex/check_board_output.py --port COM7
powershell -ExecutionPolicy Bypass -File 7_edge_deployment/live_monitoring/start_monitoring.ps1      # then open http://localhost:3000/d/gnn-ids
```

## Results

| Part | Result |
|---|---|
| Demo, window 502 (724 devices) | 5 of 5 zero-day attackers found, 2 false alarms out of 719 normal devices |
| Live replay (laptop CPU) | median 2.5 ms per window (replay of recorded traffic, not a live capture) |
| ARM Cortex-M4F board | **82 of 82** decisions equal to PyTorch, **40–54 ms** per window, 26.9 KB flash, 19.9 KB RAM |
| C on a PC (`host_test.c`) | PASS, largest probability difference to PyTorch 5.96e-08 |

```
window 351: 17 devices, 20 links | 3196749 cycles = 39.959 ms | found 3 of 3 attackers, 0 false alarms | same as PyTorch: 17/17
window 366: 23 devices, 23 links | 4302837 cycles = 53.785 ms | found 3 of 3 attackers, 0 false alarms | same as PyTorch: 23/23
window 373: 21 devices, 24 links | 3945033 cycles = 49.313 ms | found 3 of 3 attackers, 0 false alarms | same as PyTorch: 21/21
window 527: 21 devices, 19 links | 3917803 cycles = 48.973 ms | found 0 of 1 attackers, 0 false alarms | same as PyTorch: 21/21
RESULT: PASS (same decisions as PyTorch)
```

<p align="center"><img src="figures/grafana_dashboard.png" width="700"></p>

**Limits:** the board receives already-built device graphs (4 stored windows, at most 64 devices and 512 links each because of the 32 KB RAM). Building graphs from raw flows, the entropy-feature model and training are not done on the microcontroller. Details: [`arm_cortex/README.md`](arm_cortex/README.md).

## results/ and figures/

| File | Made by | What is in it |
|---|---|---|
| [`results/arm_reference.csv`](results/arm_reference.csv) | `arm_cortex/export_model_c.py` | PyTorch probability and decision for every device the board must reproduce |
| [`results/arm_board_output.txt`](results/arm_board_output.txt) | the board, read with `arm_cortex/check_board_output.py` | Full serial report of the board run (PASS) |
| [`results/arm_board_timing.csv`](results/arm_board_timing.csv) | `arm_cortex/check_board_output.py` | Cycles and ms per window measured on the board |
| `results/live_alerts_ton.csv` | `live_monitoring/live_detector.py` | Every alert of the replay |
| `results/sample_window.npz` | `make_demo_window.py` | One real test window (window 502) for the demo |
| `figures/grafana_dashboard.png` | screenshot of the dashboard | The live dashboard during a replay |
