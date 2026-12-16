# Step 9: Live monitoring with Grafana

The compressed device GraphSAGE of step 5 (12 KB, 8-bit) works as a gateway detector. Real traffic windows are **replayed** in time order, one 50,000-flow device graph every few seconds. Each window's results go to **Prometheus**, and **Grafana** shows them as a live dashboard.

<p align="center"><img src="../figures/grafana_dashboard.png" width="760"></p>

This is a replay of recorded traffic, not a capture from a live network. Because the labels are known, the dashboard can also show true alerts, false alarms and missed attackers.

| File | What it does |
|---|---|
| `live_detector.py` | Replays the windows, runs the model, publishes metrics on `http://localhost:8000/metrics` and writes every alert to `results/live_alerts_<dataset>.csv` |
| `prometheus.yml` | Prometheus reads the detector every 2 s |
| `grafana/provisioning/` | The Prometheus data source and the dashboard, loaded automatically |
| `grafana/dashboards/gnn_ids.json` | The dashboard |
| `start_monitoring.ps1` | Starts all three with one command (and downloads Prometheus 3.17.0 and Grafana 13.4.0 into `tools/` the first time) |

```powershell
powershell -ExecutionPolicy Bypass -File 09_live_monitoring/start_monitoring.ps1 -Dataset ton -Interval 2
# open http://localhost:3000/d/gnn-ids  (no login).  -Dataset bot replays NF-BoT-IoT-v3 (step 8).  Ctrl+C stops all.
```

**Dashboard:**
- Windows processed, recall, false-alarm rate, missed attackers, false alarms, and model time per window.
- Attackers vs alerts in each window, and devices and links per window.
- A table of the devices flagged right now (IP, probability, ground truth).
- Running totals, and model time with its 95th percentile.

**Measured during our replay** (laptop CPU, one window per second, 43 windows of 17 to 49 devices): the model time per window had a median of **2.5 ms** and a 95th percentile of 8.5 ms, with one slow window at 109 ms. Step 5 has the full gateway timing on all test windows, including graph building.

On Linux or macOS, start `prometheus --config.file=09_live_monitoring/prometheus.yml` and Grafana with `GF_PATHS_PROVISIONING=09_live_monitoring/grafana/provisioning` and `GNN_DASHBOARDS=09_live_monitoring/grafana/dashboards`, then run `python 09_live_monitoring/live_detector.py`.

## Research workflow

**Purpose.** Demonstrate how model predictions can be observed operationally after inference has been optimized.

**Pipeline.** Recorded traffic windows → device graph → compressed model inference → Prometheus metrics → Grafana dashboard and alert log.

**Scope.** This workflow replays recorded traffic in time order; it should not be described as a live production-network capture. The dashboard's known labels allow replay-time alert and false-alarm summaries.

**Artifacts.** Dashboard configuration stays under `grafana/` and generated alert CSVs use the existing shared `results/` location. No monitoring code or configuration is changed here.


## Methodology hand-off

- **Input:** model predictions and the traffic/replay stream supported by the existing implementation.
- **Processing:** run the monitoring workflow and inspect the displayed detections and telemetry.
- **Evidence:** use the screenshots, logs, and result files referenced above to document what the dashboard demonstrates.
- **Scope:** the current workflow replays recorded traffic; describe it as replay-based monitoring rather than a live packet capture unless the implementation is changed and validated.
- **Related stage:** [ARM Cortex deployment](../10_arm_cortex/README.md) documents the embedded inference path.

Existing scripts and output paths are unchanged.