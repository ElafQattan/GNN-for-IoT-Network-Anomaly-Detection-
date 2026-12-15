# 9. Live monitoring

The small device model from stage 5 works as a gateway detector, and Grafana shows what it finds, window by window.

**Comes from:** [5. Model optimization](../05_model_optimization/): the 12 KB 8-bit GraphSAGE.
**Leads to:** [10. ARM Cortex-M4F](../10_arm_cortex/): if it runs live on a laptop, the next step is a microcontroller.

## The question

Can the detector run continuously and give an operator a live view of alerts, false alarms and missed attackers?

## What we did and why

- **Replay, not live capture:** real test windows are replayed in time order, one 50,000-flow device graph every few seconds.
  - Why: the labels of recorded traffic are known, so the dashboard can also show true alerts, false alarms and missed attackers.
  - This is a replay of recorded traffic, not a capture from a live network.
- **Prometheus + Grafana:** the usual open-source pair for monitoring.
  - The detector publishes its numbers on `http://localhost:8000/metrics`.
  - Prometheus reads them every 2 s.
  - Grafana draws the dashboard, which is loaded automatically, so it needs no setup by hand.
- **The model:** `models/graphsage_devices_int8.pt`, trained on the first 60% of ToN-IoT, so every replayed window is from the zero-day test period. `-Dataset bot` replays NF-BoT-IoT-v3 (stage 8) instead.

![Grafana dashboard](../figures/grafana_dashboard.png)

**What the dashboard shows:**
- Windows processed, recall, false-alarm rate, missed attackers, false alarms, and model time per window.
- Attackers vs alerts in each window, and devices and links per window.
- A table of the devices flagged right now (IP, probability, ground truth).
- Running totals, and model time with its 95th percentile.

## Results

Measured during our replay: laptop CPU, one window per second, 43 windows of 17 to 49 devices.
- Model time per window: median **2.5 ms**, 95th percentile 8.5 ms, one slow window at 109 ms.
- Every alert is also written to `results/live_alerts_<dataset>.csv`.
- Stage 5 has the full gateway timing on all test windows, graph building included.

## Conclusion → next stage

The 12 KB model keeps up with the traffic with a lot of time to spare. So the next step is to try it on a much smaller device: a microcontroller with 32 KB RAM (stage 10).

## Files

| File | What it does |
|---|---|
| `live_detector.py` | Replays the windows, runs the model, publishes metrics, writes alerts |
| `prometheus.yml` | Prometheus reads the detector every 2 s |
| `grafana/provisioning/` | The Prometheus data source and the dashboard, loaded automatically |
| `grafana/dashboards/gnn_ids.json` | The dashboard |
| `start_monitoring.ps1` | Starts all three with one command; the first time it downloads Prometheus 3.17.0 and Grafana 13.4.0 into `tools/` |

## Run

```powershell
powershell -ExecutionPolicy Bypass -File 09_live_monitoring/start_monitoring.ps1 -Dataset ton -Interval 2
# open http://localhost:3000/d/gnn-ids  (no login).  Ctrl+C stops all.
```

On Linux or macOS:
1. Start `prometheus --config.file=09_live_monitoring/prometheus.yml`.
2. Start Grafana with `GF_PATHS_PROVISIONING=09_live_monitoring/grafana/provisioning` and `GNN_DASHBOARDS=09_live_monitoring/grafana/dashboards`.
3. Run `python 09_live_monitoring/live_detector.py`.
