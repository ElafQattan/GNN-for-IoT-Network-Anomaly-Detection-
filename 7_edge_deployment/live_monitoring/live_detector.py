"""
Live monitoring: replay real traffic windows through the compressed GraphSAGE and publish what
happens as Prometheus metrics, so Grafana can show it as a live dashboard.

This is a REPLAY of recorded traffic, not a capture from a live network: each 50,000-flow window
(one device graph) is processed in time order, as a gateway would do it, and the next window comes
after --interval seconds. Labels are known, so the dashboard also shows true alerts, false alarms
and missed attackers.

  --dataset ton   the zero-day test period of NF-ToN-IoT-v3 (last 40% of the traffic)
  --dataset bot   NF-BoT-IoT-v3, a network the model has never seen (see 4_device_detection)

Model: 6_evaluation_optimization/models/graphsage_devices_int8.pt (stage 5: 8-bit weights, 12 KB, trained on the first 60% of ToN-IoT;
it carries its own scaling statistics, so nothing from the test data is used for scaling).

Usage:  python 7_edge_deployment/live_monitoring/live_detector.py --dataset ton --interval 2
Metrics: http://localhost:8000/metrics      Alerts: 7_edge_deployment/results/live_alerts_<dataset>.csv
"""

import argparse
import csv
import ipaddress
import os
import sys
import time
import numpy as np
import torch
from prometheus_client import Counter, Gauge, Histogram, start_http_server

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "4_device_detection"))
from train_device_models import GNN   # noqa: E402

DATA = {"ton": os.path.join("data_raw", "nf-ton-iot-v3", "node_graphs.npz"),
        "bot": os.path.join("data_raw", "nf-bot-iot-v3", "node_graphs.npz")}
MODEL = os.path.join("6_evaluation_optimization/models", "graphsage_devices_int8.pt")

WINDOWS = Counter("gnn_windows_processed_total", "Traffic windows (device graphs) processed")
DEVICES = Gauge("gnn_devices_in_window", "Devices in the current window")
LINKS = Gauge("gnn_links_in_window", "Device-to-device links in the current window")
ATTACKERS = Gauge("gnn_attackers_in_window", "Devices that really send attacks (ground truth)")
ALERTS = Gauge("gnn_alerts_in_window", "Devices the GNN flags as compromised")
TRUE_ALERTS = Counter("gnn_true_alerts_total", "Alerts on real attackers")
FALSE_ALARMS = Counter("gnn_false_alarms_total", "Alerts on normal devices")
MISSED = Counter("gnn_missed_attackers_total", "Attackers the GNN did not flag")
NORMAL_SEEN = Counter("gnn_normal_devices_total", "Normal devices seen")
ATTACKERS_SEEN = Counter("gnn_attackers_total", "Attacking devices seen")
INFER_MS = Gauge("gnn_inference_ms", "Model time for the current window (ms)")
INFER_HIST = Histogram("gnn_inference_seconds", "Model time per window",
                       buckets=(0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5))
PROB = Gauge("gnn_device_attack_probability", "Attack probability of each flagged device", ["ip", "truth"])
TRAFFIC_TIME = Gauge("gnn_traffic_time_ms", "Start time of the current window in the recording (ms)")


def ip_str(v):
    return str(ipaddress.IPv4Address(int(v)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=list(DATA), default="ton")
    ap.add_argument("--interval", type=float, default=2.0, help="seconds between windows")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--threshold", type=float, default=0.5)
    ap.add_argument("--loop", action="store_true", help="start again after the last window")
    ap.add_argument("--max-windows", type=int, default=0, help="stop after this many windows (0 = all)")
    args = ap.parse_args()

    ckpt = torch.load(MODEL, weights_only=False)
    model = GNN("sage", ckpt["f_in"])
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    mu, sd = ckpt["mu"], ckpt["sd"]

    d = np.load(DATA[args.dataset])
    X, y, ip, win = d["X"], d["y"], d["ip"], d["window"]
    off, es, ed, ew = d["offsets"], d["edge_src"], d["edge_dst"], d["edge_window"]
    names = [str(a) for a in d["attack_names"]]
    n_win = len(off) - 1
    first = int(np.ceil(0.6 * n_win)) if args.dataset == "ton" else 0   # ToN: only the zero-day test period
    order = list(range(first, n_win))

    start_http_server(args.port)
    os.makedirs("7_edge_deployment/results", exist_ok=True)
    log_path = os.path.join("7_edge_deployment/results", f"live_alerts_{args.dataset}.csv")
    f = open(log_path, "w", newline="", encoding="utf-8")
    log = csv.writer(f)
    log.writerow(["window", "traffic_time_ms", "ip", "attack_probability", "truth", "attack_type"])
    print(f"Replaying {len(order)} windows of {args.dataset} every {args.interval}s; "
          f"metrics on http://localhost:{args.port}/metrics, alerts in {log_path}", flush=True)

    done = 0
    while True:
        for w in order:
            a, b = off[w], off[w + 1]
            sel = ew == w
            s, t = es[sel] - a, ed[sel] - a
            ei = torch.from_numpy(np.stack([np.concatenate([s, t]), np.concatenate([t, s])]).astype(np.int64))
            x = torch.from_numpy(((X[a:b] - mu) / sd).astype(np.float32))
            t0 = time.perf_counter()
            with torch.no_grad():
                p = torch.softmax(model(x, ei), 1)[:, 1].numpy()
            dt = time.perf_counter() - t0
            yy = y[a:b] == 1
            flag = p >= args.threshold

            WINDOWS.inc()
            DEVICES.set(b - a)
            LINKS.set(int(sel.sum()))
            ATTACKERS.set(int(yy.sum()))
            ALERTS.set(int(flag.sum()))
            TRUE_ALERTS.inc(int((flag & yy).sum()))
            FALSE_ALARMS.inc(int((flag & ~yy).sum()))
            MISSED.inc(int((~flag & yy).sum()))
            NORMAL_SEEN.inc(int((~yy).sum()))
            ATTACKERS_SEEN.inc(int(yy.sum()))
            INFER_MS.set(dt * 1000)
            INFER_HIST.observe(dt)
            TRAFFIC_TIME.set(float(d["t_start"][w]))
            PROB.clear()
            for i in np.flatnonzero(flag):
                truth = "attacker" if yy[i] else "normal"
                PROB.labels(ip=ip_str(ip[a + i]), truth=truth).set(float(p[i]))
                atk = d["attack"][a + i]
                log.writerow([w, int(d["t_start"][w]), ip_str(ip[a + i]), round(float(p[i]), 4), truth,
                              names[atk] if atk >= 0 else ""])
            f.flush()
            print(f"window {w}: {b - a} devices, {int(yy.sum())} attacking, {int(flag.sum())} alerts "
                  f"({int((flag & yy).sum())} true, {int((flag & ~yy).sum())} false), {dt * 1000:.1f} ms", flush=True)
            done += 1
            if args.max_windows and done >= args.max_windows:
                f.close()
                return
            time.sleep(args.interval)
        if not args.loop:
            break
    f.close()


if __name__ == "__main__":
    main()
