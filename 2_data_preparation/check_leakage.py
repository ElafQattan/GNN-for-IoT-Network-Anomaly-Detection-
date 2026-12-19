"""
Leakage audit for the zero-day device experiment (node_graphs.npz, zero-day split at 60%).

Checks
  1. Split integrity   every TRAIN/VAL window ends before every TEST window starts,
                       and no graph link joins two different windows.
  2. Exact repeats     how many TEST device vectors also appear, identical, in TRAIN.
  3. Identity overlap  how many TEST attackers (unseen attack types) have an IP that was
                       already an attacker in TRAIN; a model could recognise the machine.
  4. Shortcut features each of the 92 device features alone (depth-3 tree, trained on TRAIN,
                       scored on the zero-day TEST set). A single feature that already gives a
                       high MCC is a shortcut candidate (like TTL, MCC 0.674 at flow level).

Usage: python 2_data_preparation/check_leakage.py [--graphs path/to/node_graphs.npz]
Output: 2_data_preparation/results/leakage_audit.csv (per-feature scores) and 2_data_preparation/results/leakage_audit.txt (summary)
"""

import argparse
import os
import numpy as np
import pandas as pd
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import matthews_corrcoef

import sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "4_device_detection"))
from train_device_models import TRAIN, VAL, TEST, UNUSED, window_parts   # noqa: E402  (the same split as training)

SHORTCUT_MCC = 0.5          # a single feature above this is flagged


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--graphs", default=os.path.join("data_raw", "nf-ton-iot-v3", "node_graphs.npz"))
    ap.add_argument("--test-start", type=float, default=0.6)
    ap.add_argument("--tag", default="", help="suffix for the output files")
    args = ap.parse_args()

    d = np.load(args.graphs, allow_pickle=True)
    X, y, win, ip, atk = d["X"], d["y"].astype(int), d["window"], d["ip"], d["attack"]
    names = [str(n) for n in d["feature_names"]]
    n_win = len(d["offsets"]) - 1
    offsets = np.arange(n_win + 1) * 50_000
    parts_w = window_parts(n_win, offsets, "temporal", np.random.default_rng(0), args.test_start)
    part = parts_w[win]
    tr, te_all = part == TRAIN, part == TEST
    seen = set(atk[(part != TEST) & (part != UNUSED) & (y == 1)].tolist())
    te = te_all & ~((y == 1) & np.isin(atk, list(seen)))       # normal devices + unseen-attack devices
    lines = []

    def log(s=""):
        print(s)
        lines.append(s)

    log(f"Leakage audit: {args.graphs}")
    log(f"  devices: {len(y):,} | TRAIN {tr.sum():,} | zero-day TEST {te.sum():,} "
        f"({(y[te] == 1).sum():,} unseen-attack devices)")

    # 1. split integrity
    t0, t1 = d["t_start"], d["t_end"]
    trv = np.flatnonzero((parts_w == TRAIN) | (parts_w == VAL))
    tst = np.flatnonzero(parts_w == TEST)
    gap_ok = t1[trv].max() <= t0[tst].min()
    cross = int((win[d["edge_src"]] != win[d["edge_dst"]]).sum())
    log("\n1. Split integrity")
    log(f"  last TRAIN/VAL flow time <= first TEST flow time : {gap_ok}")
    log(f"  links joining two different windows              : {cross}")

    # 2. exact repeats
    key = lambda A: pd.util.hash_pandas_object(pd.DataFrame(np.round(A, 5)), index=False).to_numpy()
    h_tr = set(key(X[tr]).tolist())
    h_te = key(X[te])
    rep = np.array([h in h_tr for h in h_te])
    log("\n2. Exact repeats (TEST device vector identical to a TRAIN device vector)")
    log(f"  all TEST devices      : {rep.mean():.1%}")
    log(f"  TEST attackers        : {rep[y[te] == 1].mean():.1%}")
    log(f"  TEST normal devices   : {rep[y[te] == 0].mean():.1%}")

    # 3. identity overlap
    atk_ip_train = set(ip[tr & (y == 1)].tolist())
    norm_ip_train = set(ip[tr & (y == 0)].tolist())
    te_att_ip = ip[te & (y == 1)]
    log("\n3. Identity overlap (same IP address in TRAIN and TEST)")
    log(f"  TEST attacker snapshots whose IP was an attacker in TRAIN : "
        f"{np.mean([i in atk_ip_train for i in te_att_ip]):.1%}")
    log(f"  TEST attacker snapshots whose IP was only normal in TRAIN  : "
        f"{np.mean([(i in norm_ip_train) and (i not in atk_ip_train) for i in te_att_ip]):.1%}")
    log(f"  distinct attacker IPs in TRAIN: {len(atk_ip_train)}, in TEST: {len(set(te_att_ip.tolist()))}")
    log("  (IP addresses are NOT model inputs; this only says the same machines attack again.)")

    # 4. single-feature shortcuts
    rows = []
    for j, n in enumerate(names):
        clf = DecisionTreeClassifier(max_depth=3, class_weight="balanced", random_state=0)
        clf.fit(X[tr, j:j + 1], y[tr])
        p = clf.predict(X[te, j:j + 1])
        rows.append({"feature": n, "mcc_zero_day": matthews_corrcoef(y[te], p),
                     "recall": (p[y[te] == 1] == 1).mean(), "fpr": (p[y[te] == 0] == 1).mean()})
    res = pd.DataFrame(rows).sort_values("mcc_zero_day", ascending=False)
    res_dir = "3_entropy_features/results" if "entropy" in args.tag else "2_data_preparation/results"   # entropy runs belong to step 3
    os.makedirs(res_dir, exist_ok=True)
    res.to_csv(os.path.join(res_dir, f"leakage_audit{args.tag}.csv"), index=False)
    log(f"\n4. Single-feature depth-3 trees on the zero-day TEST set (flag: MCC > {SHORTCUT_MCC})")
    for _, r in res.head(10).iterrows():
        flag = "  <-- shortcut candidate" if r.mcc_zero_day > SHORTCUT_MCC else ""
        log(f"  {r.feature:<40} MCC {r.mcc_zero_day:6.3f}  recall {r.recall:5.1%}  FPR {r.fpr:5.1%}{flag}")
    log(f"  features flagged: {(res.mcc_zero_day > SHORTCUT_MCC).sum()} of {len(res)}")

    with open(os.path.join(res_dir, f"leakage_audit{args.tag}.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print(f"\nSaved {res_dir}/leakage_audit{args.tag}.csv and .txt")


if __name__ == "__main__":
    main()
