"""
Why does the graph not help on zero-day? Measures who the attackers' neighbours are.

For the training period (windows that start before 60% of the flows) and the test period:
  - share of an attacker's neighbours that are normal devices (heterophily)
  - share of all links that touch an attacker, and that join an attacker to a normal device

Usage:  python 2_data_preparation/check_heterophily.py [--graphs data_raw/nf-ton-iot-v3/node_graphs.npz]
Output: 2_data_preparation/results/heterophily.csv
"""

import argparse
import os
import numpy as np
import pandas as pd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--graphs", default=os.path.join("data_raw", "nf-ton-iot-v3", "node_graphs.npz"))
    ap.add_argument("--test-start", type=float, default=0.6)
    args = ap.parse_args()
    d = np.load(args.graphs)
    y, win = d["y"].astype(int), d["window"]
    src, dst = d["edge_src"], d["edge_dst"]
    n_win = len(d["t_start"])
    first_test = int(np.ceil(args.test_start * n_win))     # equal-size windows: window i starts at flow i * 50,000

    rows = []
    for period, keep in (("train period", win[src] < first_test), ("test period", win[src] >= first_test)):
        s, t = src[keep], dst[keep]
        both = np.concatenate([s, t]), np.concatenate([t, s])          # undirected: count both ends
        att_end = y[both[0]] == 1
        normal_nb = (y[both[1][att_end]] == 0).mean()
        touch = ((y[s] == 1) | (y[t] == 1)).mean()
        mixed = (y[s] != y[t]).mean()
        rows.append({"period": period, "links": int(keep.sum()), "attacker_neighbours_normal": normal_nb,
                     "links_touching_attacker": touch, "links_attacker_to_normal": mixed})
        print(f"{period:12s}: {keep.sum():6d} links | attacker's neighbours normal {normal_nb:.1%} | "
              f"links touching an attacker {touch:.1%} | attacker-to-normal links {mixed:.1%}")
    os.makedirs("2_data_preparation/results", exist_ok=True)
    pd.DataFrame(rows).to_csv(os.path.join("2_data_preparation/results", "heterophily.csv"), index=False)
    print("Saved: 2_data_preparation/results/heterophily.csv")


if __name__ == "__main__":
    main()
