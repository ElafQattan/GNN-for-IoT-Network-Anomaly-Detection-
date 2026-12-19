"""
Connection (edge) features for the device graphs, read straight from the NetFlow CSV in chunks.

The device graphs (build_device_graphs.py) keep only WHO talks to whom: an edge has no features, and
the 44 flow features are averaged inside each device. This script adds, for every edge (u, v) of every
50,000-flow window, the mean of the 44 log-scaled flow features of the flows u -> v and of the flows
v -> u, and the number of flows in each direction. An edge-aware GNN (train_edge_aware_gnn.py) passes
these along the edges, so an attacker's own attack flows reach it even when all its neighbours are normal.

It also writes a small flow file (IPs, ports, L7 protocol in time order) that add_entropy_features.py can
use instead of the full flow cache.

The windows are the same as in build_device_graphs.py (flows sorted by FLOW_START_MILLISECONDS with a
stable sort, blocks of 50,000), and the script checks that the edge sums give back the device features.

Usage: python 2_data_preparation/build_edge_features.py NF-ToN-IoT-v3.csv
         [--graphs data_raw/nf-ton-iot-v3/node_graphs.npz] [--out data_raw/nf-ton-iot-v3/edge_features.npz]
         [--flows-out data_raw/nf-ton-iot-v3/flows_light.npz]
"""

import argparse
import os
import numpy as np
import pandas as pd

from prepare_dataset import open_csv, ip_to_uint32, NOT_FEATURES, TIME_COL, SRC_COL, DST_COL

WINDOW = 50_000
CHUNK = 1_000_000
DROP = {"MIN_TTL", "MAX_TTL"}
TON = os.path.join("data_raw", "nf-ton-iot-v3")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csv_path")
    ap.add_argument("--graphs", default=os.path.join(TON, "node_graphs.npz"))
    ap.add_argument("--out", default=os.path.join(TON, "edge_features.npz"))
    ap.add_argument("--flows-out", default=os.path.join(TON, "flows_light.npz"))
    args = ap.parse_args()

    with open_csv(args.csv_path) as f:
        columns = [c.strip() for c in pd.read_csv(f, nrows=0).columns]
    feat = [c for c in columns if c not in NOT_FEATURES and c not in DROP]
    F = len(feat)

    # pass 1: time order -> window of every row (same stable sort as prepare_dataset.py)
    ts = []
    with open_csv(args.csv_path) as f:
        for df in pd.read_csv(f, chunksize=4 * CHUNK, usecols=lambda c: c.strip() == TIME_COL):
            ts.append(df.iloc[:, 0].to_numpy(np.int64))
    t = np.concatenate(ts)
    n = len(t)
    order = np.argsort(t, kind="stable")
    del t, ts
    rank = np.empty(n, np.int64)
    rank[order] = np.arange(n)
    del order
    print(f"pass 1: {n:,} flows, {(n + WINDOW - 1) // WINDOW} windows", flush=True)

    light = {k: np.zeros(n, dt) for k, dt in (("src", np.uint32), ("dst", np.uint32), ("sport", np.uint16),
                                                ("dport", np.uint16), ("l7", np.float32))}
    sums = []
    r0 = 0
    with open_csv(args.csv_path) as f:
        need = set(feat) | {SRC_COL, DST_COL, "L4_SRC_PORT", "L4_DST_PORT"}
        for i, df in enumerate(pd.read_csv(f, chunksize=CHUNK, low_memory=False,
                                           usecols=lambda c: c.strip() in need), 1):
            df.columns = [c.strip() for c in df.columns]
            m = len(df)
            pos = rank[r0:r0 + m]
            r0 += m
            src, dst = ip_to_uint32(df[SRC_COL]), ip_to_uint32(df[DST_COL])
            light["src"][pos], light["dst"][pos] = src, dst
            light["sport"][pos] = df["L4_SRC_PORT"].to_numpy(np.uint16)
            light["dport"][pos] = df["L4_DST_PORT"].to_numpy(np.uint16)
            light["l7"][pos] = pd.to_numeric(df["L7_PROTO"], errors="coerce").fillna(0).to_numpy(np.float32)
            X = (df[feat].apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)
                 .fillna(0).to_numpy(np.float32))
            Xf = np.log1p(np.clip(X, 0, None)).astype(np.float64)
            g = pd.DataFrame(Xf, columns=range(F))
            g["w"], g["s"], g["d"], g["n"] = pos // WINDOW, src.astype(np.int64), dst.astype(np.int64), 1
            sums.append(g.groupby(["w", "s", "d"], sort=False).sum())
            print(f"chunk {i}: {r0:,} rows", flush=True)

    pair = pd.concat(sums).groupby(level=[0, 1, 2]).sum().reset_index()
    print(f"{len(pair):,} directed (window, sender, receiver) pairs", flush=True)
    pair.to_pickle(args.out.replace(".npz", "_pairs.pkl"))          # kept so the check can be rerun cheaply
    np.savez(args.flows_out, src=light["src"], dst=light["dst"], sport=light["sport"], dport=light["dport"],
             X=light["l7"][:, None], feature_names=np.array(["L7_PROTO"]))
    print(f"saved {args.flows_out}", flush=True)
    del light

    g = np.load(args.graphs)
    off, ip, es, ed, ew = g["offsets"], g["ip"], g["edge_src"], g["edge_dst"], g["edge_window"]
    pw = pair["w"].to_numpy()
    # node index of the sender and receiver of every pair (IPs are sorted inside each window)
    gs = np.empty(len(pair), np.int64)
    gd = np.empty(len(pair), np.int64)
    for w in range(len(off) - 1):
        sel = pw == w
        ips = ip[off[w]:off[w + 1]].astype(np.int64)
        for col, out in (("s", gs), ("d", gd)):
            v = pair.loc[sel, col].to_numpy()
            j = np.searchsorted(ips, v)
            assert (ips[j] == v).all(), f"window {w}: unknown IP"
            out[sel] = j + off[w]
    S = pair[list(range(F))].to_numpy()
    cnt = pair["n"].to_numpy().astype(np.float64)

    # check: the pair sums give back the device features of build_device_graphs.py
    N = len(g["y"])
    out_sum = np.zeros((N, F)); np.add.at(out_sum, gs, S)
    n_out = np.bincount(gs, weights=cnt, minlength=N)
    ok = n_out > 0
    diff = np.abs(out_sum[ok] / n_out[ok, None] - g["X"][ok, :F])
    rel = (diff / (1 + np.abs(g["X"][ok, :F]))).max()
    print(f"check against node_graphs.npz (float32 sums there): largest difference {diff.max():.2e}, "
          f"largest relative difference {rel:.2e}, mean difference {diff.mean():.2e}", flush=True)
    assert rel < 2e-3 and diff.mean() < 1e-4, "edge sums do not match the device features"

    # one row per undirected graph edge (edge_src, edge_dst): flows src->dst and dst->src
    key = {}
    for k, (a, b) in enumerate(zip(gs, gd)):
        key[(a, b)] = k
    E = len(es)
    fwd, bwd = np.zeros((E, F), np.float32), np.zeros((E, F), np.float32)
    nf, nb = np.zeros(E, np.float32), np.zeros(E, np.float32)
    for e, (a, b) in enumerate(zip(es, ed)):
        k = key.get((a, b))
        if k is not None:
            fwd[e], nf[e] = S[k] / cnt[k], cnt[k]
        k = key.get((b, a))
        if k is not None:
            bwd[e], nb[e] = S[k] / cnt[k], cnt[k]
    assert ((nf + nb) > 0).all(), "a graph edge without flows"
    np.savez(args.out, fwd=fwd, bwd=bwd, n_fwd=nf, n_bwd=nb, feature_names=np.array(feat))
    print(f"saved {args.out}: {E:,} edges x (2 x {F} means + 2 counts)")


if __name__ == "__main__":
    main()
