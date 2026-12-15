"""
Entropy features: HOW a device's traffic is spread, not WHO it talks to.

Shannon entropy H = -sum p log2 p of a device's flows over a category (destination IP, port, ...).
H = 0: every flow goes to one value (DoS on one target, brute force on one port).
H high: flows spread over many values (scanning many devices or ports).
Attacks of any type tend to push these values to extremes that normal devices do not reach, which is
why they may transfer to attack types never seen in training (zero-day) and to other networks.

Added to every device of every 50,000-flow window (12 features, labels are never used):
  device       out_H_dst_ip, out_H_dst_port, out_H_src_port, out_H_l7_proto     (flows it sends)
               in_H_src_ip, in_H_dst_port, in_H_src_port                          (flows it receives)
  neighbours   nb_H_degree          entropy of its neighbours' degrees
               nb_diff_H_dst_ip     its out_H_dst_ip minus its neighbours' mean
               nb_diff_H_dst_port   its out_H_dst_port minus its neighbours' mean
  window       win_H_degree         entropy of the degree distribution of the whole window graph
               win_dH_degree        change of win_H_degree since the previous window

Reads the flow cache (prepare_dataset.py) and the device graphs (build_device_graphs.py), and writes a
copy of the graphs with 92 + 12 features.

Usage: python 02_real_data/add_entropy_features.py \
         [--cache data_raw/nf-ton-iot-v3/nf_ton_iot_v3_cache.npz] [--graphs .../node_graphs.npz] [--out ...]
"""

import argparse
import os
import numpy as np

WINDOW = 50_000
TON = os.path.join("data_raw", "nf-ton-iot-v3")
NAMES = ["out_H_dst_ip", "out_H_dst_port", "out_H_src_port", "out_H_l7_proto",
         "in_H_src_ip", "in_H_dst_port", "in_H_src_port",
         "nb_H_degree", "nb_diff_H_dst_ip", "nb_diff_H_dst_port", "win_H_degree", "win_dH_degree"]


def entropy_by(node, value, k):
    """Entropy (bits) of `value` for each node 0..k-1, weighting every flow equally."""
    if len(node) == 0:
        return np.zeros(k, np.float32)
    _, vcode = np.unique(value, return_inverse=True)
    key = node.astype(np.int64) * (vcode.max() + 1) + vcode
    uk, cnt = np.unique(key, return_counts=True)
    nd = uk // (vcode.max() + 1)
    total = np.bincount(nd, weights=cnt, minlength=k)
    p = cnt / total[nd]
    return np.bincount(nd, weights=-p * np.log2(p), minlength=k).astype(np.float32)


def hist_entropy(values):
    _, c = np.unique(values, return_counts=True)
    p = c / c.sum()
    return float(-(p * np.log2(p)).sum())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default=os.path.join(TON, "nf_ton_iot_v3_cache.npz"))
    ap.add_argument("--graphs", default=os.path.join(TON, "node_graphs.npz"))
    ap.add_argument("--out", default=os.path.join(TON, "node_graphs_entropy.npz"))
    ap.add_argument("--ports", default=os.path.join(TON, "nf_ton_iot_v3_ports.npz"),
                    help="ports file from prepare_dataset.py --ports-only, if the cache has no ports")
    args = ap.parse_args()

    c = np.load(args.cache)
    src, dst = c["src"], c["dst"]
    if "sport" in c.files:
        sport, dport = c["sport"], c["dport"]
    else:
        pt = np.load(args.ports)
        assert (pt["src"] == src).all() and (pt["dst"] == dst).all(), "ports file is not in the cache's order"
        sport, dport = pt["sport"], pt["dport"]
    l7 = c["X"][:, list(c["feature_names"]).index("L7_PROTO")]
    g = dict(np.load(args.graphs))
    off, es, ed, ew = g["offsets"], g["edge_src"], g["edge_dst"], g["edge_window"]
    n_flows = len(src)
    E = np.zeros((len(g["y"]), len(NAMES)), np.float32)
    prev_h = None
    for w, s in enumerate(range(0, n_flows, WINDOW)):
        e = min(s + WINDOW, n_flows)
        ips, inv = np.unique(np.concatenate([src[s:e], dst[s:e]]), return_inverse=True)
        a, b = off[w], off[w + 1]
        assert len(ips) == b - a and (ips == g["ip"][a:b]).all(), f"window {w}: devices do not match"
        m, k = e - s, len(ips)
        si, di = inv[:m], inv[m:]
        cols = [entropy_by(si, di, k), entropy_by(si, dport[s:e], k), entropy_by(si, sport[s:e], k),
                entropy_by(si, l7[s:e], k),
                entropy_by(di, si, k), entropy_by(di, dport[s:e], k), entropy_by(di, sport[s:e], k)]
        # neighbourhood in the (undirected) window graph
        sel = ew == w
        u, v = es[sel] - a, ed[sel] - a
        deg = np.bincount(np.concatenate([u, v]), minlength=k)
        nb_node = np.concatenate([u, v])
        nb_other = np.concatenate([v, u])
        cols.append(entropy_by(nb_node, deg[nb_other], k))
        for h in (cols[0], cols[1]):
            sm = np.bincount(nb_node, weights=h[nb_other], minlength=k)
            mean_nb = np.where(deg > 0, sm / np.maximum(deg, 1), h)          # no neighbours: difference 0
            cols.append((h - mean_nb).astype(np.float32))
        hw = hist_entropy(deg)
        cols.append(np.full(k, hw, np.float32))
        cols.append(np.full(k, 0.0 if prev_h is None else hw - prev_h, np.float32))
        prev_h = hw
        E[a:b] = np.stack(cols, 1)

    g["X"] = np.hstack([g["X"], E]).astype(np.float32)
    g["feature_names"] = np.array(list(g["feature_names"]) + NAMES)
    np.savez(args.out, **g)
    y = g["y"] == 1
    print(f"{args.out}: {g['X'].shape[0]:,} devices x {g['X'].shape[1]} features (+{len(NAMES)} entropy)")
    print(f"{'feature':<22}{'normal mean':>12}{'attacker mean':>15}")
    for j, n in enumerate(NAMES):
        print(f"{n:<22}{E[~y, j].mean():>12.3f}{E[y, j].mean():>15.3f}")


if __name__ == "__main__":
    main()
