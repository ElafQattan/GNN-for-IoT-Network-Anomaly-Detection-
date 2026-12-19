"""
Heterophily fix for zero-day device detection. In the original graph an attacker's neighbours are almost all normal
devices (its victims), so averaging over them hides it. Attackers of the same campaign, however, hit the same victims:
in the 2-hop graph (devices that share a neighbour) they become neighbours of each other (homophily_graphs.py).
The model is the edge-aware GNN of train_edge_aware_gnn.py (log-compressed features, unweighted cross-entropy) with
one more channel: mean and max over the 2-hop neighbours ("2hop"); "knn" adds a kNN feature graph instead.
The graphs are built without labels; the test windows are never used for any choice.

Usage: python 03_find_hacked_devices/train_two_hop_gnn.py --variants 2hop --seeds 0 1 2 3 --out two_hop_gnn_zd60.csv
Output: results/<out>
"""
import sys, os, time, copy, argparse
sys.path.insert(0, "03_find_hacked_devices")
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F, scipy.sparse as sp
from torch_geometric.utils import scatter
from sklearn.neighbors import NearestNeighbors
import train_edge_aware_gnn as M
from train_device_models import window_parts, metrics, TRAIN, VAL, TEST
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--variants", nargs="+", default=["knn"])
ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3])
ap.add_argument("--k", type=int, default=10)
ap.add_argument("--out", default="h.csv")
args = ap.parse_args()
torch.set_num_threads(2)

g, e = np.load(os.path.join(M.TON, "node_graphs.npz")), np.load(os.path.join(M.TON, "edge_features.npz"))
X0, y_np, win, atk = np.log1p(g["X"].astype(np.float64)), g["y"].astype(np.int64), g["window"], g["attack"]
n = len(y_np); n_win = len(g["t_start"]); offs = np.concatenate([[0], np.cumsum(np.full(n_win, 50_000))])
es, ed, ew = g["edge_src"], g["edge_dst"], g["edge_window"]
ei = torch.tensor(np.stack([np.concatenate([es, ed]), np.concatenate([ed, es])]), dtype=torch.long)
y = torch.from_numpy(y_np); ew2 = np.concatenate([ew, ew])
fwd, bwd = np.log1p(np.clip(e["fwd"], 0, None)), np.log1p(np.clip(e["bwd"], 0, None))
lf, lb = np.log1p(e["n_fwd"])[:, None], np.log1p(e["n_bwd"])[:, None]
EA = np.vstack([np.hstack([bwd, fwd, lb, lf]), np.hstack([fwd, bwd, lf, lb])])

def knn_edges(Z, k):
    rows, cols = [], []
    for w in np.unique(win):
        idx = np.flatnonzero(win == w); kk = min(k, len(idx) - 1)
        if kk < 1: continue
        nb = NearestNeighbors(n_neighbors=kk + 1).fit(Z[idx]).kneighbors(Z[idx], return_distance=False)[:, 1:]
        rows.append(idx[nb.ravel()]); cols.append(np.repeat(idx, kk))      # message neighbour -> device
    return torch.tensor(np.stack([np.concatenate(rows), np.concatenate(cols)]), dtype=torch.long)

A = sp.coo_matrix((np.ones(len(es)), (es, ed)), shape=(n, n)).tocsr(); A = ((A + A.T) > 0).astype(np.float32)
deg = np.asarray(A.sum(1)).ravel(); A2 = (A @ sp.diags((deg <= 200).astype(np.float32)) @ A).tocoo()
m2 = A2.row != A2.col
ei2 = torch.tensor(np.stack([A2.col[m2], A2.row[m2]]), dtype=torch.long)

class HetGNN(M.EdgeAwareGNN):
    def __init__(self, f_in, f_edge, use_knn, use_2hop, hidden=64, dropout=0.3):
        super().__init__(f_in, f_edge, hidden, dropout)
        hh = hidden // 2; self.use_knn, self.use_2hop = use_knn, use_2hop
        extra = 0
        if use_knn: self.k1 = nn.Linear(f_in, hh); self.k2 = nn.Linear(2 * hh, hh); extra += 4 * hh
        if use_2hop: self.t1 = nn.Linear(f_in, hh); extra += 2 * hh
        self.out = nn.Linear(hh + 4 * hh + extra, 2)
    def forward(self, x, ei, ea, eik=None, ei2=None):
        drop = lambda t: F.dropout(t, self.dropout, self.training)
        src, dst = ei; n = x.shape[0]
        ego = F.relu(self.ego2(drop(F.relu(self.ego1(x)))))
        h1 = self.aggregate(F.relu(self.n1(x)[src] + self.e1(ea)), dst, n)
        h2 = self.aggregate(F.relu(self.n2(drop(h1))[src] + self.e2(ea)), dst, n)
        parts = [ego, h1, h2]
        if self.use_knn:
            ks, kd = eik
            k1 = self.aggregate(F.relu(self.k1(x))[ks], kd, n)
            parts += [k1, self.aggregate(F.relu(self.k2(drop(k1)))[ks], kd, n)]
        if self.use_2hop:
            ts, td = ei2
            parts.append(self.aggregate(F.relu(self.t1(x))[ts], td, n))
        return self.out(drop(torch.cat(parts, 1)))

V = {"edge": (0, 0), "knn": (1, 0), "2hop": (0, 1), "knn2hop": (1, 1)}
rows = []; os.makedirs("results", exist_ok=True); out = os.path.join("results", args.out)
for vname in args.variants:
    uk, u2 = V[vname]
    for seed in args.seeds:
        t0 = time.time()
        pw = window_parts(n_win, offs, "temporal", np.random.default_rng(seed), 0.6); parts = pw[win]
        tr, va, te = parts == TRAIN, parts == VAL, parts == TEST
        seen = sorted(set(atk[tr & (y_np == 1)].tolist())); te = te & ~((y_np == 1) & np.isin(atk, seen))
        mu, sd = X0[tr].mean(0), X0[tr].std(0) + 1e-6; Zs = ((X0 - mu) / sd).astype(np.float32)
        x = torch.from_numpy(Zs)
        etr = pw[ew2] == TRAIN; emu, esd = EA[etr].mean(0), EA[etr].std(0) + 1e-6
        ea = torch.from_numpy(((EA - emu) / esd).astype(np.float32))
        eik = knn_edges(Zs, args.k) if uk else None
        torch.manual_seed(seed)
        m = HetGNN(x.shape[1], ea.shape[1], uk, u2)
        opt = torch.optim.Adam(m.parameters(), lr=M.LR, weight_decay=M.WD)
        trt, vat = torch.from_numpy(tr), torch.from_numpy(va)
        best, state, wait = 1e9, None, 0
        for ep in range(1, M.EPOCHS + 1):
            m.train(); opt.zero_grad()
            F.cross_entropy(m(x, ei, ea, eik, ei2)[trt], y[trt]).backward(); opt.step()
            m.eval()
            with torch.no_grad(): vl = F.cross_entropy(m(x, ei, ea, eik, ei2)[vat], y[vat]).item()
            if vl < best: best, state, wait, bep = vl, copy.deepcopy(m.state_dict()), 0, ep
            else:
                wait += 1
                if wait >= M.PATIENCE: break
        m.load_state_dict(state); m.eval()
        with torch.no_grad(): p = torch.softmax(m(x, ei, ea, eik, ei2), 1)[:, 1].numpy()
        tv = M.best_threshold([(y_np[va], p[va])])
        for mode, t in (("standard", 0.5), ("val threshold", tv)):
            r = metrics(y_np[te], M.at_threshold(p[te], t)); pr = p[te] >= t; yt = y_np[te]
            rows.append({"variant": vname, "seed": seed, "validation": mode, "threshold": t, "epochs": bep, **r,
                         "tp": int((pr & (yt == 1)).sum()), "fp": int((pr & (yt == 0)).sum()),
                         "fn": int((~pr & (yt == 1)).sum()), "tn": int((~pr & (yt == 0)).sum())})
        print(vname, seed, f"mcc0.5={rows[-2]['mcc']:.3f} val={rows[-1]['mcc']:.3f} rec={rows[-2]['recall']:.3f} fpr={rows[-2]['fpr']:.4f} {time.time()-t0:.0f}s", flush=True)
        pd.DataFrame(rows).to_csv(out, index=False)
