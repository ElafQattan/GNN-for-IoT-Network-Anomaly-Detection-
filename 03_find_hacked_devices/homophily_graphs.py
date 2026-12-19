"""
Homophily of the device graphs (NF-ToN-IoT-v3): what share of a device's neighbours are attackers, in three graphs:
the original links (who talks to whom), the 2-hop graph (devices that share a neighbour; neighbours with more than
200 links are skipped) and a kNN graph on the device features (k = 10, within each window). Labels are used only to
measure, never to build the graphs.

Usage: python 03_find_hacked_devices/homophily_graphs.py
Output: results/homophily_graphs.csv
"""
import os, numpy as np, pandas as pd, scipy.sparse as sp
out_rows = []
from sklearn.neighbors import NearestNeighbors
g = np.load("data_raw/nf-ton-iot-v3/node_graphs.npz")
X, y, win, atk = np.log1p(g["X"]), g["y"].astype(int), g["window"], g["attack"]
n = len(y); es, ed = g["edge_src"], g["edge_dst"]
A = sp.coo_matrix((np.ones(len(es)), (es, ed)), shape=(n, n)).tocsr(); A = ((A + A.T) > 0).astype(np.float32)
def hom(M, name):
    M = M.tocsr(); M.setdiag(0); M.eliminate_zeros(); M.data[:] = 1
    deg = np.asarray(M.sum(1)).ravel(); att_nb = M @ y
    a = (y == 1) & (deg > 0); nrm = (y == 0) & (deg > 0)
    out_rows.append({"graph": name, "attack_type": "all", "attackers": int(a.sum()),
                     "attacker_neighbours_of_attackers": float(np.mean(att_nb[a] / deg[a])),
                     "attacker_neighbours_of_normal": float(np.mean(att_nb[nrm] / deg[nrm])),
                     "attackers_with_attacker_neighbour": float(np.mean(att_nb[a] > 0)), "mean_degree": float(deg[deg > 0].mean())})
    print(f"{name:<28} attackers: {np.mean(att_nb[a] / deg[a]):.3f} of neighbours are attackers | normal: {np.mean(att_nb[nrm] / deg[nrm]):.3f} | "
          f"attackers with >=1 attacker neighbour {np.mean(att_nb[a] > 0):.3f} | mean degree {deg[deg>0].mean():.1f}")
print(f"base rate attackers {y.mean():.4f}")
hom(A, "original links")
# 2-hop: devices that share a neighbour (cap hubs: ignore neighbours with degree > 200)
deg = np.asarray(A.sum(1)).ravel(); keep = sp.diags((deg <= 200).astype(np.float32))
A2 = A @ keep @ A
hom(A2, "2-hop (shared neighbour)")
# kNN on standardized log features, within each window, k = 10
rows, cols = [], []
mu, sd = X.mean(0), X.std(0) + 1e-6; Z = (X - mu) / sd
for w in np.unique(win):
    idx = np.flatnonzero(win == w)
    k = min(10, len(idx) - 1)
    if k < 1: continue
    nb = NearestNeighbors(n_neighbors=k + 1).fit(Z[idx]).kneighbors(Z[idx], return_distance=False)[:, 1:]
    rows.append(np.repeat(idx, k)); cols.append(idx[nb.ravel()])
K = sp.coo_matrix((np.ones(sum(map(len, rows))), (np.concatenate(rows), np.concatenate(cols))), shape=(n, n))
hom(K, "kNN features (k=10)")
for c, name in enumerate(g["attack_names"]):
    m = (atk == c) & (y == 1)
    if m.sum() == 0: continue
    def f(M):
        M = M.tocsr(); M.setdiag(0); M.eliminate_zeros(); M.data[:] = 1; d = np.asarray(M.sum(1)).ravel(); an = M @ y; mm = m & (d > 0)
        return np.mean(an[mm] / d[mm]) if mm.any() else float('nan')
    for gname, Mx in (("original links", A), ("2-hop (shared neighbour)", A2), ("kNN features (k=10)", K)):
        out_rows.append({"graph": gname, "attack_type": str(name), "attackers": int(m.sum()), "attacker_neighbours_of_attackers": f(Mx)})
    print(f"  {str(name):<16} n={m.sum():>5}  original {f(A):.3f}  2-hop {f(A2):.3f}  kNN {f(K):.3f}")
os.makedirs("results", exist_ok=True)
pd.DataFrame(out_rows).to_csv("results/homophily_graphs.csv", index=False)
print("Saved results/homophily_graphs.csv")
