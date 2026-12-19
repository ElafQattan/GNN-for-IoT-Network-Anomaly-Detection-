import argparse
import copy
import os
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.metrics import (accuracy_score, matthews_corrcoef, precision_recall_fscore_support,
                             average_precision_score)
from torch_geometric.nn import GCNConv, GATConv, SAGEConv

DATA = os.path.join("data_raw", "nf-ton-iot-v3", "node_graphs.npz")
TRAIN, VAL, TEST, UNUSED = 0, 1, 2, 3
SEEDS = 4
EPOCHS, PATIENCE = 300, 30


def mean_neighbours(h, ei):
    """Mean of the neighbours' vectors (0 for a device without links); ei holds both directions."""
    src, dst = ei
    out = torch.zeros_like(h).index_add_(0, dst, h[src])
    deg = torch.zeros(h.shape[0], device=h.device).index_add_(0, dst, torch.ones_like(dst, dtype=h.dtype))
    return out / deg.clamp(min=1).unsqueeze(1)


class GNN(nn.Module):
    def __init__(self, kind, f_in, hidden=64, dropout=0.3):
        super().__init__()
        self.kind, self.dropout = kind, dropout
        if kind == "sep":
            # heterophily-aware (H2GCN idea): the device's own features, its 1-hop neighbours and its
            # 2-hop neighbours go through SEPARATE channels and are only concatenated at the end, so the
            # (mostly normal) neighbours of an attacker cannot dilute its own signal
            hh = hidden // 2
            self.ego1, self.ego2 = nn.Linear(f_in, hh), nn.Linear(hh, hh)
            self.nb1, self.nb2 = nn.Linear(f_in, hh), nn.Linear(hh, hh)
            self.out = nn.Linear(3 * hh, 2)
        elif kind == "mlp":
            self.l1, self.l2 = nn.Linear(f_in, hidden), nn.Linear(hidden, 2)
        elif kind == "gat":
            self.l1, self.l2 = GATConv(f_in, hidden // 4, heads=4), GATConv(hidden, 2, heads=1)
        else:
            layer = {"gcn": GCNConv, "sage": SAGEConv}[kind]
            self.l1, self.l2 = layer(f_in, hidden), layer(hidden, 2)

    def forward(self, x, ei):
        if self.kind == "sep":
            drop = lambda t: F.dropout(t, self.dropout, self.training)
            ego = F.relu(self.ego2(drop(F.relu(self.ego1(x)))))             # own features only
            n1 = F.relu(self.nb1(mean_neighbours(x, ei)))                   # 1-hop neighbours
            n2 = F.relu(self.nb2(drop(mean_neighbours(n1, ei))))            # 2-hop neighbours
            return self.out(drop(torch.cat([ego, n1, n2], 1)))
        if self.kind == "mlp":
            return self.l2(F.dropout(F.relu(self.l1(x)), self.dropout, self.training))
        h = F.elu(self.l1(x, ei)) if self.kind == "gat" else F.relu(self.l1(x, ei))    # message passing, layer 1
        # dropout (against overfitting), then message passing layer 2 -> 2 scores (normal, attack)
        return self.l2(F.dropout(h, self.dropout, self.training), ei)


def window_parts(n_win, offsets_flows, protocol, rng, test_start=0.8):
    if protocol == "random":
        return rng.choice([TRAIN, VAL, TEST], size=n_win, p=[0.6, 0.2, 0.2])
    # training always uses the first 60% of the traffic; the test may start later (a gap), never earlier
    assert test_start >= 0.6, "test_start below 0.6 would overlap with the training traffic"
    total = offsets_flows[-1]
    parts = np.full(n_win, UNUSED)
    for w in range(n_win):                     # zero-day test: split by TIME
        start = offsets_flows[w]
        if start < 0.6 * total:                # first 60% of the traffic: training (25% of it for validation)
            parts[w] = VAL if rng.random() < 0.25 else TRAIN
        elif start >= test_start * total:
            parts[w] = TEST
    return parts


def train_gnn(kind, x, ei, y, tr, va, seed):
    torch.manual_seed(seed)
    m = GNN(kind, x.shape[1])
    # Adam optimiser; weight_decay = L2 regularisation (against overfitting)
    opt = torch.optim.Adam(m.parameters(), lr=0.005, weight_decay=5e-4)
    # class weights w_c = N / (2 N_c): hacked devices are rare, so their mistakes count more
    cnt = torch.bincount(y[tr], minlength=2).float()
    w = cnt.sum() / (2 * cnt.clamp(min=1))
    best, state, wait = 1e9, None, 0
    for _ in range(EPOCHS):                                        # one loop = one epoch
        m.train()
        opt.zero_grad()
        F.cross_entropy(m(x, ei)[tr], y[tr], weight=w).backward()  # weighted loss + backpropagation
        opt.step()
        m.eval()
        with torch.no_grad():
            vl = F.cross_entropy(m(x, ei)[va], y[va], weight=w).item()   # validation loss
        # early stopping (against overfitting): keep the best model, stop after 30 epochs without improvement
        if vl < best:
            best, state, wait = vl, copy.deepcopy(m.state_dict()), 0
        else:
            wait += 1
            if wait >= PATIENCE:
                break
    m.load_state_dict(state)
    m.eval()
    with torch.no_grad():
        return torch.softmax(m(x, ei), 1)[:, 1].numpy(), m


def metrics(yt, p):
    """Accuracy, precision, recall (attackers found), MCC and false alarm rate (fpr) at threshold 0.5."""
    pred = (p >= 0.5).astype(int)
    pr, rc, f1, _ = precision_recall_fscore_support(yt, pred, average="binary", zero_division=0)
    return {"accuracy": accuracy_score(yt, pred), "precision": pr, "recall": rc, "f1": f1,
            "mcc": matthews_corrcoef(yt, pred), "pr_auc": average_precision_score(yt, p),
            "fpr": float(pred[yt == 0].mean())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="", help="suffix for the output files")
    ap.add_argument("--protocols", nargs="+", default=["random", "temporal"])
    ap.add_argument("--test-start", type=float, default=0.8,
                    help="temporal: test windows start at this share of the traffic (0.6 = no unused gap)")
    ap.add_argument("--unseen-only", action="store_true",
                    help="temporal: score only normal devices and devices sending attack types absent from training")
    args = ap.parse_args()
    tag = args.tag
    sfx = f"_{tag}" if tag else ""
    d = np.load(DATA)
    X_raw, y_np, win, atk = d["X"], d["y"].astype(np.int64), d["window"], d["attack"]
    names = [str(a) for a in d["attack_names"]]
    n_win = len(d["t_start"])
    flows_per_window = np.full(n_win, 50_000)
    flow_offsets = np.concatenate([[0], np.cumsum(flows_per_window)])
    ei = torch.tensor(np.stack([np.concatenate([d["edge_src"], d["edge_dst"]]),
                                np.concatenate([d["edge_dst"], d["edge_src"]])]), dtype=torch.long)
    y = torch.from_numpy(y_np)
    rows, cls_rows, score_rows = [], [], []
    for protocol in args.protocols:
        for seed in range(SEEDS):
            parts = window_parts(n_win, flow_offsets, protocol, np.random.default_rng(seed), args.test_start)[win]
            tr, va, te = parts == TRAIN, parts == VAL, parts == TEST
            if args.unseen_only and protocol == "temporal":
                # attack-sending devices of a type seen in training are not scored (they stay in the graph)
                known = np.isin(atk, list(set(atk[tr & (y_np == 1)].tolist())))
                te = te & ~((y_np == 1) & known)
            mu, sd = X_raw[tr].mean(0), X_raw[tr].std(0) + 1e-6
            Xn = ((X_raw - mu) / sd).astype(np.float32)
            x = torch.from_numpy(Xn)
            trt, vat = torch.from_numpy(tr), torch.from_numpy(va)
            preds = {}
            for name, kind in (("GCN", "gcn"), ("GAT", "gat"), ("GraphSAGE", "sage"), ("MLP", "mlp")):
                preds[name], _ = train_gnn(kind, x, ei, y, trt, vat, seed)
            idx = np.flatnonzero(tr)
            preds["Random Forest"] = RandomForestClassifier(200, class_weight="balanced", n_jobs=-1,
                                                            random_state=seed).fit(Xn[idx], y_np[idx]).predict_proba(Xn)[:, 1]
            svm = LinearSVC(class_weight="balanced", dual=False, max_iter=5000, random_state=seed).fit(Xn[idx], y_np[idx])
            preds["SVM (linear)"] = 1 / (1 + np.exp(-svm.decision_function(Xn)))
            preds["Logistic Regression"] = LogisticRegression(class_weight="balanced", max_iter=3000,
                                                              random_state=seed).fit(Xn[idx], y_np[idx]).predict_proba(Xn)[:, 1]
            if seed == 0:
                fake = y.clone()
                fake[trt] = y[trt][torch.randperm(int(tr.sum()), generator=torch.Generator().manual_seed(0))]
                fake[vat] = y[vat][torch.randperm(int(va.sum()), generator=torch.Generator().manual_seed(1))]
                preds["GAT (shuffled labels)"], _ = train_gnn("gat", x, ei, fake, trt, vat, seed)
            seen = set(atk[tr & (y_np == 1)].tolist())
            for name, p in preds.items():
                rows.append({"protocol": protocol, "seed": seed, "model": name, **metrics(y_np[te], p[te])})
                score_rows.append(pd.DataFrame({"protocol": protocol, "seed": seed, "model": name,
                                                "y": y_np[te], "attack": np.array(names)[atk[te]],
                                                "p_attack": p[te].astype(np.float32)}))
                for c in np.unique(atk[te & (y_np == 1)]):
                    sel = te & (atk == c)
                    cls_rows.append({"protocol": protocol, "seed": seed, "model": name, "class": names[c],
                                     "devices": int(sel.sum()), "unseen": c not in seen,
                                     "detection_rate": float((p[sel] >= 0.5).mean())})
            print(f"  {protocol} seed {seed}: test devices {te.sum():,} ({y_np[te].mean():.1%} attack-sending)", flush=True)

    res, cls = pd.DataFrame(rows), pd.DataFrame(cls_rows)
    os.makedirs("4_device_detection/results", exist_ok=True)
    res.to_csv(f"4_device_detection/results/node_classification{sfx}.csv", index=False)
    cls.to_csv(f"4_device_detection/results/node_per_class{sfx}.csv", index=False)
    pd.concat(score_rows).to_csv(f"4_device_detection/results/node_scores{sfx}.csv.gz", index=False)
    order = ["GCN", "GAT", "GraphSAGE", "MLP", "Random Forest", "SVM (linear)", "Logistic Regression", "GAT (shuffled labels)"]
    for protocol in ("random", "temporal"):
        g = res[res.protocol == protocol].groupby("model")[["accuracy", "f1", "mcc", "pr_auc", "fpr"]].agg(["mean", "std"])
        print(f"\n=== DEVICE CLASSIFICATION, {protocol} split (mean +/- std over seeds) ===")
        print(g.reindex(order).round(3).to_string())
        c = cls[cls.protocol == protocol].pivot_table(index="class", columns="model", values="detection_rate")
        print((c.reindex(columns=order[:-1]) * 100).round(0).to_string())
    print(f"Saved: 4_device_detection/results/node_classification{sfx}.csv, 4_device_detection/results/node_per_class{sfx}.csv, 4_device_detection/results/node_scores{sfx}.csv.gz")


if __name__ == "__main__":
    main()
