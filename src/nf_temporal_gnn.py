"""
nf_temporal_gnn.py
-------------------
Main real-data experiment on NF-ToN-IoT-v3.

RESEARCH QUESTION
-----------------
Does the advantage of graph-based intrusion detection survive a REALISTIC,
time-ordered evaluation - or is it an artifact of the random train/test
split used by most GNN-NIDS papers?

With a random split, flows from the same attack session land in both train
and test, so the test set is "the same attacks, a few seconds apart". In a
real deployment the model is trained on the past and must detect the
future. NF-ToN-IoT-v3 is the first NetFlow release with real timestamps,
which makes this comparison possible.

DESIGN
------
Graph   : flows are cut into consecutive time windows (WINDOW flows each).
          In every window: nodes = IP addresses, edges = flows.
Task    : edge classification - is this flow benign or an attack?
Models  : (all see the same flow features; IPs/ports/timestamps are never features)
  - Random Forest : strong feature-only baseline.
  - RF + graph    : the same RF plus 4 structural features of the flow's
                    window graph (hybrid: graph context without a GNN).
  - MLP           : the GNN's own flow encoder + classifier, with NO graph.
  - E-GNN         : the same encoder + classifier, plus GraphSAGE message
                    passing over the window graph (E-GraphSAGE style).
  MLP vs E-GNN and RF vs RF + graph are clean ablations of graph context.
Protocols (see assign_parts):
  - random         : every flow independently assigned train/val/test (60/20/20),
                     message passing over the whole window (common practice).
  - temporal       : first 60% of time = train, next 20% = val, last 20% = test.
                     Windows never cross these boundaries. In this dataset the
                     attack campaigns are sequential, so train and test share
                     NO attack class: this measures unseen-attack detection.
  - class_temporal : the 60/20/20 time cut is made inside every class, so each
                     class is trained on its past and tested on its future.
  - loao           : leave-one-attack-out - class_temporal with one attack
                     class moved entirely to test (one run per class).
Checks  : per-attack-class recall (flags classes absent from training),
          optional label-shuffle leakage test, mean +/- std over seeds.

Run prepare_nf_ton_iot.py FIRST to build the cache file.

Usage:
  python nf_temporal_gnn.py [--cache path.npz] [--seeds 3] [--shuffle-test]
"""

import argparse
import copy
import os
import time
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, precision_recall_fscore_support,
                             matthews_corrcoef, roc_auc_score, average_precision_score)

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import SAGEConv, GATConv, GCNConv
from torch_geometric.utils import scatter

from prepare_nf_ton_iot import DEFAULT_OUT

RESULTS_DIR = "results"
TRAIN, VAL, TEST = 0, 1, 2
UNUSED = 3      # flows left out of every split (temporal + --val-mode train_windows)


# ---------------------------------------------------------------------
# 1. DATA
# ---------------------------------------------------------------------
def load_cache(path):
    if not os.path.exists(path):
        raise SystemExit(f"Cache not found: {path}\nRun: python prepare_nf_ton_iot.py <NF-ToN-IoT-v3.csv>")
    d = np.load(path)
    return {k: d[k] for k in d.files}


def assign_parts(n, protocol, rng, attack=None, holdout=None, val_mode="next_block", window=None, test_start=0.8):
    """
    Return a (n,) array of TRAIN / VAL / TEST for each time-sorted flow.

      random         : each flow independently, 60/20/20.
      temporal       : global time cut, first 60% / next 20% / last 20%.
                       In NF-ToN-IoT-v3 the attack campaigns run one after
                       another, so this leaves NO attack class shared between
                       train and test - it measures unseen-attack detection.
                       val_mode="train_windows" keeps the same last-20% test
                       but draws validation from the TRAINING period instead:
                       25% of the first-60% windows (of `window` flows) at
                       random, so early stopping sees the training-period
                       class mix, not a different attack campaign. The middle
                       20% is then UNUSED, keeping test identical to next_block.
      class_temporal : the time cut is made INSIDE each class (benign and
                       every attack type): its first 60% of flows train, next
                       20% validate, last 20% test. Every class is seen in
                       training and always tested on its own future traffic.
      loao           : class_temporal, but ALL flows of the `holdout` attack
                       class go to TEST - a controlled zero-day experiment.
    """
    if protocol == "random":
        return rng.choice([TRAIN, VAL, TEST], size=n, p=[0.6, 0.2, 0.2]).astype(np.int8)
    if protocol == "temporal":
        parts = np.full(n, TEST, dtype=np.int8)
        cut_val, cut_test = int(0.6 * n), int(test_start * n)
        if val_mode == "train_windows":
            chunk = np.arange(cut_val) // window
            is_val = rng.random(chunk[-1] + 1) < 0.25
            parts[:cut_val] = np.where(is_val[chunk], VAL, TRAIN)
            parts[cut_val:cut_test] = UNUSED
        else:
            parts[:cut_val] = TRAIN
            parts[cut_val:cut_test] = VAL
        return parts

    parts = np.empty(n, dtype=np.int8)
    for code in np.unique(attack):
        idx = np.flatnonzero(attack == code)          # already in time order
        k = len(idx)
        parts[idx[: int(0.6 * k)]] = TRAIN
        parts[idx[int(0.6 * k): int(0.8 * k)]] = VAL
        parts[idx[int(0.8 * k):]] = TEST
    if protocol == "loao":
        parts[attack == holdout] = TEST
    return parts


def expand_protocols(protocols, attack_names):
    """
    'loao' expands into one run per attack class; 'loao:<class>' runs just
    that class. Returns (label, protocol, holdout code) tuples.
    """
    runs = []
    names = [str(n) for n in attack_names]
    for p in protocols:
        if p == "loao":
            runs += [(f"loao:{name}", "loao", code) for code, name in enumerate(names)
                     if name.lower() != "benign"]
        elif p.startswith("loao:"):
            name = p.split(":", 1)[1]
            if name not in names:
                raise SystemExit(f"Unknown attack class '{name}'. Classes: {names}")
            runs.append((p, "loao", names.index(name)))
        else:
            runs.append((p, p, None))
    return runs


def normalize(X, train_rows):
    """log1p for heavy-tailed byte/packet counts, then z-score with TRAIN statistics only."""
    Xl = np.log1p(np.clip(X, 0, None))
    mean = Xl[train_rows].mean(axis=0)
    std = Xl[train_rows].std(axis=0) + 1e-6
    return ((Xl - mean) / std).astype(np.float32)


def build_windows(src, dst, parts, protocol, window, t=None, minutes=None,
                  sport=None, dport=None, mode="ip"):
    """
    Cut the time-sorted flows into consecutive windows of `window` flows - or,
    when `minutes` is given, of fixed wall-clock length (`t` = flow start ms),
    so window size can be studied in time rather than in flows.
    Temporal windows are cut inside each TRAIN/VAL/TEST block so no window
    mixes past and future. Each window gets local node ids for its nodes.

    mode="ip"     : node = IP address.
    mode="ipport" : node = IP:port endpoint (E-GraphSAGE style). A port scan
                    against one host is then many distinct destination nodes
                    instead of one repeated IP-to-IP edge.
    Ports only shape the graph; they are never model features.
    """
    if mode == "ipport":
        if sport is None or dport is None:
            raise SystemExit("--graph-mode ipport needs a cache with ports "
                             "(re-run prepare_nf_ton_iot.py)")
        src = (src.astype(np.uint64) << np.uint64(16)) | sport.astype(np.uint64)
        dst = (dst.astype(np.uint64) << np.uint64(16)) | dport.astype(np.uint64)
    n = len(src)
    if protocol != "temporal":
        # Parts interleave in time (random / per-class cuts), so windows run
        # over the whole sequence; only `temporal` has contiguous blocks.
        blocks = [(0, n)]
    else:
        edges = np.flatnonzero(np.diff(parts)) + 1
        bounds = np.concatenate([[0], edges, [n]])
        blocks = [(s, e) for s, e in zip(bounds[:-1], bounds[1:]) if parts[s] != UNUSED]

    if minutes:
        bucket = (t - t[0]) // int(minutes * 60_000)
        time_cuts = np.flatnonzero(np.diff(bucket)) + 1

    windows = []
    for start, end in blocks:
        if minutes:
            inner = time_cuts[(time_cuts > start) & (time_cuts < end)]
            cuts = np.concatenate([[start], inner, [end]])
        else:
            cuts = list(range(start, end, window)) + [end]
        for s, e in zip(cuts[:-1], cuts[1:]):
            nodes, inv = np.unique(np.concatenate([src[s:e], dst[s:e]]), return_inverse=True)
            m = e - s
            windows.append({
                "s": s, "e": e, "num_nodes": len(nodes),
                "edge_index": torch.from_numpy(np.stack([inv[:m], inv[m:]]).astype(np.int64)),
                "parts": parts[s:e],
            })
    return windows


# ---------------------------------------------------------------------
# 2. MODELS
# ---------------------------------------------------------------------
class EdgeGNN(nn.Module):
    """
    Flow encoder -> (optional) graph layers over IP nodes -> flow classifier.
    conv selects the graph layer: "sage" (E-GraphSAGE, default), "gat" (graph
    attention) or "gcn" (graph convolution), so the course's GCN and GAT are
    compared on real flows with everything else identical.

    Node features start as the mean embedding of each IP's outgoing and
    incoming flows (IPs carry no features of their own). With use_graph=False
    the model is a plain MLP on the flow's own features - the ablation.
    """
    def __init__(self, num_features, hidden=64, use_graph=True, dropout=0.2, conv="sage"):
        super().__init__()
        self.use_graph = use_graph
        self.encoder = nn.Sequential(nn.Linear(num_features, hidden), nn.ReLU(),
                                     nn.Linear(hidden, hidden), nn.ReLU())
        if use_graph:
            layer = {"sage": SAGEConv, "gat": GATConv, "gcn": GCNConv}[conv]
            self.conv1 = layer(2 * hidden, hidden)
            self.conv2 = layer(hidden, hidden)
        in_dim = 3 * hidden if use_graph else hidden
        self.classifier = nn.Sequential(nn.Linear(in_dim, hidden), nn.ReLU(),
                                        nn.Dropout(dropout), nn.Linear(hidden, 2))
        self.dropout = dropout

    def forward(self, edge_attr, edge_index, num_nodes):
        e = self.encoder(edge_attr)
        if not self.use_graph:
            return self.classifier(e)
        src, dst = edge_index
        h = torch.cat([scatter(e, src, dim=0, dim_size=num_nodes, reduce="mean"),
                       scatter(e, dst, dim=0, dim_size=num_nodes, reduce="mean")], dim=1)
        undirected = torch.cat([edge_index, edge_index.flip(0)], dim=1)
        h = F.relu(self.conv1(h, undirected))
        h = F.dropout(h, self.dropout, self.training)
        h = F.relu(self.conv2(h, undirected))
        return self.classifier(torch.cat([h[src], h[dst], e], dim=1))


# ---------------------------------------------------------------------
# 3. TRAIN / PREDICT
# ---------------------------------------------------------------------
def run_epoch(model, windows, X, labels, part, weights, optimizer=None):
    """One pass over the windows containing `part` flows. Trains if optimizer is given."""
    training = optimizer is not None
    model.train(training)
    total, count = 0.0, 0
    order = np.random.permutation(len(windows)) if training else range(len(windows))
    for i in order:
        w = windows[i]
        mask = torch.from_numpy(w["parts"] == part)
        if not mask.any():
            continue
        with torch.set_grad_enabled(training):
            out = model(X[w["s"]:w["e"]], w["edge_index"], w["num_nodes"])
            loss = F.cross_entropy(out[mask], labels[w["s"]:w["e"]][mask], weight=weights)
        if training:
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        total += loss.item() * mask.sum().item()
        count += mask.sum().item()
    return total / max(count, 1)


def predict(model, windows, X, part):
    model.eval()
    idx, probs = [], []
    with torch.no_grad():
        for w in windows:
            mask = w["parts"] == part
            if not mask.any():
                continue
            out = model(X[w["s"]:w["e"]], w["edge_index"], w["num_nodes"])
            probs.append(torch.softmax(out, dim=1)[torch.from_numpy(mask), 1].numpy())
            idx.append(np.arange(w["s"], w["e"])[mask])
    return np.concatenate(idx), np.concatenate(probs)


def train_neural(use_graph, windows, X, labels, args, seed):
    """Train with early stopping on validation loss; `labels` may be shuffled (leakage test)."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    conv = use_graph if isinstance(use_graph, str) else "sage"
    model = EdgeGNN(X.shape[1], args.hidden, bool(use_graph), conv=conv)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-5)

    counts = np.bincount(np.concatenate([labels[w["s"]:w["e"]].numpy()[w["parts"] == TRAIN]
                                         for w in windows]), minlength=2)
    weights = torch.tensor(counts.sum() / (2.0 * np.maximum(counts, 1)), dtype=torch.float)

    best, best_state, wait = float("inf"), None, 0
    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        train_loss = run_epoch(model, windows, X, labels, TRAIN, weights, optimizer)
        val_loss = run_epoch(model, windows, X, labels, VAL, weights)
        print(f"    epoch {epoch:02d} | train {train_loss:.4f} | val {val_loss:.4f} | "
              f"{time.time() - t0:.0f}s", flush=True)
        if val_loss < best:
            best, best_state, wait = val_loss, copy.deepcopy(model.state_dict()), 0
        else:
            wait += 1
            if wait >= args.patience:
                break
    model.load_state_dict(best_state)
    return model


def window_graph_features(windows, src, dst, dport=None):
    """
    Structural context of each flow within its time window, computed on the
    IP-level graph: flows sent by its source IP, flows received by its
    destination IP, and the number of distinct peers of each. Concatenated to
    the flow features, this gives a feature-based model the graph context
    without message passing - the 'hybrid' model.

    With `dport`, three port-aware features are added. They target port
    scans, which look benign flow by flow and collapse into a single edge on
    an IP-only graph: distinct destination ports the source IP contacts,
    flows on this src->dst IP pair, and distinct destination ports on it.
    """
    G = np.zeros((len(src), 4 if dport is None else 7), dtype=np.float32)
    for w in windows:
        a, b = w["s"], w["e"]
        m = b - a
        _, inv = np.unique(np.concatenate([src[a:b], dst[a:b]]), return_inverse=True)
        s, d = inv[:m].astype(np.int64), inv[m:].astype(np.int64)
        k = int(inv.max()) + 1
        pair = s * k + d
        uniq_pairs = np.unique(pair)
        cols = [
            np.bincount(s, minlength=k)[s],                   # flows sent by src
            np.bincount(d, minlength=k)[d],                   # flows received by dst
            np.bincount(uniq_pairs // k, minlength=k)[s],     # distinct dsts of src
            np.bincount(uniq_pairs % k, minlength=k)[d],      # distinct srcs of dst
        ]
        if dport is not None:
            p = dport[a:b].astype(np.int64)
            pair_ids, pair_inv = np.unique(pair, return_inverse=True)
            src_ports = np.unique(s * 65536 + p)
            pair_ports = np.unique(pair_inv.astype(np.int64) * 65536 + p)
            cols += [
                np.bincount(src_ports // 65536, minlength=k)[s],                  # distinct dports of src
                np.bincount(pair_inv)[pair_inv],                                   # flows on this pair
                np.bincount(pair_ports // 65536, minlength=len(pair_ids))[pair_inv],  # distinct dports on pair
            ]
        G[a:b] = np.stack(cols, axis=1)
    return G


def run_linear_svm(X, y, parts, args, seed):
    """Linear SVM on the normalised flow features (an RBF kernel does not scale to
    millions of flows). The decision value d is mapped to sigmoid(d), so the 0.5
    cut used by compute_metrics is the SVM's own boundary d = 0."""
    from sklearn.svm import LinearSVC
    rng = np.random.default_rng(seed)
    train_idx = np.flatnonzero(parts == TRAIN)
    if len(train_idx) > args.rf_train_max:
        train_idx = rng.choice(train_idx, args.rf_train_max, replace=False)
    clf = LinearSVC(class_weight="balanced", random_state=seed, dual=False, max_iter=5000)
    clf.fit(X[train_idx], y[train_idx])
    test_idx = np.flatnonzero(parts == TEST)
    d = np.concatenate([clf.decision_function(X[test_idx[i:i + 1_000_000]])
                        for i in range(0, len(test_idx), 1_000_000)])
    return test_idx, 1 / (1 + np.exp(-d))


def run_logistic_regression(X, y, parts, args, seed):
    """Logistic regression on the normalised flow features (linear baseline with probabilities)."""
    from sklearn.linear_model import LogisticRegression
    rng = np.random.default_rng(seed)
    train_idx = np.flatnonzero(parts == TRAIN)
    if len(train_idx) > args.rf_train_max:
        train_idx = rng.choice(train_idx, args.rf_train_max, replace=False)
    clf = LogisticRegression(class_weight="balanced", max_iter=2000, random_state=seed)
    clf.fit(X[train_idx], y[train_idx])
    test_idx = np.flatnonzero(parts == TEST)
    probs = np.concatenate([clf.predict_proba(X[test_idx[i:i + 1_000_000]])[:, 1]
                            for i in range(0, len(test_idx), 1_000_000)])
    return test_idx, probs


def run_random_forest(X_raw, y, parts, args, seed):
    rng = np.random.default_rng(seed)
    train_idx = np.flatnonzero(parts == TRAIN)
    if len(train_idx) > args.rf_train_max:
        train_idx = rng.choice(train_idx, args.rf_train_max, replace=False)
    clf = RandomForestClassifier(n_estimators=100, n_jobs=-1, random_state=seed)
    clf.fit(X_raw[train_idx], y[train_idx])
    test_idx = np.flatnonzero(parts == TEST)
    probs = np.concatenate([clf.predict_proba(X_raw[test_idx[i:i + 1_000_000]])[:, 1]
                            for i in range(0, len(test_idx), 1_000_000)])
    return test_idx, probs


# ---------------------------------------------------------------------
# 4. METRICS
# ---------------------------------------------------------------------
def compute_metrics(y_true, scores):
    y_pred = (scores >= 0.5).astype(int)
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="binary", zero_division=0)
    both = len(np.unique(y_true)) == 2
    return {
        "Acc": accuracy_score(y_true, y_pred),
        "BalAcc": balanced_accuracy_score(y_true, y_pred),
        "Prec": precision, "Recall": recall, "F1": f1,
        "MCC": matthews_corrcoef(y_true, y_pred),
        "ROC-AUC": roc_auc_score(y_true, scores) if both else np.nan,
        "PR-AUC": average_precision_score(y_true, scores) if both else np.nan,
    }


def per_class_recall(attack, attack_names, parts, idx, scores):
    """Detection rate per attack class on the test flows (for Benign: share correctly kept benign)."""
    pred = scores >= 0.5
    rows = []
    train_counts = np.bincount(attack[parts == TRAIN], minlength=len(attack_names))
    for code, name in enumerate(attack_names):
        sel = attack[idx] == code
        if not sel.any():
            continue
        rate = (~pred[sel]).mean() if name.lower() == "benign" else pred[sel].mean()
        rows.append({"class": name, "test_flows": int(sel.sum()),
                     "train_flows": int(train_counts[code]), "detection_rate": rate})
    return rows


# ---------------------------------------------------------------------
# 5. MAIN
# ---------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", default=DEFAULT_OUT)
    parser.add_argument("--protocols", nargs="+", default=["random", "temporal"])
    parser.add_argument("--window", type=int, default=50_000)
    parser.add_argument("--window-minutes", type=float, default=None,
                        help="cut graphs by wall-clock time (e.g. 5) instead of every --window flows")
    parser.add_argument("--val-mode", choices=["next_block", "train_windows"], default="next_block",
                        help="temporal only: validate on the next 20%% of time (original) or on random "
                             "training-period windows (fix for the unrepresentative validation set)")
    parser.add_argument("--hidden", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--patience", type=int, default=3)
    parser.add_argument("--seeds", type=int, default=1)
    parser.add_argument("--seed-start", type=int, default=0,
                        help="first seed, so extra runs don't repeat seeds already done")
    parser.add_argument("--append", action="store_true",
                        help="merge with existing result CSVs (re-run protocol/seed rows are replaced)")
    parser.add_argument("--rf-train-max", type=int, default=1_000_000)
    parser.add_argument("--shuffle-test", action="store_true",
                        help="also train E-GNN on shuffled labels (temporal) - must collapse to chance")
    parser.add_argument("--drop-features", nargs="+", default=[],
                        help="feature columns to exclude, e.g. MIN_TTL MAX_TTL (testbed-OS shortcut: "
                             "a TTL-only depth-3 tree already reaches MCC ~0.67)")
    parser.add_argument("--graph-mode", choices=["ip", "ipport"], default="ip",
                        help="graph nodes: IP addresses, or IP:port endpoints (needs ports in the cache)")
    parser.add_argument("--port-features", action="store_true",
                        help="add 3 port-aware structural features to the hybrid RF (needs ports in the cache)")
    parser.add_argument("--models", nargs="+", default=None,
                        help="subset to run, e.g. 'E-GAT (graph)' 'SVM (linear)'; default: RF, RF + graph "
                             "features, MLP, E-GNN. Also available: 'SVM (linear)', 'Logistic Regression', 'E-GAT (graph)', 'E-GCN (graph)'")
    parser.add_argument("--tag", default="",
                        help="suffix for the result CSVs, e.g. 'no_ttl', so ablations don't overwrite")
    parser.add_argument("--test-start", type=float, default=0.8,
                        help="temporal + train_windows: test flows start at this share of the traffic "
                             "(0.6 = no unused middle period)")
    parser.add_argument("--unseen-only", action="store_true",
                        help="temporal: score only benign flows and attack types absent from training")
    args = parser.parse_args()

    d = load_cache(args.cache)
    X_raw, y, attack, attack_names = d["X"], d["y"].astype(np.int64), d["attack"], d["attack_names"]
    if args.drop_features:
        names = list(d["feature_names"])
        unknown = set(args.drop_features) - set(names)
        if unknown:
            raise SystemExit(f"Unknown features {sorted(unknown)}. Available: {names}")
        keep = [i for i, n in enumerate(names) if n not in args.drop_features]
        X_raw = X_raw[:, keep]
        print(f"Dropped features: {args.drop_features}")
    print(f"Loaded {len(y):,} flows x {X_raw.shape[1]} features | attack share {y.mean():.3f}")
    labels = torch.from_numpy(y)

    results, class_rows = [], []
    for label, protocol, holdout in expand_protocols(args.protocols, attack_names):
        for seed in range(args.seed_start, args.seed_start + args.seeds):
            print(f"\n=== protocol={label}  seed={seed} ===")
            parts = assign_parts(len(y), protocol, np.random.default_rng(seed), attack, holdout,
                                 val_mode=args.val_mode, window=args.window, test_start=args.test_start)
            known_attack = np.isin(attack, np.unique(attack[(parts == TRAIN) & (y == 1)])) & (y == 1)
            X = torch.from_numpy(normalize(X_raw, parts == TRAIN))
            windows = build_windows(d["src"], d["dst"], parts, protocol, args.window,
                                    t=d["t"], minutes=args.window_minutes,
                                    sport=d.get("sport"), dport=d.get("dport"), mode=args.graph_mode)
            X_hybrid = np.hstack([X_raw, window_graph_features(
                windows, d["src"], d["dst"], d["dport"] if args.port_features else None)])
            test_y = y[parts == TEST]
            print(f"  windows={len(windows)}  test flows={len(test_y):,}  "
                  f"test attack share={test_y.mean():.3f}")

            runs = {
                "Random Forest": lambda: run_random_forest(X_raw, y, parts, args, seed),
                "RF + graph features": lambda: run_random_forest(X_hybrid, y, parts, args, seed),
                "SVM (linear)": lambda: run_linear_svm(X.numpy(), y, parts, args, seed),
                "Logistic Regression": lambda: run_logistic_regression(X.numpy(), y, parts, args, seed),
            }
            for name, use_graph in (("MLP (no graph)", False), ("E-GNN (graph)", True),
                                    ("E-GAT (graph)", "gat"), ("E-GCN (graph)", "gcn")):
                runs[name] = (lambda g=use_graph: predict(
                    train_neural(g, windows, X, labels, args, seed), windows, X, TEST))
            wanted = args.models or ["Random Forest", "RF + graph features", "MLP (no graph)", "E-GNN (graph)"]
            unknown = set(wanted) - set(runs)
            if unknown:
                raise SystemExit(f"Unknown models {sorted(unknown)}. Available: {list(runs)}")
            runs = {k: runs[k] for k in wanted}

            for name, run in runs.items():
                print(f"  training {name}...", flush=True)
                idx, scores = run()
                if args.unseen_only and protocol == "temporal":
                    # flows of attack types seen in training stay in the graph but are not scored
                    keep = ~known_attack[idx]
                    idx, scores = idx[keep], scores[keep]
                results.append({"protocol": label, "seed": seed, "model": name,
                                **compute_metrics(y[idx], scores)})
                for row in per_class_recall(attack, attack_names, parts, idx, scores):
                    class_rows.append({"protocol": label, "seed": seed, "model": name, **row})

            if args.shuffle_test and protocol in ("temporal", "class_temporal"):
                print("  label-shuffle test (E-GNN)...", flush=True)
                fake = y.copy()
                rng = np.random.default_rng(seed)
                for p in (TRAIN, VAL):
                    fake[parts == p] = rng.permutation(y[parts == p])
                model = train_neural(True, windows, X, torch.from_numpy(fake), args, seed)
                idx, scores = predict(model, windows, X, TEST)
                results.append({"protocol": label, "seed": seed, "model": "E-GNN (shuffled labels)",
                                **compute_metrics(y[idx], scores)})

    # ---- Report ----
    os.makedirs(RESULTS_DIR, exist_ok=True)
    suffix = f"_{args.tag}" if args.tag else ""
    res_path = os.path.join(RESULTS_DIR, f"nf_ton_iot_v3_results{suffix}.csv")
    cls_path = os.path.join(RESULTS_DIR, f"nf_ton_iot_v3_per_class{suffix}.csv")
    res, cls = pd.DataFrame(results), pd.DataFrame(class_rows)
    if args.append:
        for name, path in (("res", res_path), ("cls", cls_path)):
            if os.path.exists(path):
                old = pd.read_csv(path)
                new = res if name == "res" else cls
                done = set(zip(new["protocol"], new["seed"]))
                old = old[[(p, s) not in done for p, s in zip(old["protocol"], old["seed"])]]
                merged = pd.concat([old, new], ignore_index=True)
                if name == "res":
                    res = merged
                else:
                    cls = merged
    res.to_csv(res_path, index=False)
    cls.to_csv(cls_path, index=False)
    args.protocols = list(dict.fromkeys(res["protocol"]))

    metrics = ["Acc", "BalAcc", "Prec", "Recall", "F1", "MCC", "ROC-AUC", "PR-AUC"]
    summary = res.groupby(["protocol", "model"], sort=False)[metrics].agg(["mean", "std"])
    n_seeds = res.groupby("protocol")["seed"].nunique().to_dict()
    print("\n" + "=" * 100)
    print(f"TEST RESULTS (mean +/- std; seeds per protocol: {n_seeds})")
    print("=" * 100)
    print(f"{'Protocol':<10}{'Model':<26}" + "".join(f"{m:>15}" for m in metrics))
    for (protocol, model), row in summary.iterrows():
        cells = "".join(f"{row[(m, 'mean')]:>8.3f}+/-{np.nan_to_num(row[(m, 'std')]):<4.2f}" for m in metrics)
        print(f"{protocol:<10}{model:<26}{cells}")

    print("\n" + "=" * 100)
    print("GRAPH GAIN (E-GNN minus MLP, same features) - the paper's key comparison")
    print("=" * 100)
    have = set(summary.index.get_level_values(1))
    needed = {"E-GNN (graph)", "MLP (no graph)", "RF + graph features", "Random Forest"}
    for protocol in (args.protocols if needed <= have else []):
        g = summary.loc[(protocol, "E-GNN (graph)")]
        m = summary.loc[(protocol, "MLP (no graph)")]
        h = summary.loc[(protocol, "RF + graph features")]
        r = summary.loc[(protocol, "Random Forest")]
        print(f"  {protocol:<22} E-GNN - MLP: dMCC = {g[('MCC', 'mean')] - m[('MCC', 'mean')]:+.3f}  "
              f"dPR-AUC = {g[('PR-AUC', 'mean')] - m[('PR-AUC', 'mean')]:+.3f}   |   "
              f"RF+graph - RF: dMCC = {h[('MCC', 'mean')] - r[('MCC', 'mean')]:+.3f}  "
              f"dPR-AUC = {h[('PR-AUC', 'mean')] - r[('PR-AUC', 'mean')]:+.3f}")

    print("\n" + "=" * 100)
    print("PER-CLASS DETECTION RATE (test set, mean over seeds)  * = class absent from training")
    print("=" * 100)
    pivot = cls.groupby(["protocol", "class", "model"])["detection_rate"].mean().unstack("model")
    flows = cls.groupby(["protocol", "class"])[["test_flows", "train_flows"]].first()
    for (protocol, name), row in pivot.iterrows():
        f = flows.loc[(protocol, name)]
        mark = "*" if f["train_flows"] == 0 else " "
        cells = "".join(f"{c}={row[c]:.3f}  " for c in pivot.columns)
        print(f"  {protocol:<10}{name + mark:<16}test={int(f['test_flows']):>10,}  {cells}")

    print(f"\nSaved: {res_path}, {cls_path}")


if __name__ == "__main__":
    main()
