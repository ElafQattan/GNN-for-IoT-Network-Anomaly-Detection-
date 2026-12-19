"""
The models of the real-data experiments, also on the synthetic network, so that every model has a
synthetic result. Same protocol as train_and_compare.py: 5-fold x 5 repeats (same folds, random_state=42),
GNNs with early stopping on 20% of the training fold, then retrained on the whole fold.

Models: GraphSAGE, SepGNN, MLP (neural, same size as GCN), Logistic Regression, linear SVM,
Decision Tree, XGBoost, XGBoost + neighbour mean.

Output: 1_synthetic_network/results/synthetic_results_more.csv
"""

import os
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.model_selection import RepeatedStratifiedKFold, train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.tree import DecisionTreeClassifier
from torch_geometric.data import Data
from torch_geometric.nn import SAGEConv
from xgboost import XGBClassifier

from models import train_gnn, train_gnn_early_stop
from train_and_compare import metrics, mask, N_SPLITS, N_REPEATS, VAL_SHARE, PATIENCE


def mean_neighbours(h, ei):
    src, dst = ei
    out = torch.zeros_like(h).index_add_(0, dst, h[src])
    deg = torch.zeros(h.shape[0]).index_add_(0, dst, torch.ones(len(dst)))
    return out / deg.clamp(min=1).unsqueeze(1)


class SAGE(nn.Module):
    def __init__(self, num_features, hidden_dim=16):
        super().__init__()
        self.l1, self.l2 = SAGEConv(num_features, hidden_dim), SAGEConv(hidden_dim, 2)

    def forward(self, x, ei):
        return self.l2(F.dropout(F.relu(self.l1(x, ei)), 0.3, self.training), ei)


class MLP(nn.Module):
    def __init__(self, num_features, hidden_dim=16):
        super().__init__()
        self.l1, self.l2 = nn.Linear(num_features, hidden_dim), nn.Linear(hidden_dim, 2)

    def forward(self, x, ei):
        return self.l2(F.dropout(F.relu(self.l1(x)), 0.3, self.training))


class Sep(nn.Module):
    """own features, 1-hop and 2-hop neighbours in separate channels (as in train_device_models.py)"""
    def __init__(self, num_features, hidden_dim=16):
        super().__init__()
        hh = hidden_dim // 2
        self.ego1, self.ego2 = nn.Linear(num_features, hh), nn.Linear(hh, hh)
        self.nb1, self.nb2 = nn.Linear(num_features, hh), nn.Linear(hh, hh)
        self.out = nn.Linear(3 * hh, 2)

    def forward(self, x, ei):
        drop = lambda t: F.dropout(t, 0.3, self.training)
        ego = F.relu(self.ego2(drop(F.relu(self.ego1(x)))))
        n1 = F.relu(self.nb1(mean_neighbours(x, ei)))
        n2 = F.relu(self.nb2(drop(mean_neighbours(n1, ei))))
        return self.out(drop(torch.cat([ego, n1, n2], 1)))


if __name__ == "__main__":
    X_raw = np.load(os.path.join("data", "synthetic", "node_features.npy"))
    y = np.load(os.path.join("data", "synthetic", "node_labels.npy"))
    e = np.load(os.path.join("data", "synthetic", "edge_list.npy"))
    ei = torch.tensor(np.concatenate([e.T, e[:, ::-1].T], 1), dtype=torch.long)
    yt = torch.tensor(y, dtype=torch.long)
    n = len(y)
    rows = []
    cv = RepeatedStratifiedKFold(n_splits=N_SPLITS, n_repeats=N_REPEATS, random_state=42)
    for fold, (tr, te) in enumerate(cv.split(X_raw, y)):
        fit_i, val_i = train_test_split(tr, test_size=VAL_SHARE, stratify=y[tr], random_state=fold)
        X = StandardScaler().fit(X_raw[tr]).transform(X_raw)
        x = torch.tensor(X, dtype=torch.float)
        Xg = np.hstack([X, mean_neighbours(x, ei).numpy()])          # own + neighbour mean

        def record(name, p):
            rows.append({"fold": fold, "model": name, **metrics(y[te], p[te])})

        for name, cls in (("GraphSAGE", SAGE), ("SepGNN", Sep), ("MLP", MLP)):
            _, best_ep, _ = train_gnn_early_stop(cls, x, ei, yt, mask(n, fit_i), mask(n, val_i), fold, patience=PATIENCE)
            torch.manual_seed(fold)
            m = train_gnn(cls(num_features=x.shape[1]), Data(x=x, edge_index=ei, y=yt), mask(n, tr), epochs=best_ep)
            m.eval()
            with torch.no_grad():
                record(name, m(x, ei).argmax(1).numpy())

        record("Logistic Regression", LogisticRegression(class_weight="balanced", max_iter=3000).fit(X[tr], y[tr]).predict(X))
        record("SVM (linear)", LinearSVC(class_weight="balanced", dual=False).fit(X[tr], y[tr]).predict(X))
        record("Decision Tree", DecisionTreeClassifier(class_weight="balanced", min_samples_leaf=5,
                                                       random_state=fold).fit(X[tr], y[tr]).predict(X))
        spw = (y[tr] == 0).sum() / max(1, (y[tr] == 1).sum())
        xgb = lambda: XGBClassifier(n_estimators=600, max_depth=6, learning_rate=0.05, subsample=0.8,
                                    colsample_bytree=0.8, scale_pos_weight=spw, random_state=fold)
        record("XGBoost", xgb().fit(X[tr], y[tr]).predict(X))
        record("XGBoost + neighbour mean", xgb().fit(Xg[tr], y[tr]).predict(Xg))
        if fold % 5 == 4:
            print(f"  {fold + 1}/{N_SPLITS * N_REPEATS} folds", flush=True)

    res = pd.DataFrame(rows)
    os.makedirs("1_synthetic_network/results", exist_ok=True)
    res.to_csv(os.path.join("1_synthetic_network/results", "synthetic_results_more.csv"), index=False)
    print(res.groupby("model", sort=False)[["accuracy", "recall", "mcc"]].agg(["mean", "std"]).round(3).to_string())
    print("Saved: 1_synthetic_network/results/synthetic_results_more.csv")
