"""
train_and_compare.py  -  Step 1b: GCN and GAT against Random Forest and SVM on the synthetic network

What it does
  - 5-fold cross-validation, repeated 5 times (= 25 train/test rounds), because there are only 15
    compromised devices and one split would be too noisy
  - check 1, "no edges": the same GCN/GAT with every link removed. If the score drops,
    the links are what helps
  - check 2, "shuffled labels": GAT trained on random labels must fall to MCC ~ 0 (no hidden bug)

Output
  results/synthetic_results.csv (one row per round and model) and a summary table in the terminal

Run (after build_network.py):  python 1_synthetic_network/train_and_compare.py
"""

import os
import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, matthews_corrcoef
from torch_geometric.data import Data

from models import GCN, GAT, train_gnn

N_SPLITS, N_REPEATS = 5, 5


def metrics(y_true, y_pred):
    p, r, f1, _ = precision_recall_fscore_support(y_true, y_pred, average="binary", zero_division=0)
    return {"accuracy": accuracy_score(y_true, y_pred), "precision": p, "recall": r, "f1": f1,
            "mcc": matthews_corrcoef(y_true, y_pred)}


def gnn_predict(model_cls, data, train_mask, labels=None, seed=0):
    torch.manual_seed(seed)
    d = data if labels is None else Data(x=data.x, edge_index=data.edge_index, y=labels)
    model = train_gnn(model_cls(num_features=data.x.shape[1]), d, train_mask)
    model.eval()
    with torch.no_grad():
        return model(data.x, data.edge_index).argmax(1).numpy()


if __name__ == "__main__":
    from sklearn.preprocessing import StandardScaler
    X_raw = np.load(os.path.join("data", "synthetic", "node_features.npy"))
    y = np.load(os.path.join("data", "synthetic", "node_labels.npy"))
    e = np.load(os.path.join("data", "synthetic", "edge_list.npy"))
    ei = torch.tensor(np.concatenate([e.T, e[:, ::-1].T], 1), dtype=torch.long)
    print(f"Graph: {len(y)} nodes, {len(e)} edges, {y.sum()} anomalous | "
          f"{N_SPLITS}-fold x {N_REPEATS} repeats")

    rows = []
    cv = RepeatedStratifiedKFold(n_splits=N_SPLITS, n_repeats=N_REPEATS, random_state=42)
    for fold, (tr, te) in enumerate(cv.split(X_raw, y)):
        X = StandardScaler().fit(X_raw[tr]).transform(X_raw)        # scale with training nodes only
        x = torch.tensor(X, dtype=torch.float)
        yt = torch.tensor(y, dtype=torch.long)
        data = Data(x=x, edge_index=ei, y=yt)
        no_edges = Data(x=x, edge_index=torch.empty((2, 0), dtype=torch.long), y=yt)
        mask = torch.zeros(len(y), dtype=torch.bool)
        mask[tr] = True
        fake = yt.clone()
        fake[tr] = yt[tr][torch.randperm(len(tr), generator=torch.Generator().manual_seed(fold))]

        preds = {
            "GCN": gnn_predict(GCN, data, mask, seed=fold),
            "GAT": gnn_predict(GAT, data, mask, seed=fold),
            "GCN (no edges)": gnn_predict(GCN, no_edges, mask, seed=fold),
            "GAT (no edges)": gnn_predict(GAT, no_edges, mask, seed=fold),
            "Random Forest": RandomForestClassifier(n_estimators=200, class_weight="balanced",
                                                    random_state=fold).fit(X[tr], y[tr]).predict(X),
            "SVM (RBF)": SVC(kernel="rbf", class_weight="balanced", random_state=fold).fit(X[tr], y[tr]).predict(X),
            "GAT (shuffled labels)": gnn_predict(GAT, data, mask, labels=fake, seed=fold),
        }
        for name, p in preds.items():
            rows.append({"fold": fold, "model": name, **metrics(y[te], p[te])})
        if fold % 5 == 4:
            print(f"  {fold + 1}/{N_SPLITS * N_REPEATS} folds", flush=True)

    res = pd.DataFrame(rows)
    os.makedirs("results", exist_ok=True)
    res.to_csv(os.path.join("results", "synthetic_results.csv"), index=False)
    g = res.groupby("model", sort=False)[["accuracy", "precision", "recall", "f1", "mcc"]].agg(["mean", "std"])
    print("\n" + "=" * 90)
    print(f"SYNTHETIC GRAPH, {N_SPLITS}-fold x {N_REPEATS} repeats (mean +/- std)")
    print("=" * 90)
    print(g.round(3).to_string())
    print("Saved: results/synthetic_results.csv")
