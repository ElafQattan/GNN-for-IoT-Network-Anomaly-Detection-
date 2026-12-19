"""
GCN and GAT against Random Forest and SVM on the synthetic network (5-fold x 5 repeats).

Against overfitting the GNNs use EARLY STOPPING inside every training fold:
  1. the training fold is split again (stratified 80/20) into FIT and VAL devices,
  2. the GNN trains on FIT and stops when the VAL loss has not improved for 20 epochs,
  3. it is then retrained on the whole training fold for the best number of epochs.
The test fold is never used for any choice. (The first version trained a fixed 150 epochs and
overfitted: GAT training loss 0.098 vs validation loss 0.339 at epoch 150. Those results are kept in
1_synthetic_network/results/synthetic_results_fixed150.csv.)

Outputs: 1_synthetic_network/results/synthetic_results.csv      test metrics per fold and model
         1_synthetic_network/results/synthetic_curves.csv       training / validation loss per epoch
         1_synthetic_network/results/synthetic_predictions.csv  test prediction of every device
"""

import os
import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import RepeatedStratifiedKFold, train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, matthews_corrcoef
from torch_geometric.data import Data

from models import GCN, GAT, train_gnn, train_gnn_early_stop

OUT_DIR = os.path.join("1_synthetic_network", "results")

N_SPLITS, N_REPEATS = 5, 5
VAL_SHARE, PATIENCE = 0.2, 20


def metrics(y_true, y_pred):
    p, r, f1, _ = precision_recall_fscore_support(y_true, y_pred, average="binary", zero_division=0)
    return {"accuracy": accuracy_score(y_true, y_pred), "precision": p, "recall": r, "f1": f1,
            "mcc": matthews_corrcoef(y_true, y_pred)}


def mask(n, idx):
    m = torch.zeros(n, dtype=torch.bool)
    m[idx] = True
    return m


if __name__ == "__main__":
    X_raw = np.load(os.path.join("1_synthetic_network", "data", "node_features.npy"))
    y = np.load(os.path.join("1_synthetic_network", "data", "node_labels.npy"))
    e = np.load(os.path.join("1_synthetic_network", "data", "edge_list.npy"))
    ei = torch.tensor(np.concatenate([e.T, e[:, ::-1].T], 1), dtype=torch.long)
    no_ei = torch.empty((2, 0), dtype=torch.long)
    yt = torch.tensor(y, dtype=torch.long)
    n = len(y)
    print(f"Graph: {n} nodes, {len(e)} edges, {y.sum()} anomalous | {N_SPLITS}-fold x {N_REPEATS} repeats")

    rows, curves, preds = [], [], []
    cv = RepeatedStratifiedKFold(n_splits=N_SPLITS, n_repeats=N_REPEATS, random_state=42)
    for fold, (tr, te) in enumerate(cv.split(X_raw, y)):
        fit_i, val_i = train_test_split(tr, test_size=VAL_SHARE, stratify=y[tr], random_state=fold)
        X = StandardScaler().fit(X_raw[tr]).transform(X_raw)        # scale with training devices only
        x = torch.tensor(X, dtype=torch.float)
        fake = yt.clone()                                            # sanity check: shuffled labels
        fake[tr] = yt[tr][torch.randperm(len(tr), generator=torch.Generator().manual_seed(fold))]

        def record(name, p, extra=None):
            rows.append({"fold": fold, "model": name, **(extra or {}), **metrics(y[te], p[te])})
            preds.extend({"fold": fold, "model": name, "node": int(i), "y": int(y[i]), "pred": int(p[i])} for i in te)

        for name, cls, graph, lab in (("GCN", GCN, ei, yt), ("GAT", GAT, ei, yt),
                                      ("GCN (no edges)", GCN, no_ei, yt), ("GAT (no edges)", GAT, no_ei, yt),
                                      ("GAT (shuffled labels)", GAT, ei, fake)):
            _, best_ep, hist = train_gnn_early_stop(cls, x, graph, lab, mask(n, fit_i), mask(n, val_i), fold,
                                                    patience=PATIENCE)
            curves += [{"fold": fold, "model": name, "epoch": ep, "train_loss": tl, "val_loss": vl}
                       for ep, tl, vl in hist]
            h = {ep: (tl, vl) for ep, tl, vl in hist}
            torch.manual_seed(fold)                                  # retrain on the whole training fold
            m = train_gnn(cls(num_features=x.shape[1]), Data(x=x, edge_index=graph, y=lab), mask(n, tr),
                          epochs=best_ep)
            m.eval()
            with torch.no_grad():
                p = m(x, graph).argmax(1).numpy()
            record(name, p, {"best_epoch": best_ep, "stopped_at": len(hist),
                             "train_loss_at_best": h[best_ep][0], "val_loss_at_best": h[best_ep][1]})

        record("Random Forest", RandomForestClassifier(n_estimators=200, class_weight="balanced",
                                                       random_state=fold).fit(X[tr], y[tr]).predict(X))
        record("SVM (RBF)", SVC(kernel="rbf", class_weight="balanced", random_state=fold).fit(X[tr], y[tr]).predict(X))
        if fold % 5 == 4:
            print(f"  {fold + 1}/{N_SPLITS * N_REPEATS} folds", flush=True)

    os.makedirs(OUT_DIR, exist_ok=True)
    res = pd.DataFrame(rows)
    res.to_csv(os.path.join(OUT_DIR, "synthetic_results.csv"), index=False)
    pd.DataFrame(curves).to_csv(os.path.join(OUT_DIR, "synthetic_curves.csv"), index=False)
    pd.DataFrame(preds).to_csv(os.path.join(OUT_DIR, "synthetic_predictions.csv"), index=False)
    g = res.groupby("model", sort=False)[["mcc", "recall", "precision", "accuracy"]].agg(["mean", "std"])
    print("\n" + "=" * 90)
    print(f"SYNTHETIC GRAPH, {N_SPLITS}-fold x {N_REPEATS} repeats, early stopping (mean +/- std)")
    print("=" * 90)
    print(g.round(3).to_string())
    es = res.dropna(subset=["best_epoch"]).groupby("model", sort=False)[
        ["best_epoch", "train_loss_at_best", "val_loss_at_best"]].mean()
    print("\nEpoch kept by early stopping and the losses there (mean over folds):")
    print(es.round(3).to_string())
    print("Saved: 1_synthetic_network/results/synthetic_results.csv, synthetic_curves.csv, synthetic_predictions.csv")
