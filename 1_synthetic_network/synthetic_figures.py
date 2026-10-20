"""
synthetic_figures.py  -  Step 1c: the figures of the synthetic network

What it draws (into figures/)
  synthetic_network.png    the network (blue = normal, orange = compromised)
  synthetic_features.png   the features of normal and compromised devices overlap
  synthetic_curves.png     training and validation loss per epoch for GCN and GAT (mean of 10 folds)
  synthetic_confusion.png  confusion matrices of GAT, GCN, Random Forest and SVM
  synthetic_message.png    message passing, and which neighbours GAT learned to listen to

Run (after build_network.py):  python 1_synthetic_network/synthetic_figures.py
"""

import os
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import networkx as nx
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedKFold, train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.metrics import confusion_matrix, f1_score
from torch_geometric.data import Data
from models import GCN, GAT

FIG = "figures"
os.makedirs(FIG, exist_ok=True)
OUT_NUMBERS = {}
INK, INK2, MUTED, GRID, AXIS = "#1a1a1a", "#4a4945", "#898781", "#e6e5df", "#c3c2b7"
BLUE, ORANGE, GREY, GREEN = "#2a78d6", "#eb6834", "#a3a29b", "#1baf7a"
matplotlib.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans"], "font.size": 9,
    "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "xtick.color": MUTED, "ytick.color": MUTED,
    "xtick.labelcolor": INK2, "ytick.labelcolor": INK2, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.6, "axes.axisbelow": True, "axes.spines.top": False,
    "axes.spines.right": False, "legend.frameon": False})


def save(fig, name):
    fig.savefig(os.path.join(FIG, name + ".png"), dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"  {FIG}/{name}.png")


def r(v, d=3):
    return round(float(v), d)


D = os.path.join("data", "synthetic")
X_raw = np.load(os.path.join(D, "node_features.npy"))
y = np.load(os.path.join(D, "node_labels.npy"))
E = np.load(os.path.join(D, "edge_list.npy"))
ei = torch.tensor(np.concatenate([E.T, E[:, ::-1].T], 1), dtype=torch.long)
anom = y == 1
G = nx.Graph()
G.add_nodes_from(range(len(y)))
G.add_edges_from(map(tuple, E))

# 1. the network
fig, ax = plt.subplots(figsize=(6.4, 4.2))
pos = nx.spring_layout(G, seed=4)
nx.draw_networkx_edges(G, pos, ax=ax, edge_color=AXIS, width=0.7)
nx.draw_networkx_nodes(G, pos, ax=ax, nodelist=list(np.flatnonzero(~anom)), node_color=BLUE, node_size=38,
                       edgecolors="white", linewidths=0.5)
nx.draw_networkx_nodes(G, pos, ax=ax, nodelist=list(np.flatnonzero(anom)), node_color=ORANGE, node_size=70,
                       edgecolors="white", linewidths=0.5)
ax.scatter([], [], color=BLUE, s=30, label=f"normal device ({(~anom).sum()})")
ax.scatter([], [], color=ORANGE, s=50, label=f"compromised device ({anom.sum()})")
ax.legend(loc="lower left", fontsize=8)
ax.axis("off")
save(fig, "synthetic_network")

# 2. feature overlap
names = ["Traffic volume", "Connection frequency", "Avg. packet size (bytes)", "Uptime (hours)"]
fig, axes = plt.subplots(1, 4, figsize=(9.5, 2.1))
for j, (ax, n) in enumerate(zip(axes, names), start=1):
    bins = np.linspace(X_raw[:, j].min(), X_raw[:, j].max(), 14)
    ax.hist(X_raw[~anom, j], bins=bins, color=BLUE, alpha=0.6, label="normal", density=True)
    ax.hist(X_raw[anom, j], bins=bins, color=ORANGE, alpha=0.7, label="compromised", density=True)
    ax.set_title(n, fontsize=8.5, loc="left")
    ax.set_yticks([])
axes[0].legend(fontsize=7.5)
save(fig, "synthetic_features")

# 3. training curves (mean of 10 folds) + epoch table
hist_all = {}
for name, cls in (("GCN", GCN), ("GAT", GAT)):
    H = []
    for fold, (tr, va) in enumerate(RepeatedStratifiedKFold(n_splits=5, n_repeats=2, random_state=7).split(X_raw, y)):
        Xs = StandardScaler().fit(X_raw[tr]).transform(X_raw)
        dd = Data(x=torch.tensor(Xs, dtype=torch.float), edge_index=ei, y=torch.tensor(y, dtype=torch.long))
        m_tr = torch.zeros(len(y), dtype=torch.bool); m_tr[tr] = True
        m_va = torch.zeros(len(y), dtype=torch.bool); m_va[va] = True
        torch.manual_seed(fold)
        m = cls(num_features=Xs.shape[1])
        opt = torch.optim.Adam(m.parameters(), lr=0.01, weight_decay=5e-4)
        w = torch.tensor([1 / (~anom[tr]).sum(), 1 / anom[tr].sum()], dtype=torch.float)
        hist = []
        for ep in range(150):
            m.train()
            opt.zero_grad()
            loss = F.cross_entropy(m(dd.x, dd.edge_index)[m_tr], dd.y[m_tr], weight=w)
            loss.backward()
            opt.step()
            m.eval()
            with torch.no_grad():
                out = m(dd.x, dd.edge_index)
                vl = F.cross_entropy(out[m_va], dd.y[m_va], weight=w).item()
                pr = out.argmax(1).numpy()
            hist.append((loss.item(), vl, (pr[va] == y[va]).mean(), f1_score(y[va], pr[va], zero_division=0)))
        H.append(hist)
    hist_all[name] = np.array(H).mean(0)
fig, axes = plt.subplots(1, 2, figsize=(9, 2.8), sharey=True)
for ax, (name, h) in zip(axes, hist_all.items()):
    ep = np.arange(1, 151)
    ax.plot(ep, h[:, 0], color=INK2, lw=1.5, label="training loss")
    ax.plot(ep, h[:, 1], color=BLUE, lw=1.5, label="validation loss")
    ax2 = ax.twinx()
    ax2.plot(ep, h[:, 2], color=GREEN, lw=1.5, label="validation accuracy")
    ax2.set_ylim(0.5, 1.02)
    ax2.grid(False)
    ax2.spines["right"].set_visible(True)
    ax2.set_ylabel("Validation accuracy", color=GREEN) if name == "GAT" else ax2.set_yticklabels([])
    ax.set_title(f"{name} (mean of 10 folds)", loc="left", fontsize=9)
    ax.set_xlabel("Epoch")
axes[0].set_ylabel("Weighted cross-entropy")
h1, l1 = axes[0].get_legend_handles_labels()
fig.legend(h1 + [plt.Line2D([], [], color=GREEN)], l1 + ["validation accuracy"], ncol=3, loc="upper center",
           bbox_to_anchor=(0.5, 1.07), fontsize=8)
save(fig, "synthetic_curves")
OUT_NUMBERS["syn_epochs"] = [[name, e, r(h[e - 1, 0]), r(h[e - 1, 1]), f"{h[e - 1, 2] * 100:.0f}%"]
                   for name, h in hist_all.items() for e in (1, 10, 25, 50, 100, 150)]

# 4. confusion matrices (5-fold, every device predicted once)
preds = {k: np.zeros(len(y), dtype=int) for k in ("GAT", "GCN", "Random Forest", "SVM")}
for fold, (tr, te) in enumerate(StratifiedKFold(5, shuffle=True, random_state=42).split(X_raw, y)):
    Xs = StandardScaler().fit(X_raw[tr]).transform(X_raw)
    dd = Data(x=torch.tensor(Xs, dtype=torch.float), edge_index=ei, y=torch.tensor(y, dtype=torch.long))
    mk = torch.zeros(len(y), dtype=torch.bool); mk[tr] = True
    w = torch.tensor([1 / (~anom[tr]).sum(), 1 / anom[tr].sum()], dtype=torch.float)
    for name, cls in (("GAT", GAT), ("GCN", GCN)):
        torch.manual_seed(fold)
        m = cls(num_features=Xs.shape[1])
        opt = torch.optim.Adam(m.parameters(), lr=0.01, weight_decay=5e-4)
        for _ in range(150):
            m.train()
            opt.zero_grad()
            F.cross_entropy(m(dd.x, dd.edge_index)[mk], dd.y[mk], weight=w).backward()
            opt.step()
        m.eval()
        with torch.no_grad():
            preds[name][te] = m(dd.x, dd.edge_index).argmax(1).numpy()[te]
    preds["Random Forest"][te] = RandomForestClassifier(200, class_weight="balanced", random_state=fold).fit(
        Xs[tr], y[tr]).predict(Xs[te])
    preds["SVM"][te] = SVC(class_weight="balanced", random_state=fold).fit(Xs[tr], y[tr]).predict(Xs[te])
cmap = matplotlib.colors.LinearSegmentedColormap.from_list("b", ["#f4f8fd", "#86b6ef", "#1c5cab"])
fig, axes = plt.subplots(1, 4, figsize=(9.5, 2.5), sharey=True)
OUT_NUMBERS["syn_cm"] = {}
for ax, (name, p) in zip(axes, preds.items()):
    cm = confusion_matrix(y, p)
    OUT_NUMBERS["syn_cm"][name] = cm.tolist()
    ax.imshow(cm, cmap=cmap, vmin=0, vmax=len(y))
    for (i, j), v in np.ndenumerate(cm):
        ax.text(j, i, v, ha="center", va="center", color="white" if v > 40 else INK, fontsize=11)
    ax.set_xticks([0, 1], ["normal", "compr."])
    ax.set_yticks([0, 1], ["normal", "compromised"])
    ax.set_xlabel("Predicted")
    ax.set_title(name, loc="left", fontsize=9)
    ax.grid(False)
axes[0].set_ylabel("True")
fig.tight_layout(w_pad=1.2)
save(fig, "synthetic_confusion")

# 5. message passing + what GAT listens to
X = StandardScaler().fit_transform(X_raw)
data = Data(x=torch.tensor(X, dtype=torch.float), edge_index=ei, y=torch.tensor(y, dtype=torch.long))
center = max(np.flatnonzero(anom), key=lambda v: sum(anom[u] for u in G[v]))
sub = nx.ego_graph(G, center, radius=2)
torch.manual_seed(0)
from sklearn.model_selection import train_test_split
tr, _ = train_test_split(np.arange(len(y)), test_size=0.3, stratify=y, random_state=0)
mask = torch.zeros(len(y), dtype=torch.bool); mask[tr] = True
gat = GAT(num_features=X.shape[1])
opt = torch.optim.Adam(gat.parameters(), lr=0.01, weight_decay=5e-4)
w = torch.tensor([1 / (~anom[tr]).sum(), 1 / anom[tr].sum()], dtype=torch.float)
for _ in range(150):
    gat.train()
    opt.zero_grad()
    F.cross_entropy(gat(data.x, data.edge_index)[mask], data.y[mask], weight=w).backward()
    opt.step()
gat.eval()
with torch.no_grad():
    _, (aei, att) = gat.conv1(data.x, data.edge_index, return_attention_weights=True)
att = att.mean(1).numpy()
src, dst = aei.numpy()
keep = src != dst
df = pd.DataFrame({"t": anom[dst[keep]], "s": anom[src[keep]], "a": att[keep]})
g = df.groupby(["t", "s"]).a.mean()
OUT_NUMBERS["syn_att"] = {"normal_from_normal": r(g[(False, False)]), "normal_from_anom": r(g[(False, True)]),
                "anom_from_normal": r(g[(True, False)]), "anom_from_anom": r(g[(True, True)])}
fig, (a1, a2) = plt.subplots(1, 2, figsize=(9, 3.3), gridspec_kw={"width_ratios": [1.3, 1]})
p2 = nx.spring_layout(sub, seed=3)
nx.draw_networkx_edges(sub, p2, ax=a1, edge_color=AXIS, width=1)
for u in sub[center]:
    a1.annotate("", xy=p2[center], xytext=p2[u],
                arrowprops=dict(arrowstyle="-|>", color=INK2, lw=1.2, shrinkA=8, shrinkB=10))
nx.draw_networkx_nodes(sub, p2, ax=a1, node_color=[ORANGE if anom[v] else BLUE for v in sub],
                       node_size=[420 if v == center else 150 for v in sub], edgecolors="white")
a1.set_title("(a) A device collects its neighbours' features", fontsize=9, loc="left")
a1.axis("off")
x = np.arange(2)
a2.bar(x - 0.18, [g[(t, False)] for t in (False, True)], 0.34, color=BLUE, label="from normal neighbours")
a2.bar(x + 0.18, [g[(t, True)] for t in (False, True)], 0.34, color=ORANGE, label="from compromised neighbours")
a2.set_xticks(x, ["normal device", "compromised device"])
a2.set_ylabel("Mean attention weight")
a2.set_title("(b) What GAT learned to listen to", fontsize=9, loc="left")
a2.legend(fontsize=7.5, loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=2)
a2.grid(axis="x", visible=False)
save(fig, "synthetic_message")

print("loss and validation accuracy per epoch (mean of 10 folds):")
for row in OUT_NUMBERS["syn_epochs"]:
    print("  %-4s epoch %3d   train loss %.3f   validation loss %.3f   validation accuracy %s" % tuple(row))
