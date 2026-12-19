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

FIG = os.path.join("1_synthetic_network", "figures")
RES = os.path.join("1_synthetic_network", "results")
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


D = os.path.join("1_synthetic_network", "data")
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

# 3. training curves with early stopping (from train_and_compare.py: 1_synthetic_network/results/synthetic_curves.csv)
res = pd.read_csv(os.path.join(RES, "synthetic_results.csv"))
cur = pd.read_csv(os.path.join(RES, "synthetic_curves.csv"))
fig, axes = plt.subplots(1, 2, figsize=(9, 2.8), sharey=True)
OUT_NUMBERS["syn_epochs"] = []
for ax, name in zip(axes, ("GCN", "GAT")):
    g = res[res.model == name]
    f0 = int(g.iloc[(g.best_epoch - g.best_epoch.median()).abs().argsort().iloc[0]].fold)   # a typical fold
    c = cur[(cur.model == name) & (cur.fold == f0)]
    ke = int(g[g.fold == f0].best_epoch.iloc[0])
    ax.plot(c.epoch, c.train_loss, color=INK2, lw=1.5, label="training loss")
    ax.plot(c.epoch, c.val_loss, color=BLUE, lw=1.5, label="validation loss")
    ax.axvline(ke, color=ORANGE, lw=1.2, ls="--", label=f"epoch kept ({ke})")
    ax.axvspan(ke, c.epoch.max(), color=GREY, alpha=0.12, lw=0)
    ax.set_title(f"{name}, fold {f0}: early stopping", loc="left", fontsize=9)
    ax.set_xlabel("Epoch")
    ax.legend(loc="upper right", fontsize=8)
    OUT_NUMBERS["syn_epochs"].append([name, r(g.best_epoch.mean(), 1), r(g.train_loss_at_best.mean()),
                                      r(g.val_loss_at_best.mean())])
axes[0].set_ylabel("Weighted cross-entropy")
save(fig, "synthetic_curves")

# 4. confusion matrices (first 5-fold repeat: every device predicted exactly once)
pr = pd.read_csv(os.path.join(RES, "synthetic_predictions.csv"))
pr = pr[pr.fold < 5]
preds = {}
for name, key in (("GAT", "GAT"), ("GCN", "GCN"), ("Random Forest", "Random Forest"), ("SVM", "SVM (RBF)")):
    q = pr[pr.model == key].sort_values("node")
    preds[name] = q.pred.to_numpy()
cmap = matplotlib.colors.LinearSegmentedColormap.from_list("b", ["#f4f8fd", "#86b6ef", "#1c5cab"])
fig, axes = plt.subplots(1, 4, figsize=(9.5, 2.5), sharey=True)
OUT_NUMBERS["syn_cm"] = {}
for ax, (name, p) in zip(axes, preds.items()):
    cm = confusion_matrix(y[np.sort(pr[pr.model == 'GAT'].node.unique())], p)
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
for _ in range(int(res[res.model == "GAT"].best_epoch.median())):   # epochs chosen by early stopping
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

print("early stopping (mean over folds):")
for row in OUT_NUMBERS["syn_epochs"]:
    print("  %-4s epoch kept %5.1f   train loss %.3f   validation loss %.3f" % tuple(row))
