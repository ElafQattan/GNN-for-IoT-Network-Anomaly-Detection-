"""
paper_figures.py  -  Step 6c: the figures of the paper
The five figures of the ICAISC 2027 paper, drawn with ONE shared style so they look like a set:
every figure is exactly one IEEE column wide (3.5 in), uses the same 7-pt font, and the colours
always mean the same thing:
    orange = attack / attacking device      blue = our GNNs and the zero-day test
    grey   = known attacks / other devices  light shading = training (grey) vs test (orange)

  fig_overview.png   (a) the detector at a gateway, (b) the workflow
  fig_graph.png      device graph of one real test window
  fig_timeline.png   attack types over time with the training / test cut
  fig_confusion.png  confusion matrices on zero-day attacks (devices)
  fig_mcc.png        MCC on known vs zero-day attacks, (a) devices, (b) connections

Run after collect_results.py and confidence.py. Writes to figures/.
"""

import sys
import os
import numpy as np
import pandas as pd
import networkx as nx
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from matplotlib.colors import LinearSegmentedColormap, LogNorm

R, OUT = "results", "figures"
os.makedirs(OUT, exist_ok=True)
W = 3.5                                      # one IEEE column, inches
INK, INK2, MUTED, GRID, AXIS = "#1a1a1a", "#4a4945", "#898781", "#e6e5df", "#c3c2b7"
BLUE, ORANGE, GREY = "#2a78d6", "#eb6834", "#a3a29b"
BLUE_SOFT, ORANGE_SOFT, GREY_SOFT = "#e8f1fc", "#fdeee6", "#f2f2ef"
matplotlib.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans"], "font.size": 7,
    "axes.titlesize": 7.5, "axes.labelsize": 7, "xtick.labelsize": 6.5, "ytick.labelsize": 6.5,
    "legend.fontsize": 6.5, "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "xtick.color": MUTED,
    "ytick.color": MUTED, "xtick.labelcolor": INK2, "ytick.labelcolor": INK2, "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True, "axes.spines.top": False,
    "axes.spines.right": False, "legend.frameon": False, "savefig.bbox": "tight", "savefig.pad_inches": 0.03})
SHORT = {"SVM (linear)": "Linear SVM", "Logistic Regression": "Log. regression"}
MODELS = ["GraphSAGE", "GAT", "GCN", "MLP", "Random Forest", "SVM (linear)", "Logistic Regression"]


def save(fig, name):
    fig.savefig(os.path.join(OUT, name + ".png"), dpi=300)
    plt.close(fig)
    print(f"  {OUT}/{name}.png")


def panel(ax, text):
    ax.set_title(text, loc="left", fontsize=7.5, color=INK, pad=4)


# ---------------------------------------------------------------- 1. overview
def box(ax, x, y, w, h, text, fc=GREY_SOFT, ec=AXIS, bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.2,rounding_size=0.8", fc=fc, ec=ec, lw=0.8))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=6.3, color=INK,
            fontweight="bold" if bold else "normal", linespacing=1.15)


def arrow(ax, x0, y0, x1, y1):
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0), arrowprops=dict(arrowstyle="-|>", color=INK2, lw=0.8))


fig, (axa, axb) = plt.subplots(2, 1, figsize=(W, 3.1), gridspec_kw={"height_ratios": [1.0, 1.1]})
for ax in (axa, axb):
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 40)
    ax.axis("off")
panel(axa, "(a) Detector at the IoT gateway")
for i, (name, y) in enumerate([("Camera", 29), ("Sensor", 21), ("Street light", 13), ("Compromised\ndevice", 4)]):
    bad = i == 3
    box(axa, 1.5, y, 20.5, 6.5, name, fc=ORANGE_SOFT if bad else GREY_SOFT, ec=ORANGE if bad else AXIS)
    arrow(axa, 22.8, y + 3.2, 33.8, 18)
box(axa, 34.5, 6, 35, 24, "1. Build device graph\n(16-min window)\n\n2. Compressed GNN\n(40 KB)", fc=BLUE_SOFT, ec=BLUE)
axa.text(52, 27.6, "Gateway", ha="center", fontsize=6.5, fontweight="bold", color=INK)
arrow(axa, 70.3, 18, 77, 18)
box(axa, 77.5, 11, 21, 14, "Alert to\noperator", fc=ORANGE_SOFT, ec=ORANGE)
panel(axb, "(b) Workflow")
row1 = ["NF-ToN-IoT-v3\n27.5M flows", "Preprocessing", "Windows\nand graphs", "Time split"]
row2 = ["Gateway\ndeployment", "Pruning\n+ 8-bit", "Zero-day\nevaluation", "Train GNNs\n+ baselines"]
w, h, gap, x0 = 21, 11, 4, 1.5
for i, t in enumerate(row1):
    x = x0 + i * (w + gap)
    box(axb, x, 22, w, h, t)
    if i < 3:
        arrow(axb, x + w + 0.6, 27.5, x + w + gap - 0.6, 27.5)
xr = x0 + 3 * (w + gap) + w / 2
arrow(axb, xr, 21.4, xr, 16.1)
for i, t in enumerate(row2):
    x = x0 + i * (w + gap)
    hl = t.startswith("Train")
    box(axb, x, 4.5, w, h, t, fc=BLUE_SOFT if hl else GREY_SOFT, ec=BLUE if hl else AXIS)
    if i > 0:
        arrow(axb, x - 0.6, 10, x - gap + 0.6, 10)
fig.tight_layout(h_pad=0.3)
save(fig, "fig_overview")

# ---------------------------------------------------------------- 2. device graph (one real test window)
d = pd.read_csv("7_neo4j/devices.csv")
c = pd.read_csv("7_neo4j/connections.csv")
G = nx.Graph()
G.add_nodes_from(d.device_id)
G.add_edges_from(zip(c.source, c.target))
att = set(d[d.status == "attack-sending"].device_id)
nb = {v for a in att for v in G[a]}
H = G.subgraph(att | nb).copy()
pos = nx.spring_layout(H, seed=2, k=0.35)
fig, ax = plt.subplots(figsize=(W, 2.3))
nx.draw_networkx_edges(H, pos, ax=ax, edge_color=AXIS, width=0.6)
nx.draw_networkx_nodes(H, pos, ax=ax, nodelist=[v for v in H if v not in att], node_color=BLUE, node_size=22,
                       edgecolors="white", linewidths=0.4)
nx.draw_networkx_nodes(H, pos, ax=ax, nodelist=list(att), node_color=ORANGE, node_size=80,
                       edgecolors="white", linewidths=0.6)
ax.legend(handles=[matplotlib.lines.Line2D([], [], marker="o", ls="", color=ORANGE, ms=5, label="attacking device"),
                   matplotlib.lines.Line2D([], [], marker="o", ls="", color=BLUE, ms=3.5, label="device it talks to")],
          loc="upper right", handletextpad=0.3)
ax.axis("off")
save(fig, "fig_graph")

# ---------------------------------------------------------------- 3. timeline
# the shared code lives in the other step folders
sys.path[:0] = [os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", d)
                for d in ("2_real_data", "3_find_hacked_devices", "4_classify_connections", "5_edge_deployment")]
from prepare_dataset import DEFAULT_OUT
cache = np.load(DEFAULT_OUT)
t, attack, names = cache["t"], cache["attack"], [str(a) for a in cache["attack_names"]]
hours = (t - t[0]) / 3.6e6
bins = np.arange(0, np.ceil(hours.max()) + 1)
cut = hours[int(0.6 * len(t))]
order = sorted(range(len(names)), key=lambda k: np.median(hours[attack == k]))
counts = np.vstack([np.histogram(hours[attack == k], bins=bins)[0] for k in order]).astype(float)
counts[counts == 0] = np.nan
pretty = {"ddos": "DDoS", "dos": "DoS", "xss": "XSS", "mitm": "MITM"}
fig, ax = plt.subplots(figsize=(W, 2.2))
ax.axvspan(0, cut, color=GREY_SOFT, zorder=0)
ax.axvspan(cut, bins[-1], color=ORANGE_SOFT, zorder=0)
ax.imshow(counts, aspect="auto", cmap=LinearSegmentedColormap.from_list("b", ["#bcd6f6", "#0d3b75"]),
          interpolation="nearest", norm=LogNorm(vmin=1, vmax=np.nanmax(counts)),
          extent=[bins[0], bins[-1], len(order) - 0.5, -0.5], zorder=1)
ax.axvline(cut, color=INK2, lw=0.8, zorder=2)
ax.set_yticks(range(len(order)), [pretty.get(names[k], names[k].capitalize()) for k in order])
ax.text(cut / 2, -0.9, "training (60%)", ha="center", va="bottom", fontsize=6.5, color=INK2)
ax.text((cut + bins[-1]) / 2, -0.9, "zero-day test (40%)", ha="center", va="bottom", fontsize=6.5, color=ORANGE)
ax.set_xlabel("Hours since the first flow")
ax.set_xlim(0, bins[-1])
ax.grid(False)
save(fig, "fig_timeline")

# ---------------------------------------------------------------- 4. confusion matrices
sc = pd.read_csv(f"{R}/node_scores_final.csv.gz")
sc = sc[sc.protocol == "temporal"]
cmap = LinearSegmentedColormap.from_list("b", ["#f5f8fc", BLUE])
fig, axes = plt.subplots(2, 2, figsize=(W, 3.0))
for ax, m in zip(axes.flatten(), ["GraphSAGE", "GCN", "Random Forest", "Logistic Regression"]):
    g = sc[sc.model == m]
    pred = (g.p_attack >= 0.5).astype(int)
    k = g.seed.nunique()
    cm = np.array([[((g.y == a) & (pred == b)).sum() / k for b in (0, 1)] for a in (0, 1)])
    rowp = cm / cm.sum(1, keepdims=True)
    ax.imshow(rowp, cmap=cmap, vmin=0, vmax=1)
    for a in (0, 1):
        for b in (0, 1):
            ax.text(b, a, f"{cm[a, b]:,.0f}\n{rowp[a, b] * 100:.1f}%", ha="center", va="center", fontsize=6.5,
                    color="white" if rowp[a, b] > 0.6 else INK, linespacing=1.2)
    ax.set_xticks([0, 1], ["normal", "attack"])
    ax.set_yticks([0, 1], ["normal", "attack"])
    ax.tick_params(length=0)
    ax.set_title(SHORT.get(m, m), fontsize=7.5, color=INK, pad=3)
    ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)
for ax in axes[1]:
    ax.set_xlabel("Predicted")
for ax in axes[:, 0]:
    ax.set_ylabel("True")
fig.tight_layout(w_pad=0.8, h_pad=0.8)
save(fig, "fig_confusion")

# ---------------------------------------------------------------- 5. MCC, known vs zero-day
nc = pd.read_csv(f"{R}/node_classification_final.csv")
dev = nc.groupby(["protocol", "model"]).mcc.mean()
fr = pd.read_csv(f"{R}/nf_ton_iot_v3_results_final.csv")
ren = {"E-GNN (graph)": "GraphSAGE", "E-GAT (graph)": "GAT", "E-GCN (graph)": "GCN", "MLP (no graph)": "MLP"}
fr["model"] = fr.model.replace(ren)
con = fr.groupby(["protocol", "model"]).MCC.mean()
fig, axes = plt.subplots(1, 2, figsize=(W, 2.4), sharey=True)
y = np.arange(len(MODELS))[::-1]
for ax, title, s in ((axes[0], "(a) Devices", dev), (axes[1], "(b) Connections", con)):
    ax.barh(y + 0.2, [s[("random", m)] for m in MODELS], 0.38, color=GREY, label="known attacks")
    ax.barh(y - 0.2, [s[("temporal", m)] for m in MODELS], 0.38, color=BLUE, label="zero-day attacks")
    ax.set_xlim(0, 1)
    ax.set_xticks([0, 0.5, 1.0])
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("MCC")
    panel(ax, title)
axes[0].set_yticks(y, [SHORT.get(m, m) for m in MODELS])
axes[0].tick_params(axis="y", length=0)
fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=2, bbox_to_anchor=(0.55, -0.02))
fig.tight_layout(rect=(0, 0.06, 1, 1), w_pad=0.6)
save(fig, "fig_mcc")
