"""
Figures for the zero-day story. Reads the result CSVs in the steps' results/ folders, saves each zd_*.png in the figures/ folder of the step it is about. Runs in seconds.

  zd_summary.png         the best candidates, zero-day vs a new network
  zd_heterophily.png     why the graph does not help: attackers' neighbours are normal devices
  zd_graph_ablation.png  real vs rewired vs random graph, known attacks vs zero-day
  zd_entropy.png         every model before and after the entropy features (zero-day)
  zd_cross_dataset.png   the same on a network never seen (train ToN-IoT, test BoT-IoT)
  zd_per_attack.png      share of attackers found per attack type on the new network
  zd_hybrid.png          combining XGBoost with GraphSAGE / MLP

Usage: python 6_evaluation_optimization/zero_day_figures.py
"""

import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

from outputs import find, OUT, figure_path
BLUE, ORANGE, AQUA, GREY = "#257de0", "#f47230", "#00b894", "#a6a6a6"
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9.5, "text.color": TEXT, "axes.labelcolor": TEXT2,
    "axes.edgecolor": "#bdbdbd", "xtick.color": TEXT2, "ytick.color": TEXT, "axes.spines.top": False,
    "axes.spines.right": False, "legend.frameon": False, "axes.titleweight": "bold", "axes.titlesize": 10.5,
    "axes.titlelocation": "left"})

SHORT = {"SepGNN (ego + neighbours)": "SepGNN", "XGBoost + neighbour mean": "XGBoost + nb. mean",
         "Logistic Regression": "Logistic reg."}


def save(fig, name):
    os.makedirs(OUT, exist_ok=True)
    fig.savefig(figure_path(name), dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("saved", figure_path(name))


def xgrid(ax, lim=(0, 1)):
    ax.set_xlim(*lim)
    ax.xaxis.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(axis="y", length=0)


def mcc_table(path, by, query=None):
    df = pd.read_csv(find(path))
    if query:
        df = df.query(query)
    return df.groupby(by)["mcc"].agg(["mean", "std"])


def dumbbell(ax, before, after, models, title, after_label, before_label="92 features", legend_loc="lower left"):
    y = np.arange(len(models))[::-1]
    for yi, m in zip(y, models):
        b, a = before.loc[m, "mean"], after.loc[m, "mean"]
        ax.plot([b, a], [yi, yi], color="#cfcfcf", lw=2, zorder=1)
        ax.errorbar(a, yi, xerr=after.loc[m, "std"], fmt="none", ecolor=BLUE, elinewidth=1, alpha=0.5, zorder=2)
        ax.scatter(b, yi, s=46, color=GREY, zorder=3, edgecolor="white", lw=1.5)
        ax.scatter(a, yi, s=58, color=BLUE, zorder=4, edgecolor="white", lw=1.5)
        ax.text(max(a, b) + 0.035 + after.loc[m, "std"], yi, f"{a:.2f}", va="center", fontsize=8.5,
                fontweight="bold" if a == max(after.loc[models, "mean"]) else "normal")
    ax.set_yticks(y, [SHORT.get(m, m) for m in models])
    xgrid(ax, (min(0, before.loc[models, "mean"].min() - 0.05), 1.05))
    ax.set_xlabel("MCC (mean of 4 seeds)")
    ax.set_title(title)
    ax.scatter([], [], s=46, color=GREY, label=before_label)
    ax.scatter([], [], s=58, color=BLUE, label=after_label)
    ax.legend(loc=legend_loc, fontsize=8.5)


def fig_summary():
    zd = mcc_table("graph_ablation_zd60_entropy.csv", "model", "protocol == 'temporal' and graph in ['none','real']")
    nn = mcc_table("cross_dataset_devices_entropy.csv", "model", "setting == 'ton->bot'")
    hy = pd.read_csv(find("hybrid_model.csv")).groupby(["scenario", "model"])["mcc"].agg(["mean", "std"])
    rows = [("XGBoost", zd.loc["XGBoost"], nn.loc["XGBoost"]),
            ("MLP", zd.loc["MLP"], nn.loc["MLP"]),
            ("GraphSAGE", zd.loc["GraphSAGE"], nn.loc["GraphSAGE"]),
            ("XGBoost + MLP\n(stacked)", hy.loc[("zeroday", "XGBoost + MLP (stack)")],
             hy.loc[("newnet", "XGBoost + MLP (stack)")])]
    fig, ax = plt.subplots(figsize=(7.2, 3.3))
    y = np.arange(len(rows))[::-1]
    h = 0.36
    for yi, (name, a, b) in zip(y, rows):
        for off, val, col in ((h / 2 + 0.02, a, BLUE), (-h / 2 - 0.02, b, ORANGE)):
            ax.barh(yi + off, val["mean"], h, color=col, xerr=val["std"], error_kw=dict(ecolor=TEXT2, lw=0.8))
            ax.text(val["mean"] + val["std"] + 0.015, yi + off, f"{val['mean']:.2f}", va="center", fontsize=8.5)
    ax.set_yticks(y, [r[0] for r in rows])
    xgrid(ax, (0, 1))
    ax.set_xlabel("MCC (mean ± std of 4 seeds, all with entropy features)")
    ax.set_title("No single model wins both tests")
    ax.legend(handles=[Patch(color=BLUE, label="Zero-day attacks (same network, unseen attack types)"),
                       Patch(color=ORANGE, label="New network (train ToN-IoT, test BoT-IoT)")],
              loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=1, fontsize=8.5)
    save(fig, "zd_summary")


def fig_heterophily():
    h = pd.read_csv(find("heterophily.csv")).set_index("period")
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.6))
    for ax, col, title in ((axes[0], "attacker_neighbours_normal", "Attacker's neighbours that are normal"),
                           (axes[1], "links_attacker_to_normal", "Links joining an attacker to a normal device")):
        vals = [h.loc["train period", col], h.loc["test period", col]]
        ax.bar([0, 1], vals, 0.55, color=[GREY, BLUE])
        for i, v in enumerate(vals):
            ax.text(i, v + 0.02, f"{v:.1%}", ha="center", fontsize=9, fontweight="bold")
        ax.set_xticks([0, 1], ["training period", "zero-day test period"])
        ax.set_ylim(0, 1.1)
        ax.set_yticks([0, 0.5, 1], ["0%", "50%", "100%"])
        ax.yaxis.grid(True, color=GRID)
        ax.set_axisbelow(True)
        ax.tick_params(axis="x", length=0)
        ax.set_title(title, fontsize=9.5)
    fig.suptitle("Why averaging over neighbours hides a zero-day attacker", x=0.02, ha="left",
                 fontweight="bold", fontsize=10.5, y=1.04)
    fig.tight_layout()
    save(fig, "zd_heterophily")


def fig_graph_ablation():
    df = pd.read_csv(find("graph_ablation_zd60.csv"))
    fig, axes = plt.subplots(1, 2, figsize=(7.6, 2.9), sharey=True)
    gnns, graphs = ["GCN", "GAT", "GraphSAGE"], [("real", BLUE, "real links"), ("rewired", ORANGE, "rewired (same degrees)"),
                                                  ("random", AQUA, "random links")]
    for ax, (prot, title) in zip(axes, (("random", "Known attacks (random split)"),
                                        ("temporal", "Zero-day attacks (later traffic)"))):
        t = df[df.protocol == prot].groupby(["model", "graph"])["mcc"].agg(["mean", "std"])
        x = np.arange(len(gnns))
        for k, (g, col, lab) in enumerate(graphs):
            m = [t.loc[(n, g), "mean"] for n in gnns]
            s = [t.loc[(n, g), "std"] for n in gnns]
            ax.bar(x + (k - 1) * 0.26, m, 0.24, yerr=s, color=col, label=lab, error_kw=dict(ecolor=TEXT2, lw=0.8))
        for name, ls in (("XGBoost", "-"), ("MLP", "--")):
            v = df[(df.protocol == prot) & (df.model == name)]["mcc"].mean()
            ax.axhline(v, color=TEXT2, lw=1, ls=ls)
            ax.text(-0.42, v + 0.015, f"{name} {v:.2f}", va="bottom", fontsize=8, color=TEXT2)
        ax.set_xticks(x, gnns)
        ax.set_ylim(0, 1)
        ax.yaxis.grid(True, color=GRID)
        ax.set_axisbelow(True)
        ax.tick_params(axis="x", length=0)
        ax.set_title(title, fontsize=9.5)
    axes[0].set_ylabel("MCC (4 seeds)")
    axes[0].legend(loc="upper center", bbox_to_anchor=(1.05, -0.12), ncol=3, fontsize=8.5)
    fig.suptitle("Real links help on known attacks, not on zero-day", x=0.02, ha="left", fontweight="bold",
                 fontsize=10.5, y=1.03)
    save(fig, "zd_graph_ablation")


def fig_entropy():
    q = "protocol == 'temporal' and graph in ['none', 'real']"
    base = pd.concat([mcc_table("graph_ablation_zd60.csv", "model", q),
                      mcc_table("graph_ablation_zd60_sep_base.csv", "model", q).loc[["SepGNN (ego + neighbours)"]]])
    ent = mcc_table("graph_ablation_zd60_entropy.csv", "model", q)
    models = ["XGBoost", "XGBoost + neighbour mean", "Random Forest", "Decision Tree", "MLP",
              "SepGNN (ego + neighbours)", "GraphSAGE", "Logistic Regression"]
    models = sorted(models, key=lambda m: -ent.loc[m, "mean"])
    fig, ax = plt.subplots(figsize=(6.8, 3.5))
    dumbbell(ax, base, ent, models, "Zero-day: entropy features raise every model, trees the most", "+ 12 entropy features")
    save(fig, "zd_entropy")


def fig_cross_dataset():
    base = mcc_table("cross_dataset_devices_sep_base.csv", "model", "setting == 'ton->bot'")
    ent = mcc_table("cross_dataset_devices_entropy.csv", "model", "setting == 'ton->bot'")
    models = sorted(ent.index, key=lambda m: -ent.loc[m, "mean"])
    fig, ax = plt.subplots(figsize=(6.8, 3.9))
    dumbbell(ax, base, ent, models, "New network (train ToN-IoT, test BoT-IoT): GNN and MLP transfer, trees do not",
             "+ 12 entropy features", legend_loc="lower right")
    ax.title.set_fontsize(9.5)
    save(fig, "zd_cross_dataset")


def fig_per_attack():
    df = pd.read_csv(find("cross_dataset_devices_per_class_entropy.csv")).query("setting == 'ton->bot'")
    t = df.groupby(["model", "attack"])["recall"].mean()
    attacks = sorted(df.attack.unique())
    models = [("XGBoost", ORANGE), ("MLP", AQUA), ("GraphSAGE", BLUE)]
    fig, ax = plt.subplots(figsize=(6.8, 2.8))
    x = np.arange(len(attacks))
    for k, (m, col) in enumerate(models):
        v = [t.loc[(m, a)] for a in attacks]
        ax.bar(x + (k - 1) * 0.26, v, 0.24, color=col, label=m)
    n = df.groupby("attack")["devices"].first()
    ax.set_xticks(x, [f"{a}\n({n[a]:,} devices)" for a in attacks])
    ax.set_ylim(0, 1.05)
    ax.set_yticks([0, 0.5, 1], ["0%", "50%", "100%"])
    ax.set_ylabel("attackers found")
    ax.yaxis.grid(True, color=GRID)
    ax.set_axisbelow(True)
    ax.tick_params(axis="x", length=0)
    ax.legend(ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.25), fontsize=8.5)
    ax.set_title("New network: attackers found per attack type (with entropy, 4 seeds)")
    save(fig, "zd_per_attack")


def fig_hybrid():
    df = pd.read_csv(find("hybrid_model.csv"))
    t = df.groupby(["scenario", "model"])["mcc"].agg(["mean", "std"])

    def colour(m):
        return GREY if "(" not in m else BLUE if "(mean)" in m else AQUA if "(max)" in m else ORANGE

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.6))
    for ax, (sc, title) in zip(axes, (("zeroday", "Zero-day (ToN-IoT, unseen attack types)"),
                                      ("newnet", "New network (train ToN-IoT, test BoT-IoT)"))):
        s = t.loc[sc].sort_values("mean")
        y = np.arange(len(s))
        ax.barh(y, s["mean"], 0.7, xerr=s["std"], color=[colour(m) for m in s.index],
                error_kw=dict(ecolor=TEXT2, lw=0.8))
        for yi, (m, r) in zip(y, s.iterrows()):
            ax.text(r["mean"] + r["std"] + 0.015, yi, f"{r['mean']:.2f}", va="center", fontsize=8,
                    fontweight="bold" if yi == len(s) - 1 else "normal")
        ax.set_yticks(y, [m.replace("GraphSAGE", "SAGE") for m in s.index], fontsize=8.5)
        xgrid(ax, (0, 1))
        ax.set_xlabel("MCC (4 seeds)")
        ax.set_title(title, fontsize=9.5)
    fig.legend(handles=[Patch(color=c, label=l) for c, l in (
        (GREY, "single model"), (BLUE, "mean (main rule)"), (AQUA, "max"), (ORANGE, "stack (fitted on validation)"))],
               loc="lower center", bbox_to_anchor=(0.55, -0.01), ncol=4, fontsize=8.5)
    fig.suptitle("Combining models: helps on a new network, hurts on zero-day", x=0.02, ha="left",
                 fontweight="bold", fontsize=10.5)
    fig.subplots_adjust(left=0.2, right=0.98, wspace=0.95, bottom=0.2, top=0.86)
    save(fig, "zd_hybrid")


if __name__ == "__main__":
    fig_summary()
    fig_heterophily()
    fig_graph_ablation()
    fig_entropy()
    fig_cross_dataset()
    fig_per_attack()
    fig_hybrid()
