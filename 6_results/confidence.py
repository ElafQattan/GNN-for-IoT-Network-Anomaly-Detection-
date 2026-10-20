"""
confidence.py  -  Step 6b: confidence intervals over the seeds and how sure the models are
Confidence-score analysis of the device-level models (node classification), from the attack
probability p_v of every test device saved by `train_device_models.py --tag scores`.

For each protocol and model (mean over seeds):
  conf_v = max(p_v, 1 - p_v)                  confidence of the decision
  mean confidence of correct and of wrong decisions
  ECE (10 bins over [0.5, 1]) and Brier score  are the probabilities honest?
  high-confidence alerts (p_v >= 0.9)         precision and share of attackers they contain
And the 95% confidence interval of the MCC over seeds: mean +- t_{0.975,n-1} s / sqrt(n).

Outputs: results/confidence_summary.csv, results/mcc_ci.csv and two figures
(figures/confidence_hist.png).
Usage: python confidence.py [--tag scores]
"""

import argparse
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats

R, OUT = "results", "figures"
INK2, MUTED, GRID, AXIS = "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
BLUE, ORANGE = "#2a78d6", "#eb6834"
matplotlib.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans"], "font.size": 9,
    "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "xtick.color": MUTED, "ytick.color": MUTED,
    "xtick.labelcolor": INK2, "ytick.labelcolor": INK2, "axes.grid": True, "grid.color": GRID,
    "axes.axisbelow": True, "axes.spines.top": False, "axes.spines.right": False,
    "legend.frameon": False, "savefig.bbox": "tight"})
ORDER = ["GraphSAGE", "GAT", "GCN", "MLP", "Random Forest", "SVM (linear)", "Logistic Regression"]
BINS = np.linspace(0.5, 1.0, 11)


def ece(p, y):
    conf = np.maximum(p, 1 - p)
    correct = ((p >= 0.5).astype(int) == y)
    idx = np.clip(np.digitize(conf, BINS) - 1, 0, len(BINS) - 2)
    return sum((idx == b).mean() * abs(correct[idx == b].mean() - conf[idx == b].mean())
               for b in range(len(BINS) - 1) if (idx == b).any())


def per_seed(g):
    p, y = g.p_attack.to_numpy(), g.y.to_numpy()
    conf = np.maximum(p, 1 - p)
    correct = (p >= 0.5).astype(int) == y
    hi = p >= 0.9
    return pd.Series({"conf_correct": conf[correct].mean(), "conf_wrong": conf[~correct].mean() if (~correct).any() else np.nan,
                      "p_attackers": p[y == 1].mean(), "p_normal": p[y == 0].mean(),
                      "ece": ece(p, y), "brier": np.mean((p - y) ** 2),
                      "hi_precision": y[hi].mean() if hi.any() else np.nan, "hi_recall": hi[y == 1].mean(),
                      "hi_fa": hi[y == 0].mean()})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="final")
    sfx = f"_{ap.parse_args().tag}"
    sc = pd.read_csv(f"{R}/node_scores{sfx}.csv.gz")
    sc = sc[sc.model.isin(ORDER)]
    s = pd.DataFrame([{"protocol": k[0], "model": k[1], "seed": k[2], **per_seed(g)}
                      for k, g in sc.groupby(["protocol", "model", "seed"])])
    summ = s.groupby(["protocol", "model"]).mean(numeric_only=True).drop(columns="seed")
    summ.round(6).to_csv(f"{R}/confidence_summary.csv")

    # 95% confidence interval of the MCC over seeds (main result file and the re-run)
    rows = []
    for name, f in (("main", f"{R}/node_classification_final.csv"), ("rerun", f"{R}/node_classification{sfx}.csv")):
        nc = pd.read_csv(f)
        for (proto, model), g in nc[nc.model.isin(ORDER)].groupby(["protocol", "model"]):
            x = g.mcc.to_numpy()
            n, m, sd = len(x), x.mean(), x.std(ddof=1)
            half = stats.t.ppf(0.975, n - 1) * sd / np.sqrt(n)
            rows.append({"source": name, "protocol": proto, "model": model, "n": n, "mean": m, "std": sd,
                         "ci_half": half, "ci_lo": m - half, "ci_hi": m + half})
    ci = pd.DataFrame(rows)
    ci.round(6).to_csv(f"{R}/mcc_ci.csv", index=False)

    pd.set_option("display.width", 200)
    for proto in ("random", "temporal"):
        print(f"\n=== {proto}: confidence (mean over seeds) ===")
        print(summ.loc[proto].reindex(ORDER).round(3).to_string())
    piv = ci.pivot_table(index=["protocol", "model"], columns="source", values="mean")
    print(f"\nMCC: saved final results vs the run tagged '{sfx[1:]}' (pass --tag of a new run to compare):\n",
          piv.round(3).to_string())

    # ---- figure: distribution of the attack probability, temporal split, 3 models
    t = sc[sc.protocol == "temporal"]
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.5), sharey=True)
    edges = np.linspace(0, 1, 21)
    for ax, m in zip(axes, ["GCN", "GraphSAGE", "Random Forest"]):
        g = t[t.model == m]
        for lab, col, ls in ((0, BLUE, "-"), (1, ORANGE, "-")):
            v = g.p_attack[g.y == lab].to_numpy()
            h, _ = np.histogram(v, bins=edges)
            ax.stairs(np.maximum(h / len(v) * 100, 1e-3), edges, color=col, lw=2, baseline=None)
        ax.axvline(0.5, color=INK2, lw=1, ls="--")
        ax.set_title(m, loc="left", fontsize=9, color=INK2)
        ax.set_xlabel("Attack probability $p_v$")
        ax.set_yscale("log")
        ax.set_ylim(0.05, 150)
    axes[0].set_ylabel("Share of devices (%)")
    fig.legend(handles=[plt.Line2D([], [], color=BLUE, lw=2, label="normal devices"),
                        plt.Line2D([], [], color=ORANGE, lw=2, label="attack-sending devices"),
                        plt.Line2D([], [], color=INK2, lw=1, ls="--", label="threshold 0.5")],
               loc="upper right", ncol=3, fontsize=7.5, bbox_to_anchor=(1.0, 1.02))
    fig.suptitle("Temporal split (unseen attacks), 4 seeds", x=0.0, ha="left", fontsize=8.5, color=INK2, y=1.0)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(os.path.join(OUT, "confidence_hist.png"), dpi=220)
    plt.close(fig)
    print(f"Saved: {R}/confidence_summary.csv, {R}/mcc_ci.csv, {OUT}/confidence_hist.png")


if __name__ == "__main__":
    main()
