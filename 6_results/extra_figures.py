"""
extra_figures.py  -  Step 6d: extra figures (seed spread, model size, gateway speed)
Extra result figures for the repository (same style and colours as paper_figures.py), drawn from
the files in results/ only, so they need no dataset:

  mcc_spread.png     device-level MCC per model and seed, with the mean and 95% CI (known vs zero-day)
  edge_tradeoff.png  model size vs MCC: compressed GraphSAGE, Random Forests, TFLite device GNNs
  gateway_speed.png  simulated one-core gateway: time to process each window vs time it took to arrive

Run after collect_results.py, confidence.py and convert_to_tflite.py. Writes to figures/.
"""

import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

R, OUT = "results", "figures"
os.makedirs(OUT, exist_ok=True)
INK, INK2, MUTED, GRID, AXIS = "#1a1a1a", "#4a4945", "#898781", "#e6e5df", "#c3c2b7"
BLUE, ORANGE, GREY = "#2a78d6", "#eb6834", "#a3a29b"
matplotlib.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans"], "font.size": 8,
    "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "xtick.color": MUTED, "ytick.color": MUTED,
    "xtick.labelcolor": INK2, "ytick.labelcolor": INK2, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.6, "axes.axisbelow": True, "axes.spines.top": False,
    "axes.spines.right": False, "legend.frameon": False})
MODELS = ["GraphSAGE", "GAT", "GCN", "MLP", "Random Forest", "SVM (linear)", "Logistic Regression"]
SHORT = {"Random Forest": "RF", "SVM (linear)": "SVM", "Logistic Regression": "Log. reg."}


def save(fig, name):
    fig.savefig(os.path.join(OUT, name + ".png"), dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"  {OUT}/{name}.png")


# ---------------------------------------------------------------- 1. MCC per seed with 95% CI
nc = pd.read_csv(f"{R}/node_classification_final.csv")
ci = pd.read_csv(f"{R}/mcc_ci.csv")
ci = ci[ci.source == "main"]
fig, axes = plt.subplots(1, 2, figsize=(9, 2.9), sharey=True)
rng = np.random.default_rng(0)
for ax, proto, title in ((axes[0], "random", "Known attacks (random split)"),
                         (axes[1], "temporal", "Zero-day attacks (test on the last 40%)")):
    for i, mdl in enumerate(MODELS):
        c = BLUE if i < 3 else GREY
        v = nc[(nc.protocol == proto) & (nc.model == mdl)].mcc.values
        ax.scatter(i + rng.uniform(-0.12, 0.12, len(v)), v, s=14, color=c, alpha=0.55, lw=0)
        r = ci[(ci.protocol == proto) & (ci.model == mdl)]
        if len(r):
            r = r.iloc[0]
            ax.errorbar(i, r["mean"], yerr=r.ci_half, fmt="_", ms=14, mew=2, color=c if i < 3 else INK2,
                        elinewidth=1.4, capsize=4)
    ax.set_xticks(range(len(MODELS)), [SHORT.get(m, m) for m in MODELS], rotation=30, ha="right")
    ax.set_title(title, loc="left", fontsize=8.5, color=INK)
    ax.grid(axis="x", visible=False)
axes[0].set_ylabel("MCC (devices)")
fig.text(0.5, -0.06, "Dots: one run per seed.  Bar: mean with 95% confidence interval.  Blue = GNNs.",
         ha="center", fontsize=7.5, color=INK2)
fig.tight_layout()
save(fig, "mcc_spread")

# ---------------------------------------------------------------- 2. size vs MCC
er = pd.read_csv(f"{R}/edge_real_final.csv").dropna(subset=["mcc"])
tf = pd.read_csv(f"{R}/tflite_edge_final.csv").dropna(subset=["kb"])
fig, ax = plt.subplots(figsize=(6.2, 3.2))
sage = er[er.model == "E-GNN (graph)"]
rf = er[er.model == "Random Forest"]
ax.plot(sage.bytes / 1024, sage.mcc, "o", color=BLUE, ms=6, label="GraphSAGE, connections (pruned / 8-bit)")
ax.plot(rf.bytes / 1024, rf.mcc, "s", color=GREY, ms=6, label="Random Forest, connections")
ax.plot(tf.kb, tf.mcc, "^", color=ORANGE, ms=6, label="GCN / GAT on devices, TensorFlow Lite")
# label only the points the text talks about; the rest sit between them
LABELS = {"dense FP32": ("full model", (6, 4)), "INT8": ("8-bit", (-4, -12)),
          "pruned 70% + INT8": ("70% pruned + 8-bit", (-30, 7)),
          "pruned 90% + INT8": ("90% pruned + 8-bit", (-20, -12)),
          "10 trees, depth 8": ("10 trees, depth 8", (6, -4)), "25 trees, depth 12": ("25 trees, depth 12", (-40, 7)),
          "100 trees, depth full": ("100 trees", (-20, 7))}
for _, r in pd.concat([sage, rf]).iterrows():
    if r.variant in LABELS:
        text, off = LABELS[r.variant]
        ax.annotate(text, (r.bytes / 1024, r.mcc), textcoords="offset points", xytext=off, fontsize=6.5, color=INK2)
for mdl, g in tf.groupby("model"):
    ax.annotate(f"{mdl} (8-bit / 32-bit)", (g.kb.min(), g.mcc.mean()), textcoords="offset points",
                xytext=(-8, 7), fontsize=6.5, color=INK2)
ax.set_xscale("log")
ax.set_xlabel("Model size (KB, log scale)")
ax.set_ylabel("MCC on zero-day test")
ax.legend(loc="lower right", fontsize=7)
ax.set_title("Smaller models: how much quality is lost", loc="left", fontsize=8.5, color=INK)
save(fig, "edge_tradeoff")

# ---------------------------------------------------------------- 3. gateway speed
dm = pd.read_csv(f"{R}/edge_demo_final.csv")
fig, ax = plt.subplots(figsize=(6.2, 2.8))
ax.scatter(dm.arrival_s, dm.processing_s, s=9, color=BLUE, alpha=0.6, lw=0, zorder=3)
ax.set_xscale("log")
ax.set_yscale("log")
lo, hi = dm.arrival_s.min() / 2, dm.arrival_s.max() * 2
ax.set_xlim(lo, hi)
ax.set_ylim(dm.processing_s.min() / 3, hi)
ax.plot([lo, hi], [lo, hi], color=ORANGE, lw=1, ls="--")
ax.text(lo * 1.5, hi / 3, "too slow: traffic would pile up", va="top", color=ORANGE, fontsize=7)
ax.text(3e3, 3e3 / 12, "real-time limit\n(processing = arrival)", ha="left", va="top", color=ORANGE, fontsize=7)
ax.fill_between([lo, hi], [lo, hi], [hi, hi], color=ORANGE, alpha=0.06, lw=0)
ax.set_xlabel("Time the 50,000 flows took to arrive (seconds, log)")
ax.set_ylabel("Time to process them (seconds, log)")
med = dm.processing_s.median()
ax.text(lo * 1.5, med * 4, f"every window processed in ~{med * 1000:.0f} ms (median)", color=BLUE, fontsize=7)
ax.set_title(f"One-core gateway: {len(dm)} windows, {dm.flows.sum():,} flows, "
             f"at least {dm.realtime_factor.min():.1f}x faster than real time",
             loc="left", fontsize=8.5, color=INK)
save(fig, "gateway_speed")
