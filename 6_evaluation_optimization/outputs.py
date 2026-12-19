"""Where results live: every step folder keeps its numbers in results/ and its plots in figures/.

find(name) returns the one file with that name in <step>/results/ or <step>/<part>/results/ (or figures/),
so the evaluation scripts can read results without knowing which step made them.
OUT is where the evaluation itself writes its numbers (6_evaluation_optimization/results);
figure_path(name) is where a figure is saved: in the figures/ folder of the step it is about.
"""
import glob
import os

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
OUT = os.path.join(ROOT, "6_evaluation_optimization", "results")


def find(name):
    hits = sorted(set(p for kind in ("results", "figures")
                      for p in glob.glob(os.path.join(ROOT, "*", kind, name)) +
                      glob.glob(os.path.join(ROOT, "*", "*", kind, name))))
    if not hits:
        raise FileNotFoundError(f"{name} is in no results/ folder; run the step that makes it first")
    if len(hits) > 1:
        raise RuntimeError(f"{name} is in more than one results/ folder: {hits}")
    return hits[0]


# The evaluation scripts draw figures for several steps; each figure is saved with the step it explains.
FIGURE_HOME = {
    "fig_graph": "2_data_preparation", "zd_heterophily": "2_data_preparation",
    "zd_entropy": "3_entropy_features",
    "fig_timeline": "4_device_detection", "fig_confusion": "4_device_detection", "fig_mcc": "4_device_detection",
    "zd_graph_ablation": "4_device_detection", "zd_cross_dataset": "4_device_detection",
    "zd_per_attack": "4_device_detection", "zd_hybrid": "4_device_detection",
}


def figure_path(name):
    """Where figure `name` (without .png) is saved: the figures/ folder of its step (default: step 6)."""
    out = os.path.join(ROOT, FIGURE_HOME.get(name, "6_evaluation_optimization"), "figures")
    os.makedirs(out, exist_ok=True)
    return os.path.join(out, name + ".png")
