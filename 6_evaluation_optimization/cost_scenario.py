"""
Cost scenario: cloud detection against edge detection for one city district.

Cloud: every gateway sends all its flow records to the cloud and pays for the mobile data.
Edge:  every gateway runs the compressed GraphSAGE and sends only alerts; it pays once for the hardware.

Measured inputs (from the data and the result files):
  - size of the NF-ToN-IoT-v3 flow records and how many days they cover
  - model file sizes, from 6_evaluation_optimization/results/edge_real_final.csv (written by compress_models.py)
Assumed inputs (command-line options):
  - number of sites, price of mobile data per GB, hardware price per site, days per month

Step 1  data per site per month   V = size / days * days_per_month
Step 2  cloud cost per year       C_cloud = V * 12 * sites * price_per_gb
Step 3  edge cost (one time)      C_edge  = sites * hardware_per_site
Step 4  payback in months         T = C_edge / (C_cloud / 12)
Step 5  cost after n years        cloud: n * C_cloud, edge: C_edge
Step 6  model update to all sites sites * model_bytes

Usage:
  python 6_evaluation_optimization/cost_scenario.py
  python 6_evaluation_optimization/cost_scenario.py --dataset path/to/NF-ToN-IoT-v3.csv   # measure size and days from the file
  python 6_evaluation_optimization/cost_scenario.py --price-per-gb 0.5 --days-per-month 30
Outputs: 6_evaluation_optimization/results/cost_scenario.csv, 6_evaluation_optimization/figures/cost_roi.png
"""

import argparse
import csv
import os

import pandas as pd

# Measured once on the official NF-ToN-IoT-v3 CSV (used when --dataset is not given)
DATASET_BYTES = 5_302_886_266
DATASET_DAYS_EXACT = 6.0251          # first flow start to last flow end
DATASET_DAYS_ROUNDED = 6             # "6 days of traffic", as in the dataset description


def measure_dataset(path):
    """File size in bytes and days between the first flow start and the last flow end."""
    first, last = None, None
    with open(path, newline="") as f:
        reader = csv.reader(f)
        next(reader)                                  # header
        for row in reader:
            start, end = float(row[0]), float(row[1])  # FLOW_START_MILLISECONDS, FLOW_END_MILLISECONDS
            first = start if first is None else min(first, start)
            last = end if last is None else max(last, end)
    return os.path.getsize(path), (last - first) / 86_400_000


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", help="NF-ToN-IoT-v3 CSV, to measure its size and length (otherwise the saved values)")
    ap.add_argument("--exact-days", action="store_true", help="use the exact recording length instead of 6 days")
    ap.add_argument("--sites", type=int, default=100)
    ap.add_argument("--price-per-gb", type=float, default=2.0, help="mobile data, USD per GB")
    ap.add_argument("--hardware-per-site", type=float, default=85.0, help="gateway hardware, USD, paid once")
    ap.add_argument("--days-per-month", type=float, default=31)
    ap.add_argument("--years", type=int, default=3)
    ap.add_argument("--sizes", default="6_evaluation_optimization/results/edge_real_final.csv")
    args = ap.parse_args()

    if args.dataset:
        size_bytes, days_exact = measure_dataset(args.dataset)
    else:
        size_bytes, days_exact = DATASET_BYTES, DATASET_DAYS_EXACT
    days = days_exact if args.exact_days else DATASET_DAYS_ROUNDED
    size_gb = size_bytes / 1e9

    sizes = pd.read_csv(args.sizes)
    rf_bytes = int(sizes.loc[sizes.variant == "100 trees, depth full", "bytes"].iloc[0])
    sage_bytes = int(sizes.loc[sizes.variant == "pruned 70% + INT8", "bytes"].iloc[0])

    v_month = round(size_gb / days * args.days_per_month, 1)     # rounded to 0.1 GB, as in the report
    c_cloud = v_month * 12 * args.sites * args.price_per_gb
    c_edge = args.sites * args.hardware_per_site
    payback = c_edge / (c_cloud / 12)
    cloud_n, saving = args.years * c_cloud, args.years * c_cloud - c_edge
    rf_update, sage_update = args.sites * rf_bytes, args.sites * sage_bytes

    print(f"Step 1  data per site per month : {size_gb:.2f} GB / {days:g} days * {args.days_per_month:g} = {v_month:.1f} GB")
    print(f"Step 2  cloud cost per year     : {v_month:.1f} * 12 * {args.sites} * ${args.price_per_gb:g} = ${c_cloud:,.0f}"
          f"  (${c_cloud / 12:,.0f} per month)")
    print(f"Step 3  edge cost, one time     : {args.sites} * ${args.hardware_per_site:g} = ${c_edge:,.0f}")
    print(f"Step 4  payback                 : {c_edge:,.0f} / {c_cloud / 12:,.0f} = {payback:.2f} months")
    print(f"Step 5  after {args.years} years            : cloud ${cloud_n:,.0f}, edge ${c_edge:,.0f}, "
          f"saving ${saving:,.0f} ({saving / cloud_n:.0%})")
    print(f"Step 6  model update, {args.sites} sites   : Random Forest {rf_update / 2**30:.1f} GiB, "
          f"GraphSAGE {sage_update / 2**20:.1f} MiB ({rf_bytes / sage_bytes:,.0f} times smaller)")

    os.makedirs("6_evaluation_optimization/results", exist_ok=True)
    pd.DataFrame([{
        "dataset_gb": round(size_gb, 3), "days": round(days, 4), "days_per_month": args.days_per_month,
        "sites": args.sites, "price_per_gb": args.price_per_gb, "hardware_per_site": args.hardware_per_site,
        "gb_per_site_month": round(v_month, 2), "cloud_per_year": round(c_cloud, 2), "edge_once": c_edge,
        "payback_months": round(payback, 3), f"cloud_{args.years}y": round(cloud_n, 2), f"saving_{args.years}y": round(saving, 2),
        "rf_update_bytes": rf_update, "sage_update_bytes": sage_update,
    }]).to_csv("6_evaluation_optimization/results/cost_scenario.csv", index=False)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    months = list(range(0, 12 * args.years + 1))
    fig, ax = plt.subplots(figsize=(7, 3.4))
    ax.plot(months, [m * c_cloud / 12 / 1000 for m in months], color="#9e9e98", lw=2.5, label="cloud detection (send all flows)")
    ax.plot(months, [c_edge / 1000] * len(months), color="#2671d3", lw=2.5, label="edge detection (GraphSAGE on the gateway)")
    ax.axvline(payback, color="#f06a2a", ls="--", lw=1.2)
    ax.text(payback + 0.6, args.years * c_cloud / 1000 * 0.45, f"pays back after\n{payback:.2f} months", color="#f06a2a")
    ax.set_xlabel("Months after deployment")
    ax.set_ylabel("Total cost (thousand USD)")
    ax.set_xlim(0, months[-1]); ax.set_ylim(0, None)
    ax.grid(alpha=0.3); ax.legend(frameon=False, loc="upper left")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    os.makedirs("6_evaluation_optimization/figures", exist_ok=True)
    fig.tight_layout(); fig.savefig("6_evaluation_optimization/figures/cost_roi.png", dpi=200)
    print("Saved 6_evaluation_optimization/results/cost_scenario.csv and 6_evaluation_optimization/figures/cost_roi.png")


if __name__ == "__main__":
    main()
