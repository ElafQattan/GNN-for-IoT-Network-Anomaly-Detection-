"""
check_data.py  -  Step 2b: check the data quality (missing values, repeated flows)
Data-quality audit of NF-ToN-IoT-v3 before trusting any zero-day result.

  RAW CSV (what prepare_dataset.py silently fixes):
    - missing / non-numeric values per feature (prepare fills them with 0)
    - negative and infinite values (normalize() clips negatives to 0)
    - Label vs Attack consistency (Label must be 0 exactly when Attack is Benign)
  CACHE (what the models see, TTL dropped as in the main experiments):
    - constant features
    - exact duplicate flows (identical model features) and label conflicts
      (identical features, different labels)
    - TRAIN->TEST overlap: share of test flows whose exact feature vector also
      occurs in training, per split protocol and per attack class. For a
      zero-day claim this must be ~0 for the held-out attack; for the random
      split it shows how much "memorisation" inflates the score.

Usage:
  python check_data.py <NF-ToN-IoT-v3.csv | official .zip> [--cache path.npz]
"""

import os
import sys
import argparse
import numpy as np
import pandas as pd

from prepare_dataset import (DEFAULT_OUT, CHUNK_ROWS, LABEL_COL, ATTACK_COL,
                                NOT_FEATURES, open_csv)
# the shared code lives in the other step folders
sys.path[:0] = [os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", d)
                for d in ("2_real_data", "3_find_hacked_devices", "4_classify_connections", "5_edge_deployment")]
from train_connection_models import TRAIN, VAL, TEST, assign_parts

DROP = {"MIN_TTL", "MAX_TTL"}


def audit_raw(csv_path):
    with open_csv(csv_path) as f:
        columns = [c.strip() for c in pd.read_csv(f, nrows=0).columns]
    features = [c for c in columns if c not in NOT_FEATURES]
    missing = pd.Series(0, index=features)
    non_numeric = pd.Series(0, index=features)
    negative = pd.Series(0, index=features)
    infinite = pd.Series(0, index=features)
    label_mismatch, total = 0, 0

    with open_csv(csv_path) as f:
        for i, df in enumerate(pd.read_csv(f, chunksize=CHUNK_ROWS, low_memory=False), 1):
            df.columns = [c.strip() for c in df.columns]
            total += len(df)
            raw = df[features]
            num = raw.apply(pd.to_numeric, errors="coerce")
            missing += raw.isna().sum()
            non_numeric += (num.isna() & raw.notna()).sum()
            negative += (num < 0).sum()
            infinite += np.isinf(num.to_numpy(dtype=float)).sum(axis=0)
            benign = df[ATTACK_COL].astype(str).str.strip().str.lower() == "benign"
            label_mismatch += int(((df[LABEL_COL] == 0) != benign).sum())
            print(f"  raw chunk {i}: {total:,} rows", flush=True)

    print("\n=== RAW CSV ===")
    print(f"rows: {total:,}")
    for name, s in (("missing", missing), ("non-numeric", non_numeric),
                    ("negative", negative), ("infinite", infinite)):
        bad = s[s > 0]
        print(f"{name:<12}: {int(s.sum()):,} values in {len(bad)} features"
              + (f" -> {bad.to_dict()}" if len(bad) else ""))
    print(f"Label/Attack mismatches: {label_mismatch:,}")


def row_hashes(X):
    """64-bit hash of each row's exact feature vector."""
    return pd.util.hash_pandas_object(pd.DataFrame(X), index=False).to_numpy()


def overlap(h, parts, attack, names, label):
    test_idx = np.flatnonzero(parts == TEST)
    in_train = np.isin(h[test_idx], np.unique(h[parts == TRAIN]))
    print(f"\n[{label}] test flows whose exact features also occur in TRAIN: "
          f"{in_train.mean():.1%} of {len(test_idx):,}")
    rows = []
    for code, name in enumerate(names):
        sel = attack[test_idx] == code
        if sel.any():
            rows.append((name, int(sel.sum()), in_train[sel].mean()))
    for name, n, share in sorted(rows, key=lambda r: -r[2]):
        print(f"    {name:<12} test={n:>10,}  seen-in-train={share:6.1%}")


def audit_cache(cache_path):
    d = np.load(cache_path)
    names = [str(n) for n in d["attack_names"]]
    feat = [str(n) for n in d["feature_names"]]
    keep = [i for i, n in enumerate(feat) if n not in DROP]
    X = d["X"][:, keep]
    y, attack = d["y"], d["attack"]
    n = len(y)

    print("\n=== CACHE (model features, TTL dropped) ===")
    std = X.std(axis=0)
    const = [feat[keep[i]] for i in np.flatnonzero(std == 0)]
    print(f"features: {X.shape[1]}  constant: {const or 'none'}")

    print("hashing rows...", flush=True)
    h = row_hashes(X)
    uniq, inverse, counts = np.unique(h, return_inverse=True, return_counts=True)
    is_dup = counts[inverse] > 1
    dup_rows = int(is_dup.sum())
    print(f"unique feature vectors: {len(uniq):,} of {n:,} "
          f"({1 - len(uniq) / n:.1%} of rows are repeats of an earlier row)")
    print(f"rows sharing their vector with another row: {dup_rows:,} ({dup_rows / n:.1%})")

    # Label conflicts: same vector, both labels present.
    lab = pd.DataFrame({"g": inverse, "y": y}).groupby("g")["y"].agg(["min", "max", "size"])
    conflict = lab[lab["min"] != lab["max"]]
    print(f"vectors with BOTH labels (benign and attack): {len(conflict):,} "
          f"covering {int(conflict['size'].sum()):,} rows")

    print("\nduplicate share by class (rows whose vector appears more than once):")
    for code, name in enumerate(names):
        sel = attack == code
        print(f"    {name:<12} {sel.sum():>11,}  dup={is_dup[sel].mean():6.1%}")

    rng = np.random.default_rng(0)
    overlap(h, assign_parts(n, "random", rng), attack, names, "random split, seed 0")
    overlap(h, assign_parts(n, "temporal", np.random.default_rng(0), val_mode="train_windows",
                            window=50_000), attack, names, "temporal split (train_windows)")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("csv_path")
    parser.add_argument("--cache", default=DEFAULT_OUT)
    parser.add_argument("--skip-raw", action="store_true")
    args = parser.parse_args()
    if not args.skip_raw:
        audit_raw(args.csv_path)
    audit_cache(args.cache)


if __name__ == "__main__":
    main()
