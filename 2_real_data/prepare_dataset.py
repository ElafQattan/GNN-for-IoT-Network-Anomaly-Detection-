"""
prepare_dataset.py  -  Step 2a: read the raw dataset and save it in a compact file
Reads the raw NF-ToN-IoT-v3 CSV (~27.5M flows) in chunks and saves a compact,
time-sorted cache that train_connection_models.py loads in seconds:

  X        : (num_flows, num_features) float32 flow features
  y        : (num_flows,) 0 = benign, 1 = attack
  attack   : (num_flows,) attack-class index into `attack_names`
  src, dst : (num_flows,) IPv4 addresses as uint32 (graph nodes)
  sport, dport : (num_flows,) L4 ports as uint16 (graph structure only)
  t        : (num_flows,) FLOW_START_MILLISECONDS (rows are sorted by it)

LEAKAGE CONTROL: addresses, ports and timestamps are NOT model features.
IPs and ports are only used to build the graph; the timestamp only orders the flows.
In NetFlow datasets these identifiers let a model memorize the testbed
(e.g. "attacker = 192.168.1.30") instead of learning attack behaviour.

Usage:
  python prepare_dataset.py <NF-ToN-IoT-v3.csv | .zip> [output.npz] [--fraction 0.2]

  --fraction  keep a uniform random fraction of flows (time order is kept).
              Default 1.0 (all flows, needs ~10 GB RAM while loading).
"""

import argparse
import os
import zipfile
import numpy as np
import pandas as pd

RANDOM_SEED = 42
CHUNK_ROWS = 2_000_000
DEFAULT_OUT = os.path.join("data_raw", "nf-ton-iot-v3", "nf_ton_iot_v3_cache.npz")

TIME_COL = "FLOW_START_MILLISECONDS"
SRC_COL, DST_COL = "IPV4_SRC_ADDR", "IPV4_DST_ADDR"
LABEL_COL, ATTACK_COL = "Label", "Attack"
# DNS_QUERY_ID is a random transaction id, not behaviour - another memorizable identifier.
NOT_FEATURES = {SRC_COL, DST_COL, "L4_SRC_PORT", "L4_DST_PORT", "DNS_QUERY_ID",
                TIME_COL, "FLOW_END_MILLISECONDS", LABEL_COL, ATTACK_COL}


def open_csv(path):
    """
    Return a file handle to the CSV, reading straight out of a .zip if needed.
    The official zip also holds a small feature-description CSV, so the
    largest CSV inside is taken as the dataset.
    """
    if path.lower().endswith(".zip"):
        zf = zipfile.ZipFile(path)
        members = [i for i in zf.infolist() if i.filename.lower().endswith(".csv")]
        if not members:
            raise SystemExit(f"No CSV found inside {path}")
        return zf.open(max(members, key=lambda i: i.file_size))
    return open(path, "rb")


def ip_to_uint32(series: pd.Series) -> np.ndarray:
    o = series.astype(str).str.split(".", expand=True).to_numpy(np.uint32)
    return (o[:, 0] << 24) | (o[:, 1] << 16) | (o[:, 2] << 8) | o[:, 3]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("csv_path")
    parser.add_argument("out_path", nargs="?", default=DEFAULT_OUT)
    parser.add_argument("--fraction", type=float, default=1.0)
    args = parser.parse_args()

    with open_csv(args.csv_path) as f:
        columns = [c.strip() for c in pd.read_csv(f, nrows=0).columns]
    missing = {TIME_COL, SRC_COL, DST_COL, LABEL_COL, ATTACK_COL} - set(columns)
    if missing:
        raise SystemExit(f"Missing required columns {sorted(missing)}. Found: {columns}")
    feature_cols = [c for c in columns if c not in NOT_FEATURES]

    rng = np.random.default_rng(RANDOM_SEED)
    parts = {k: [] for k in ("X", "y", "attack", "src", "dst", "sport", "dport", "t")}
    total = 0
    with open_csv(args.csv_path) as f:
        for i, df in enumerate(pd.read_csv(f, chunksize=CHUNK_ROWS, low_memory=False), 1):
            df.columns = [c.strip() for c in df.columns]
            total += len(df)
            if args.fraction < 1.0:
                df = df[rng.random(len(df)) < args.fraction]
            parts["X"].append(df[feature_cols].apply(pd.to_numeric, errors="coerce")
                              .fillna(0).to_numpy(np.float32))
            parts["y"].append(df[LABEL_COL].to_numpy(np.int8))
            parts["attack"].append(df[ATTACK_COL].astype(str).str.strip().to_numpy())
            parts["src"].append(ip_to_uint32(df[SRC_COL]))
            parts["dst"].append(ip_to_uint32(df[DST_COL]))
            parts["sport"].append(df["L4_SRC_PORT"].to_numpy(np.uint16))
            parts["dport"].append(df["L4_DST_PORT"].to_numpy(np.uint16))
            parts["t"].append(df[TIME_COL].to_numpy(np.int64))
            print(f"chunk {i}: {total:,} rows read", flush=True)

    data = {k: np.concatenate(v) for k, v in parts.items()}
    attack_codes, attack_names = pd.factorize(data["attack"], sort=True)
    data["attack"] = attack_codes.astype(np.int16)

    order = np.argsort(data["t"], kind="stable")
    data = {k: v[order] for k, v in data.items()}

    os.makedirs(os.path.dirname(args.out_path) or ".", exist_ok=True)
    np.savez(args.out_path, **data, attack_names=np.array(attack_names, dtype=str),
             feature_names=np.array(feature_cols, dtype=str))

    print(f"\nSaved {len(data['y']):,} flows x {len(feature_cols)} features -> {args.out_path}")
    print(f"Unique IPs: {len(np.unique(np.concatenate([data['src'], data['dst']]))):,}")
    print(f"Time span : {(data['t'][-1] - data['t'][0]) / 3.6e6:.1f} hours")
    print("Classes   :")
    for code, name in enumerate(attack_names):
        print(f"  {name:<14}{(data['attack'] == code).sum():>12,}")


if __name__ == "__main__":
    main()
