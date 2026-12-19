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


def ports_only(csv_path, out_path):
    parts = {k: [] for k in ("src", "dst", "sport", "dport", "t")}
    with open_csv(csv_path) as f:
        cols = [SRC_COL, DST_COL, "L4_SRC_PORT", "L4_DST_PORT", TIME_COL]
        for i, df in enumerate(pd.read_csv(f, chunksize=CHUNK_ROWS, usecols=lambda c: c.strip() in cols), 1):
            df.columns = [c.strip() for c in df.columns]
            parts["src"].append(ip_to_uint32(df[SRC_COL])); parts["dst"].append(ip_to_uint32(df[DST_COL]))
            parts["sport"].append(df["L4_SRC_PORT"].to_numpy(np.uint16))
            parts["dport"].append(df["L4_DST_PORT"].to_numpy(np.uint16))
            parts["t"].append(df[TIME_COL].to_numpy(np.int64))
            print(f"chunk {i}", flush=True)
    data = {k: np.concatenate(v) for k, v in parts.items()}
    order = np.argsort(data["t"], kind="stable")            # same order as the full cache
    np.savez(out_path, **{k: v[order] for k, v in data.items() if k != "t"})
    print(f"Saved ports of {len(order):,} flows -> {out_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("csv_path")
    parser.add_argument("out_path", nargs="?", default=None,
                        help="default: the NF-ToN-IoT-v3 cache, or its ports file with --ports-only")
    parser.add_argument("--fraction", type=float, default=1.0)
    parser.add_argument("--ports-only", action="store_true",
                        help="save only src/dst IPs and ports (same time order) to out_path, for a cache "
                             "made before ports were stored (used by add_entropy_features.py)")
    args = parser.parse_args()
    if args.ports_only:
        out = args.out_path or os.path.join(os.path.dirname(DEFAULT_OUT), "nf_ton_iot_v3_ports.npz")
        if os.path.abspath(out) == os.path.abspath(DEFAULT_OUT):
            raise SystemExit("--ports-only would overwrite the flow cache; give another output path")
        return ports_only(args.csv_path, out)
    args.out_path = args.out_path or DEFAULT_OUT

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
            # bytes-per-second of a zero-length flow is infinite in some files (BoT-IoT): treat like missing
            parts["X"].append(df[feature_cols].apply(pd.to_numeric, errors="coerce")
                              .replace([np.inf, -np.inf], np.nan).fillna(0).to_numpy(np.float32))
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
