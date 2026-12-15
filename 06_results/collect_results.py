import os
import shutil
import pandas as pd

R = "results"
FLOW_TAGS = {"random": ["no_ttl_random_long", "real_linear", "real_random_gat_gcn"],
             "temporal": ["zd60", "zd60_linear", "zd60_gat_gcn"]}


def merge(known_file, zeroday_file, out, **kw):
    known = pd.read_csv(f"{R}/{known_file}", **kw)
    zd = pd.read_csv(f"{R}/{zeroday_file}", **kw)
    df = pd.concat([known[known.protocol == "random"], zd[zd.protocol == "temporal"]], ignore_index=True)
    df.to_csv(f"{R}/{out}", index=False)
    print(f"  {out}: {len(df):,} rows")


merge("node_classification_known.csv", "node_classification_zd60.csv", "node_classification_final.csv")
merge("node_per_class_known.csv", "node_per_class_zd60.csv", "node_per_class_final.csv")
merge("node_scores_known.csv.gz", "node_scores_zd60.csv.gz", "node_scores_final.csv.gz")
for kind in ("results", "per_class"):
    parts = []
    for protocol, tags in FLOW_TAGS.items():
        for t in tags:
            d = pd.read_csv(f"{R}/nf_ton_iot_v3_{kind}_{t}.csv")
            d = d[d.protocol == protocol].assign(source=t)
            parts.append(d)
    pd.concat(parts, ignore_index=True).to_csv(f"{R}/nf_ton_iot_v3_{kind}_final.csv", index=False)
    print(f"  nf_ton_iot_v3_{kind}_final.csv")
for src, dst in (("edge_real_seed0_zd60.csv", "edge_real_final.csv"), ("edge_demo_zd60.csv", "edge_demo_final.csv"),
                 ("tflite_edge_zd60.csv", "tflite_edge_final.csv")):
    if os.path.exists(f"{R}/{src}"):
        shutil.copy(f"{R}/{src}", f"{R}/{dst}")
        print(f"  {dst}")
    else:
        print(f"  MISSING {src} (run the zd60 edge experiments first)")
