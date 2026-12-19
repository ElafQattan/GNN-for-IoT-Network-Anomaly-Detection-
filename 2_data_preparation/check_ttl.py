import os
import sys
import argparse
import numpy as np
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import matthews_corrcoef

from prepare_dataset import DEFAULT_OUT
# the shared code lives in the other step folders
sys.path[:0] = [os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", d)
                for d in ("2_data_preparation", "4_device_detection", "5_connection_classification",
                          "6_evaluation_optimization")]
from train_connection_models import TRAIN, TEST, load_cache, assign_parts


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", default=DEFAULT_OUT)
    parser.add_argument("--seeds", type=int, default=4)
    parser.add_argument("--train-max", type=int, default=2_000_000)
    args = parser.parse_args()

    d = load_cache(args.cache)
    feat = [str(f) for f in d["feature_names"]]
    X = d["X"][:, [feat.index("MIN_TTL"), feat.index("MAX_TTL")]]
    y, n = d["y"], len(d["y"])
    print(f"benign flows with MIN_TTL == 0: {(X[y == 0, 0] == 0).mean():.1%}   "
          f"attack flows with MIN_TTL == 64: {(X[y == 1, 0] == 64).mean():.1%}")
    for protocol in ("random", "temporal"):
        mccs = []
        for seed in range(args.seeds):
            rng = np.random.default_rng(seed)
            parts = assign_parts(n, protocol, rng, val_mode="train_windows", window=50_000)
            tr = np.flatnonzero(parts == TRAIN)
            if len(tr) > args.train_max:
                tr = np.sort(rng.choice(tr, args.train_max, replace=False))
            te = np.flatnonzero(parts == TEST)
            tree = DecisionTreeClassifier(max_depth=3, random_state=seed).fit(X[tr], y[tr])
            mccs.append(matthews_corrcoef(y[te], tree.predict(X[te])))
        print(f"{protocol:<9} TTL-only depth-3 tree: MCC = {np.mean(mccs):.3f} +/- {np.std(mccs, ddof=1):.3f}")


if __name__ == "__main__":
    main()
