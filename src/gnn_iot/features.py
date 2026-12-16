"""Feature-engineering helpers shared across experiments."""

import numpy as np


def entropy_by(node: np.ndarray, value: np.ndarray, k: int) -> np.ndarray:
    """Entropy in bits for one value category, grouped by node."""
    if len(node) == 0:
        return np.zeros(k, np.float32)

    _, value_codes = np.unique(value, return_inverse=True)
    key = node.astype(np.int64) * (value_codes.max() + 1) + value_codes
    unique_keys, counts = np.unique(key, return_counts=True)
    node_ids = unique_keys // (value_codes.max() + 1)
    totals = np.bincount(node_ids, weights=counts, minlength=k)
    probabilities = counts / totals[node_ids]
    return np.bincount(
        node_ids,
        weights=-probabilities * np.log2(probabilities),
        minlength=k,
    ).astype(np.float32)


def hist_entropy(values: np.ndarray) -> float:
    """Shannon entropy in bits for a one-dimensional value array."""
    _, counts = np.unique(values, return_counts=True)
    probabilities = counts / counts.sum()
    return float(-(probabilities * np.log2(probabilities)).sum())
