# Entropy feature engineering

This substage adds graph-based communication-pattern features to the device snapshots created in Stage 2.

## Why entropy?

For a categorical variable with category probabilities p_i, Shannon entropy is:

$$H(X)=-\\sum_{i=1}^{k}p_i\\log_2 p_i$$

Entropy is low when observations concentrate on a few categories and higher when they are distributed across many categories. Here the categories describe communication behaviour (for example, destination ports or destination devices), not device identity.

## Implementation

The existing implementation is [add_entropy_features.py](../add_entropy_features.py). It reads the device-graph cache and creates the entropy-augmented cache used by the node-detection and cross-dataset experiments. The implementation file remains in its original location in this pass so existing commands and relative paths are not broken.

## Reproduce

Use the exact command and input/output paths documented in [the Stage 2 README](../README.md) and downstream experiment READMEs. The reported zero-day and cross-network comparisons are in [compromised-device detection](../../03_find_hacked_devices/README.md) and [cross-dataset evaluation](../../08_cross_dataset/README.md).

## Interpretation

Entropy features summarize how broadly a device communicates across categories. Their value must be assessed using the same temporal split and the separate cross-dataset test. Do not interpret entropy alone as proof that a device is malicious.
