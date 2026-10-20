"""
convert_to_tflite.py  -  Step 5b: convert GCN and GAT to TensorFlow Lite
Course tool: TensorFlow Lite for edge deployment, on REAL traffic.

The device-classification GCN and GAT (train_device_models.py) are rebuilt in
Keras with dense message passing over each window's device graph, trained on
the temporal split (training period), converted to TensorFlow Lite and run
window by window with the TFLite interpreter, the runtime used on phones,
Raspberry Pi boards and IoT gateways. Graph size varies per window, so the
TFLite models take a dynamic number of devices.

  TFLite FP32          float model
  TFLite INT8 weights  dynamic-range quantization (8-bit weights, float compute)

Reported on the test period (last 20% of time): MCC, attack-sending devices
detected, false alarms, .tflite file size and median latency per window.
Run with a Python that has TensorFlow (no PyTorch needed):  python convert_to_tflite.py
Writes results/tflite_edge.csv and models/{gcn,gat}_devices.tflite.
"""

import os
import time
import numpy as np
import pandas as pd
import tensorflow as tf

DATA = os.path.join("data_raw", "nf-ton-iot-v3", "node_graphs.npz")
SEED, EPOCHS = 0, 40
# optional (defaults reproduce the original run): TEST_START=0.6 tests on 60-100% of the traffic,
# UNSEEN_ONLY=1 skips attack-sending devices of attack types seen in training, TAG=x names the output
TEST_START = float(os.environ.get("TEST_START", 0.8))
UNSEEN_ONLY = os.environ.get("UNSEEN_ONLY") == "1"
SFX = f"_{os.environ['TAG']}" if os.environ.get("TAG") else ""
d = np.load(DATA)
X_raw, y, win = d["X"], d["y"].astype(np.int64), d["window"]
off = d["offsets"]
n_win = len(d["t_start"])
F = X_raw.shape[1]

# same temporal split as train_device_models.py (seed 0)
rng = np.random.default_rng(SEED)
parts = np.full(n_win, 3)
for w in range(n_win):
    start = w * 50_000
    if start < 0.6 * n_win * 50_000:
        parts[w] = 1 if rng.random() < 0.25 else 0
    elif start >= TEST_START * n_win * 50_000:
        parts[w] = 2
tr_nodes = np.isin(win, np.flatnonzero(parts == 0))
mu, sd = X_raw[tr_nodes].mean(0), X_raw[tr_nodes].std(0) + 1e-6
X = ((X_raw - mu) / sd).astype(np.float32)

edges_by_w = {}
for s, t, w in zip(d["edge_src"], d["edge_dst"], d["edge_window"]):
    edges_by_w.setdefault(int(w), []).append((s - off[w], t - off[w]))


def graph(w):
    k = off[w + 1] - off[w]
    A = np.eye(k, dtype=np.float32)
    for s, t in edges_by_w.get(int(w), []):
        A[s, t] = A[t, s] = 1
    deg = A.sum(1)
    a_hat = (A / np.sqrt(deg[:, None] * deg[None, :])).astype(np.float32)   # GCN normalisation
    mask = np.where(A > 0, 0, -1e9).astype(np.float32)                       # GAT: neighbours only
    return X[off[w]:off[w + 1]], a_hat, mask, y[off[w]:off[w + 1]]


class GCNLayer(tf.keras.layers.Layer):
    def __init__(self, units, **kw):
        super().__init__(**kw)
        self.units = units

    def build(self, shapes):
        self.W = self.add_weight(shape=(shapes[0][-1], self.units), initializer="glorot_uniform")
        self.b = self.add_weight(shape=(self.units,), initializer="zeros")

    def call(self, inputs):
        x, a = inputs
        return tf.matmul(a, tf.matmul(x, self.W)) + self.b


class GATLayer(tf.keras.layers.Layer):
    def __init__(self, units, heads, concat=True, **kw):
        super().__init__(**kw)
        self.units, self.heads, self.concat = units, heads, concat

    def build(self, shapes):
        self.W = self.add_weight(shape=(shapes[0][-1], self.heads * self.units), initializer="glorot_uniform")
        self.a_src = self.add_weight(shape=(self.heads, self.units), initializer="glorot_uniform")
        self.a_dst = self.add_weight(shape=(self.heads, self.units), initializer="glorot_uniform")
        self.b = self.add_weight(shape=(self.heads * self.units if self.concat else self.units,), initializer="zeros")

    def call(self, inputs):
        x, mask = inputs
        h = tf.reshape(tf.matmul(x, self.W), (-1, self.heads, self.units))
        s = tf.transpose(tf.reduce_sum(h * self.a_src, -1))
        t = tf.transpose(tf.reduce_sum(h * self.a_dst, -1))
        att = tf.nn.softmax(tf.nn.leaky_relu(s[:, :, None] + t[:, None, :], 0.2) + mask[None], axis=-1)
        out = tf.einsum("hvu,uhf->vhf", att, h)
        out = tf.reshape(out, (-1, self.heads * self.units)) if self.concat else tf.reduce_mean(out, 1)
        return out + self.b


def build(kind):
    x = tf.keras.Input(shape=(F,), name="x")
    a = tf.keras.Input(shape=(None,), name="adj")
    if kind == "GCN":
        out = GCNLayer(2)([tf.keras.layers.ReLU()(GCNLayer(64)([x, a])), a])
    else:
        out = GATLayer(2, 1, concat=False)([tf.keras.layers.ELU()(GATLayer(16, 4)([x, a])), a])
    return tf.keras.Model([x, a], out)


def mcc(t, p):
    tp, tn = ((t == 1) & (p == 1)).sum(), ((t == 0) & (p == 0)).sum()
    fp, fn = ((t == 0) & (p == 1)).sum(), ((t == 1) & (p == 0)).sum()
    den = np.sqrt(float(tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    return float((tp * tn - fp * fn) / den) if den else 0.0


def run_interpreter(blob, xg, adj):
    it = tf.lite.Interpreter(model_content=blob)
    ins = it.get_input_details()
    k = len(xg)
    # the feature input has a fixed last dimension F; the adjacency input is k x k
    # identify inputs by their declared signature: features [-1, F], adjacency [-1, -1]
    is_x = {t["index"]: int(t["shape_signature"][-1]) == F for t in ins}
    for t in ins:
        it.resize_tensor_input(t["index"], [k, F] if is_x[t["index"]] else [k, k])
    it.allocate_tensors()
    for t in ins:
        it.set_tensor(t["index"], xg if is_x[t["index"]] else adj)
    t0 = time.perf_counter()
    it.invoke()
    return it.get_tensor(it.get_output_details()[0]["index"]).argmax(1), (time.perf_counter() - t0) * 1000


train_w = list(np.flatnonzero(parts == 0))
test_w = list(np.flatnonzero(parts == 2))
cache = {w: graph(w) for w in train_w + test_w}
pos = y[tr_nodes].mean()
cw = tf.constant([0.5 / (1 - pos), 0.5 / pos], tf.float32)
truth = np.concatenate([cache[w][3] for w in test_w])
test_nodes = np.concatenate([np.arange(off[w], off[w + 1]) for w in test_w])
score = np.ones(len(truth), bool)
if UNSEEN_ONLY:
    atk = d["attack"]
    known = np.unique(atk[tr_nodes & (y == 1)])
    score = ~((y[test_nodes] == 1) & np.isin(atk[test_nodes], known))
truth = truth[score]
rows = []
os.makedirs("models", exist_ok=True)
for kind in ("GCN", "GAT"):
    tf.keras.utils.set_random_seed(SEED)
    model = build(kind)
    opt = tf.keras.optimizers.Adam(0.005)
    for ep in range(EPOCHS):
        for w in np.random.default_rng(ep).permutation(train_w):
            xg, ah, mk, yg = cache[w]
            with tf.GradientTape() as tape:
                logits = model([xg, ah if kind == "GCN" else mk], training=True)
                loss = tf.reduce_mean(tf.nn.sparse_softmax_cross_entropy_with_logits(yg, logits) * tf.gather(cw, yg))
            opt.apply_gradients(zip(tape.gradient(loss, model.trainable_variables), model.trainable_variables))
    print(f"{kind}: trained", flush=True)

    blobs = {}
    for name, quant in (("TFLite FP32", False), ("TFLite INT8 weights", True)):
        # from_keras_model freezes the weights into the file (variables would not be readable)
        conv = tf.lite.TFLiteConverter.from_keras_model(model)
        if quant:
            conv.optimizations = [tf.lite.Optimize.DEFAULT]
        blobs[name] = conv.convert()
    open(f"models/{kind.lower()}_devices.tflite", "wb").write(blobs["TFLite INT8 weights"])

    for name, blob in {"Keras (TensorFlow)": None, **blobs}.items():
        preds, lats = [], []
        for w in test_w:
            xg, ah, mk, _ = cache[w]
            adj = ah if kind == "GCN" else mk
            if blob is None:
                preds.append(model([xg, adj]).numpy().argmax(1))
            else:
                p, ms = run_interpreter(blob, xg, adj)
                preds.append(p)
                lats.append(ms)
        p = np.concatenate(preds)[score]
        rows.append({"model": kind, "format": name, "mcc": mcc(truth, p), "detected": float(p[truth == 1].mean()),
                     "false_alarms": float(p[truth == 0].mean()), "kb": len(blob) / 1024 if blob else np.nan,
                     "latency_ms_median": float(np.median(lats)) if lats else np.nan,
                     "latency_ms_max": float(np.max(lats)) if lats else np.nan})
        print(rows[-1], flush=True)

res = pd.DataFrame(rows)
os.makedirs("results", exist_ok=True)
res.to_csv(f"results/tflite_edge{SFX}.csv", index=False)
print("\n" + res.round(3).to_string(index=False))
print(f"Saved: results/tflite_edge{SFX}.csv, models/gcn_devices.tflite, models/gat_devices.tflite")
