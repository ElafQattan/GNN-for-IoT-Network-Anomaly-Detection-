"""
build_network.py  -  Step 1a: build the synthetic IoT network (the course task)

What it does
  Builds a network of 100 IoT devices and 200 links with NetworkX. 15 devices are compromised.
  - each device gets 5 features: device type, traffic volume, connection frequency, packet size, uptime
  - the compromised devices have features that overlap with normal devices on purpose,
    but they are linked more to each other (like a botnet), so the clue is in the LINKS

Output
  data/synthetic/node_features.npy, node_labels.npy, edge_list.npy
  figures/synthetic_network.png

Run (from the repository root):  python 1_synthetic_network/build_network.py
"""

import os
import random
import numpy as np
import networkx as nx
import matplotlib.pyplot as plt

# ---------------------------------------------------------------------
# 1. CONFIGURATION
# ---------------------------------------------------------------------
NUM_NODES = 100             # number of IoT devices (course spec: 50-100 nodes, 100-200 edges)
ANOMALY_RATIO = 0.15        # ~15% of devices are anomalous (more anomalies -> sturdier evaluation)
AVG_DEGREE = 4              # average number of connections per device
CLUSTER_REWIRE_PROB = 0.5   # probability an anomalous node's edge is rewired to another anomalous node
RANDOM_SEED = 42
OUT = os.path.join("data", "synthetic")   # where the network is saved

random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)

DEVICE_TYPES = ["camera", "sensor", "thermostat", "smart_plug", "router", "gateway"]


# ---------------------------------------------------------------------
# 2. GENERATE THE NETWORK TOPOLOGY
# ---------------------------------------------------------------------
def build_topology(num_nodes: int, avg_degree: int) -> nx.Graph:
    """
    Create a base network topology using a Watts-Strogatz small-world graph.
    IoT networks (mesh/star hybrids) tend to have hub-like nodes (routers,
    gateways) and locally clustered devices, which small-world graphs
    approximate reasonably well for a course project.
    """
    k = max(2, avg_degree if avg_degree % 2 == 0 else avg_degree + 1)
    graph = nx.watts_strogatz_graph(n=num_nodes, k=k, p=0.15, seed=RANDOM_SEED)
    return graph


# ---------------------------------------------------------------------
# 3. ASSIGN NODE FEATURES AND ANOMALY LABELS
# ---------------------------------------------------------------------
def assign_features_and_labels(graph: nx.Graph, anomaly_ratio: float):
    """
    For each node, assign:
      - device_type      : categorical, encoded as an integer
      - traffic_volume    : mildly elevated but overlapping for anomalies
      - conn_frequency     : how often the device initiates connections
      - avg_packet_size    : bytes per packet
      - uptime_hours       : how long the device has been online
      - label              : 0 = normal, 1 = anomalous

    Feature distributions overlap ON PURPOSE - see module docstring. The
    real separating signal is added afterwards via graph rewiring.
    """
    num_nodes = graph.number_of_nodes()
    num_anomalous = max(1, int(num_nodes * anomaly_ratio))
    anomalous_nodes = set(random.sample(list(graph.nodes()), num_anomalous))

    features = {}
    labels = {}

    for node in graph.nodes():
        is_anomalous = node in anomalous_nodes
        device_type = random.choice(DEVICE_TYPES)

        # Small mean shift + large standard deviation => heavy overlap
        # between the two classes, so no single feature cleanly separates them.
        if is_anomalous:
            traffic_volume = np.random.normal(65, 18)
            conn_frequency = np.random.normal(11, 3.5)
            avg_packet_size = np.random.normal(460, 100)
            uptime_hours = np.random.normal(95, 45)
        else:
            traffic_volume = np.random.normal(50, 15)
            conn_frequency = np.random.normal(8, 3)
            avg_packet_size = np.random.normal(400, 90)
            uptime_hours = np.random.normal(115, 45)

        features[node] = {
            "device_type": DEVICE_TYPES.index(device_type),
            "traffic_volume": max(0, traffic_volume),
            "conn_frequency": max(0, conn_frequency),
            "avg_packet_size": max(0, avg_packet_size),
            "uptime_hours": max(0, uptime_hours),
        }
        labels[node] = int(is_anomalous)

    nx.set_node_attributes(graph, features)
    nx.set_node_attributes(graph, labels, name="label")

    # ---- Structural signal: rewire anomalous nodes toward each other ----
    # This mimics a botnet C2 cluster: compromised devices talk to each
    # other far more than chance would predict.
    #
    # v3 FIX (degree leak): the old version added extra edges to anomalous
    # nodes only, so anomalous devices ended up with ~6.4 links vs ~3.6 for
    # normal ones - the label could be guessed from the link COUNT alone,
    # with no GNN needed. We now use a DEGREE-PRESERVING EDGE SWAP:
    #     (a - n) + (b - m)   ->   (a - b) + (n - m)
    # where a, b are anomalous and n, m are normal. Every device keeps
    # exactly the same number of links; only WHO it talks to changes.
    anomalous_list = sorted(anomalous_nodes)
    for node in anomalous_list:
        neighbors = list(graph.neighbors(node))
        for neighbor in neighbors:
            if neighbor in anomalous_nodes:
                continue  # already connected to another anomalous node
            if random.random() < CLUSTER_REWIRE_PROB:
                swap_toward_anomalous(graph, node, neighbor, anomalous_list, anomalous_nodes)

    # Make sure every anomalous node has at least 2 links to other
    # anomalous nodes (guarantees a detectable cluster even after rewiring),
    # again via degree-preserving swaps instead of adding new edges.
    for node in anomalous_list:
        for _ in range(20):  # attempt cap, avoids an endless loop
            anomalous_neighbors = [n for n in graph.neighbors(node) if n in anomalous_nodes]
            normal_neighbors = [n for n in graph.neighbors(node) if n not in anomalous_nodes]
            if len(anomalous_neighbors) >= 2 or not normal_neighbors:
                break
            swap_toward_anomalous(graph, node, random.choice(normal_neighbors),
                                  anomalous_list, anomalous_nodes)

    return graph, anomalous_nodes


def swap_toward_anomalous(graph: nx.Graph, a, n, anomalous_list: list, anomalous_nodes: set) -> bool:
    """
    Replace edges (a, n) and (b, m) with (a, b) and (n, m), where a and b
    are anomalous and n and m are normal. Degrees of all four nodes stay
    the same. Returns True if a valid swap partner was found.
    """
    partners = []
    for b in anomalous_list:
        if b == a or graph.has_edge(a, b):
            continue
        for m in graph.neighbors(b):
            if m in anomalous_nodes or m == n or graph.has_edge(n, m):
                continue
            partners.append((b, m))
    if not partners:
        return False

    b, m = random.choice(partners)
    graph.remove_edge(a, n)
    graph.remove_edge(b, m)
    graph.add_edge(a, b)
    graph.add_edge(n, m)
    return True


# ---------------------------------------------------------------------
# 4. EXPORT FEATURES TO A NUMPY MATRIX (ready for PyTorch Geometric)
# ---------------------------------------------------------------------
def export_feature_matrix(graph: nx.Graph):
    """
    Returns:
      X       : (num_nodes, num_features) feature matrix
      y       : (num_nodes,) label vector
      edge_list: list of (source, target) tuples
    """
    nodes = sorted(graph.nodes())
    feature_keys = ["device_type", "traffic_volume", "conn_frequency",
                     "avg_packet_size", "uptime_hours"]

    X = np.array([[graph.nodes[n][k] for k in feature_keys] for n in nodes])
    y = np.array([graph.nodes[n]["label"] for n in nodes])
    edge_list = list(graph.edges())

    return X, y, edge_list, nodes


# ---------------------------------------------------------------------
# 5. VISUALIZE THE NETWORK
# ---------------------------------------------------------------------
def plot_network(graph: nx.Graph, anomalous_nodes: set, save_path: str):
    plt.figure(figsize=(10, 8))
    pos = nx.spring_layout(graph, seed=RANDOM_SEED, k=0.3)

    normal_nodes = [n for n in graph.nodes() if n not in anomalous_nodes]

    nx.draw_networkx_edges(graph, pos, alpha=0.3, edge_color="gray")
    nx.draw_networkx_nodes(graph, pos, nodelist=normal_nodes,
                            node_color="#4C9AFF", node_size=120, label="Normal device")
    nx.draw_networkx_nodes(graph, pos, nodelist=list(anomalous_nodes),
                            node_color="#FF5630", node_size=220, label="Anomalous device")

    plt.title(f"Synthetic IoT Network  ({graph.number_of_nodes()} nodes, "
              f"{graph.number_of_edges()} edges, {len(anomalous_nodes)} anomalous)")
    plt.legend(scatterpoints=1)
    plt.axis("off")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    print(f"Saved network plot to: {save_path}")


# ---------------------------------------------------------------------
# 6. MAIN
# ---------------------------------------------------------------------
if __name__ == "__main__":
    graph = build_topology(NUM_NODES, AVG_DEGREE)
    graph, anomalous_nodes = assign_features_and_labels(graph, ANOMALY_RATIO)
    X, y, edge_list, nodes = export_feature_matrix(graph)

    print("=" * 50)
    print("Synthetic IoT Network Summary")
    print("=" * 50)
    print(f"Nodes            : {graph.number_of_nodes()}")
    print(f"Edges            : {graph.number_of_edges()}")
    print(f"Anomalous nodes  : {len(anomalous_nodes)} "
          f"({100 * len(anomalous_nodes) / graph.number_of_nodes():.1f}%)")
    print(f"Feature matrix X : shape {X.shape}")
    print(f"Label vector y   : shape {y.shape}")
    print()
    print("First 5 rows of feature matrix (device_type, traffic_volume, "
          "conn_frequency, avg_packet_size, uptime_hours):")
    print(np.round(X[:5], 2))
    print()
    print("Corresponding labels:", y[:5])

    # Save outputs for later steps (e.g. loading into PyTorch Geometric)
    os.makedirs(OUT, exist_ok=True)
    np.save(os.path.join(OUT, "node_features.npy"), X)
    np.save(os.path.join(OUT, "node_labels.npy"), y)
    np.save(os.path.join(OUT, "edge_list.npy"), np.array(edge_list))
    print(f"\nSaved: {OUT}/node_features.npy, node_labels.npy, edge_list.npy")

    os.makedirs("figures", exist_ok=True)
    plot_network(graph, anomalous_nodes, os.path.join("figures", "synthetic_network.png"))
