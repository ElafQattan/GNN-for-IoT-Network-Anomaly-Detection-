"""
models.py  -  the two GNNs of the course task (GCN and GAT) and their training function

Used by train_and_compare.py and synthetic_figures.py.
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv, GATConv


class GCN(nn.Module):
    """2-layer Graph Convolutional Network: each device takes a weighted average of its neighbours."""
    def __init__(self, num_features, hidden_dim=16, num_classes=2):
        super().__init__()
        self.conv1 = GCNConv(num_features, hidden_dim)     # message passing, layer 1
        self.conv2 = GCNConv(hidden_dim, num_classes)      # message passing, layer 2 -> 2 scores
        self.dropout = nn.Dropout(0.3)                     # against overfitting: drop 30% of values

    def forward(self, x, edge_index):
        x = F.relu(self.conv1(x, edge_index))
        x = self.dropout(x)
        return self.conv2(x, edge_index)


class GAT(nn.Module):
    """2-layer Graph Attention Network: each device learns how much to listen to each neighbour."""
    def __init__(self, num_features, hidden_dim=8, num_classes=2, heads=4):
        super().__init__()
        self.conv1 = GATConv(num_features, hidden_dim, heads=heads, dropout=0.3)   # 4 attention heads
        self.conv2 = GATConv(hidden_dim * heads, num_classes, heads=1, concat=False, dropout=0.3)

    def forward(self, x, edge_index):
        x = F.elu(self.conv1(x, edge_index))
        return self.conv2(x, edge_index)


def train_gnn(model, data, train_mask, epochs=150, lr=0.01):
    """Train for a fixed number of epochs with Adam and a class-weighted loss."""
    # weight_decay = L2 regularisation (against overfitting)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=5e-4)

    # class weights: compromised devices are rare, so their mistakes count more
    counts = np.bincount(data.y.numpy()[train_mask.numpy()])
    class_weights = torch.tensor([1.0 / c if c > 0 else 0.0 for c in counts], dtype=torch.float)

    model.train()
    for epoch in range(1, epochs + 1):
        optimizer.zero_grad()
        out = model(data.x, data.edge_index)
        loss = F.cross_entropy(out[train_mask], data.y[train_mask], weight=class_weights)
        loss.backward()                                    # backpropagation
        optimizer.step()                                   # one Adam step
    return model
