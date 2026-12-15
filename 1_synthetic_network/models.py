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


def train_gnn_early_stop(model_cls, x, edge_index, y, fit_mask, val_mask, seed, max_epochs=300, patience=20, lr=0.01):
    """Early stopping (against overfitting): train on FIT devices, watch the loss on VAL devices,
    stop after `patience` epochs without improvement and return the best epoch and the history.
    VAL devices come from the training fold, never from the test fold."""
    import copy
    torch.manual_seed(seed)
    model = model_cls(num_features=x.shape[1])
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=5e-4)
    counts = np.bincount(y[fit_mask].numpy(), minlength=2)
    w = torch.tensor([1.0 / c if c > 0 else 0.0 for c in counts], dtype=torch.float)
    best, best_epoch, best_state, wait, history = float("inf"), 0, None, 0, []
    for epoch in range(1, max_epochs + 1):
        model.train()
        optimizer.zero_grad()
        F.cross_entropy(model(x, edge_index)[fit_mask], y[fit_mask], weight=w).backward()
        optimizer.step()
        model.eval()
        with torch.no_grad():
            out = model(x, edge_index)
            train_loss = F.cross_entropy(out[fit_mask], y[fit_mask], weight=w).item()
            val_loss = F.cross_entropy(out[val_mask], y[val_mask], weight=w).item()
        history.append((epoch, train_loss, val_loss))
        if val_loss < best - 1e-4:
            best, best_epoch, best_state, wait = val_loss, epoch, copy.deepcopy(model.state_dict()), 0
        else:
            wait += 1
            if wait >= patience:
                break
    model.load_state_dict(best_state)
    return model, best_epoch, history
