import warnings
import torch
import torch.nn as nn
import torch.nn.functional as F
warnings.filterwarnings("ignore", message="Sparse invariant checks")
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, f1_score
import numpy as np

# Minimal GCN implementation to avoid heavy torch_geometric dependencies
class GCNConv(nn.Module):
    """Simple GCN convolution layer."""
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.weight = nn.Parameter(torch.Tensor(in_channels, out_channels))
        self.bias = nn.Parameter(torch.Tensor(out_channels))
        nn.init.xavier_uniform_(self.weight)
        nn.init.zeros_(self.bias)

    def forward(self, x, adj):
        support = torch.matmul(x, self.weight)
        out = torch.sparse.mm(adj, support) if adj.is_sparse else torch.matmul(adj, support)
        return out + self.bias

class Data:
    """Simple data container."""
    def __init__(self, x, edge_index, y):
        self.x = x
        self.edge_index = edge_index
        self.y = y
        self.num_nodes = x.shape[0]
        self.num_features = x.shape[1]
        self.num_edges = edge_index.shape[1]

    def to(self, device):
        self.x = self.x.to(device)
        self.edge_index = self.edge_index.to(device)
        self.y = self.y.to(device)
        return self

class GCNModel(nn.Module):
    """Graph Convolutional Network for node classification."""
    def __init__(self, in_channels, hidden_channels=64, num_layers=2, dropout=0.5):
        super(GCNModel, self).__init__()
        self.convs = nn.ModuleList()
        self.bns = nn.ModuleList()

        self.convs.append(GCNConv(in_channels, hidden_channels))
        self.bns.append(nn.BatchNorm1d(hidden_channels))

        for _ in range(num_layers - 1):
            self.convs.append(GCNConv(hidden_channels, hidden_channels))
            self.bns.append(nn.BatchNorm1d(hidden_channels))

        self.out = nn.Linear(hidden_channels, 1)
        self.dropout = dropout

    def forward(self, x, adj):
        # adj: normalized adjacency matrix
        for conv, bn in zip(self.convs, self.bns):
            x = conv(x, adj)
            x = bn(x)
            x = F.relu(x)
            x = F.dropout(x, p=self.dropout, training=self.training)

        x = self.out(x)
        return x.squeeze()

def build_pyg_data(G, classes_df):
    """Build data object from NetworkX graph with sparse normalized adjacency matrix."""
    print("\n=== Building Graph Data ===")
    from scipy.sparse import csr_matrix, diags, eye
    import scipy.sparse as sp

    nodes = sorted([n for n in G.nodes() if G.nodes[n].get("label") is not None])
    node_to_idx = {n: i for i, n in enumerate(nodes)}
    n_nodes = len(nodes)

    features = torch.FloatTensor(np.array([G.nodes[n]["features"] for n in nodes]))
    labels = torch.LongTensor([G.nodes[n]["label"] for n in nodes])

    # Build sparse adjacency (avoids ~8 GB dense matrix for 46k nodes)
    rows, cols = [], []
    for u, v in G.edges():
        if u in node_to_idx and v in node_to_idx:
            rows.append(node_to_idx[u])
            cols.append(node_to_idx[v])

    adj = csr_matrix((np.ones(len(rows), dtype=np.float32), (rows, cols)), shape=(n_nodes, n_nodes))
    adj = adj + eye(n_nodes, format="csr")  # self-loops

    # Normalize: D^-0.5 * A * D^-0.5
    degrees = np.array(adj.sum(axis=1)).flatten()
    d_inv_sqrt = np.where(degrees > 0, np.power(degrees, -0.5), 0.0)
    D = diags(d_inv_sqrt)
    adj_norm = (D @ adj @ D).tocoo()

    indices = torch.LongTensor(np.vstack([adj_norm.row, adj_norm.col]))
    values_t = torch.FloatTensor(adj_norm.data.astype(np.float32))
    adj_torch = torch.sparse_coo_tensor(indices, values_t, (n_nodes, n_nodes)).coalesce()

    data = Data(x=features, edge_index=torch.LongTensor([[0, 0]]), y=labels)
    data.adj = adj_torch
    print(f"✓ Data: {n_nodes} nodes, {features.shape[1]} features, {len(rows)} edges (sparse adj)")

    return data, node_to_idx

def train_gnn(model, data, epochs=50, lr=0.01, device='cpu'):
    """Train GNN model."""
    print(f"\n=== Training GNN (Device: {device}) ===")

    model.to(device)
    data.x = data.x.to(device)
    data.y = data.y.to(device)
    data.adj = data.adj.to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    # Weight loss for class imbalance (~10:1 licit:illicit)
    n_illicit = (data.y == 1).sum().item()
    n_licit = (data.y == 0).sum().item()
    pos_weight = torch.tensor([n_licit / max(n_illicit, 1)]).to(device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    train_idx, val_idx = train_test_split(
        np.arange(data.num_nodes),
        test_size=0.3,
        random_state=42,
        stratify=data.y.cpu().numpy()
    )

    train_idx = torch.LongTensor(train_idx).to(device)
    val_idx = torch.LongTensor(val_idx).to(device)

    best_val_auc = 0
    patience = 10
    patience_counter = 0

    for epoch in range(epochs):
        model.train()
        optimizer.zero_grad()

        out = model(data.x, data.adj)
        train_loss = criterion(out[train_idx], data.y[train_idx].float())
        train_loss.backward()
        optimizer.step()

        model.eval()
        with torch.no_grad():
            out_val = model(data.x, data.adj)
            val_auc = roc_auc_score(data.y[val_idx].cpu().numpy(),
                                   torch.sigmoid(out_val[val_idx]).cpu().numpy())

        if (epoch + 1) % 10 == 0:
            print(f"Epoch {epoch+1:3d} | Loss: {train_loss.item():.4f} | Val AUC: {val_auc:.4f}")

        if val_auc > best_val_auc:
            best_val_auc = val_auc
            patience_counter = 0
        else:
            patience_counter += 1

        if patience_counter >= patience:
            print(f"Early stopping at epoch {epoch+1}")
            break

    return model, train_idx, val_idx

def evaluate_gnn(model, data, train_idx, val_idx, device='cpu'):
    """Evaluate GNN on validation set."""
    print("\n=== GNN Evaluation ===")

    model.eval()
    with torch.no_grad():
        out = model(data.x, data.adj)
        preds = torch.sigmoid(out).cpu().numpy()
        labels = data.y.cpu().numpy()

    val_auc = roc_auc_score(labels[val_idx.cpu().numpy()],
                           preds[val_idx.cpu().numpy()])
    val_f1 = f1_score(labels[val_idx.cpu().numpy()],
                     (preds[val_idx.cpu().numpy()] > 0.5).astype(int))

    print(f"Validation AUC: {val_auc:.4f}")
    print(f"Validation F1:  {val_f1:.4f}")

    return {
        "auc": val_auc,
        "f1": val_f1,
        "model_type": "GCN"
    }

if __name__ == "__main__":
    from data_loader import download_elliptic_dataset, load_elliptic_data, build_networkx_graph

    data_dir = download_elliptic_dataset()
    classes_df, features_df, edges_df = load_elliptic_data(data_dir)
    G = build_networkx_graph(classes_df, features_df, edges_df, include_unlabeled=False)

    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    data, node_to_idx = build_pyg_data(G, classes_df)
    model = GCNModel(data.num_features, hidden_channels=64, num_layers=2, dropout=0.5)
    model, train_idx, val_idx = train_gnn(model, data, epochs=50, lr=0.01, device=device)
    results = evaluate_gnn(model, data, train_idx, val_idx, device=device)
    print(f"\n✓ Results: {results}")
