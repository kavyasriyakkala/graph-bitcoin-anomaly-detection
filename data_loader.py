import os
import pandas as pd
import numpy as np
import networkx as nx
from pathlib import Path
import csv
from datetime import datetime

API_LOG_FILE = "results/api_call_log.csv"

def log_api_call(tool, endpoint, item_id=""):
    """Log API calls to track external data access."""
    os.makedirs("results", exist_ok=True)
    with open(API_LOG_FILE, "a", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([datetime.now().isoformat(), tool, endpoint, item_id])

def download_elliptic_dataset():
    """Download Elliptic Bitcoin Dataset from Kaggle using kagglehub."""
    data_dir = Path("data/elliptic")
    data_dir.mkdir(parents=True, exist_ok=True)

    # Check if already downloaded
    classes_file = data_dir / "elliptic_txs_classes.csv"
    edges_file = data_dir / "elliptic_txs_edgelist.csv"
    features_file = data_dir / "elliptic_txs_features.csv"

    if classes_file.exists() and edges_file.exists() and features_file.exists():
        print("✓ Elliptic dataset already downloaded")
        log_api_call("kagglehub", "elliptic-data-set", "cached")
        return str(data_dir)

    try:
        import kagglehub
        import shutil
        print("Downloading Elliptic Bitcoin Dataset from Kaggle...")
        path = kagglehub.dataset_download("ellipticco/elliptic-data-set")
        log_api_call("kagglehub", "elliptic-data-set", "downloaded")

        # Find the CSV files in the downloaded path (may be in subdirectories)
        import glob
        downloaded_path = Path(path)

        # Search for the CSV files
        for file_pattern in ["**/elliptic_txs_classes.csv", "**/elliptic_txs_edgelist.csv", "**/elliptic_txs_features.csv"]:
            matches = list(downloaded_path.glob(file_pattern))
            if matches:
                src = matches[0]
                filename = src.name
                dst = data_dir / filename
                shutil.copy(src, dst)
                print(f"  ✓ Copied {filename}")

        # Verify files exist
        if not (classes_file.exists() and edges_file.exists() and features_file.exists()):
            raise FileNotFoundError(f"Could not find all required CSV files in {downloaded_path}")

        print(f"✓ Elliptic dataset downloaded to {data_dir}")
        return str(data_dir)
    except Exception as e:
        print(f"Kaggle download failed: {e}")
        print("Note: Download will be retried or must be manually placed in data/elliptic/")
        raise

def load_elliptic_data(data_dir="data/elliptic"):
    """Load Elliptic dataset components."""
    data_dir = Path(data_dir)

    # Load classes (with header)
    classes_df = pd.read_csv(data_dir / "elliptic_txs_classes.csv")
    # Map labels: '1'=illicit, '2'=licit, 'unknown'=None
    classes_df["label"] = classes_df["class"].map({'1': 1, '2': 0, 'unknown': None})
    classes_df = classes_df[["txId", "label"]]

    # Load features (NO header) - format: txId,timestamp,feat1,...,feat165
    features_raw = pd.read_csv(data_dir / "elliptic_txs_features.csv", header=None)
    n_cols = features_raw.shape[1]
    n_features = n_cols - 2  # Subtract txId and timestamp

    col_names = ["txId", "timestamp"] + [f"feat_{i}" for i in range(1, n_features + 1)]
    features_df = features_raw.copy()
    features_df.columns = col_names

    # Load edges (with header: txId1, txId2)
    edges_df = pd.read_csv(data_dir / "elliptic_txs_edgelist.csv")
    edges_df = edges_df.rename(columns={"txId1": "source", "txId2": "target"})

    print(f"✓ Loaded {len(classes_df)} labeled nodes")
    print(f"✓ Loaded {len(features_df)} total nodes ({n_features} features)")
    print(f"✓ Loaded {len(edges_df)} edges")
    print(f"  - Illicit nodes: {(classes_df['label'] == 1).sum()}")
    print(f"  - Licit nodes: {(classes_df['label'] == 0).sum()}")
    print(f"  - Unlabeled nodes: {(classes_df['label'].isna()).sum()}")

    return classes_df, features_df, edges_df

def build_networkx_graph(classes_df, features_df, edges_df, include_unlabeled=True):
    """Build NetworkX graph from Elliptic data."""
    G = nx.DiGraph()

    # Get feature columns dynamically (feat_1, feat_2, ..., feat_165)
    feature_cols = sorted([c for c in features_df.columns if c.startswith("feat_")])

    # Create node ID -> label mapping
    label_map = dict(zip(classes_df["txId"], classes_df["label"]))

    # Add all nodes with features and labels
    for idx, row in features_df.iterrows():
        node_id = row["txId"]
        features = row[feature_cols].values.astype(float)
        label = label_map.get(node_id, None)

        # Convert NaN to None (NaN from pandas is float, not None)
        if isinstance(label, float) and np.isnan(label):
            label = None

        G.add_node(node_id, features=features, label=label, time_step=int(row["timestamp"]))

    # Add edges (only if both endpoints exist as nodes)
    edges_added = 0
    edges_skipped = 0
    for idx, row in edges_df.iterrows():
        source = row["source"]
        target = row["target"]
        # Only add edge if both nodes exist (have features)
        if source in G.nodes() and target in G.nodes():
            G.add_edge(source, target)
            edges_added += 1
        else:
            edges_skipped += 1

    print(f"✓ Added {edges_added} edges (skipped {edges_skipped} edges with missing nodes)")

    # Remove unlabeled nodes if requested
    if not include_unlabeled:
        unlabeled_nodes = [n for n in G.nodes() if G.nodes[n]["label"] is None]
        G.remove_nodes_from(unlabeled_nodes)
        print(f"✓ Removed {len(unlabeled_nodes)} unlabeled nodes")

    print(f"✓ Built graph: {G.number_of_nodes()} nodes, {G.number_of_edges()} edges")

    return G

def get_labeled_subgraph(G):
    """Extract subgraph with only labeled nodes."""
    labeled_nodes = [n for n in G.nodes() if G.nodes[n].get("label") is not None]
    return G.subgraph(labeled_nodes).copy()

if __name__ == "__main__":
    data_dir = download_elliptic_dataset()
    classes_df, features_df, edges_df = load_elliptic_data(data_dir)
    G = build_networkx_graph(classes_df, features_df, edges_df, include_unlabeled=True)
    G_labeled = get_labeled_subgraph(G)
    print(f"✓ Labeled subgraph: {G_labeled.number_of_nodes()} nodes, {G_labeled.number_of_edges()} edges")
