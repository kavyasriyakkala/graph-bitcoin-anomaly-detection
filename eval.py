#!/usr/bin/env python3
"""
Main evaluation script: graph analysis + visualizations.
"""
import os
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import networkx as nx

# Local imports
from data_loader import download_elliptic_dataset, load_elliptic_data, build_networkx_graph, get_labeled_subgraph, log_api_call
from graph_analysis import (
    compute_centrality_measures,
    analyze_centrality_correlation,
    community_detection_louvain,
    bfs_risk_propagation
)

def setup_results_dir():
    """Create results directory."""
    os.makedirs("results", exist_ok=True)
    # Initialize API log with header
    api_log = "results/api_call_log.csv"
    if not os.path.exists(api_log):
        with open(api_log, "w") as f:
            f.write("timestamp,tool,endpoint,item_id\n")

def run_full_evaluation():
    """Run graph analysis pipeline + visualizations."""
    setup_results_dir()
    metrics = {}

    print("\n" + "="*70)
    print("GRAPH-BASED ANOMALY DETECTION: ELLIPTIC BITCOIN DATASET")
    print("="*70)

    # 1. Load Data
    print("\n[1/7] Loading Data...")
    try:
        data_dir = download_elliptic_dataset()
        classes_df, features_df, edges_df = load_elliptic_data(data_dir)
    except Exception as e:
        print(f"ERROR: Failed to load data: {e}")
        return metrics

    # 2. Build Graph
    print("\n[2/7] Building Graph...")
    G_full = build_networkx_graph(classes_df, features_df, edges_df, include_unlabeled=True)
    G_labeled = get_labeled_subgraph(G_full)

    metrics["graph_full_nodes"] = G_full.number_of_nodes()
    metrics["graph_full_edges"] = G_full.number_of_edges()
    metrics["graph_labeled_nodes"] = G_labeled.number_of_nodes()
    metrics["graph_labeled_edges"] = G_labeled.number_of_edges()

    # 3. Classical Graph Analysis
    print("\n[3/7] Classical Graph Analysis...")
    centrality = compute_centrality_measures(G_labeled)
    corr_results = analyze_centrality_correlation(G_labeled, centrality)

    for cent_name, cent_data in corr_results.items():
        metrics[f"centrality_{cent_name}_correlation"] = cent_data["correlation"]
        metrics[f"centrality_{cent_name}_auc"] = cent_data["auc"]
        metrics[f"centrality_{cent_name}_illicit_mean"] = cent_data["illicit_mean"]
        metrics[f"centrality_{cent_name}_licit_mean"] = cent_data["licit_mean"]

    best_centrality = max(corr_results.items(), key=lambda x: abs(x[1]["correlation"]) if not np.isnan(x[1]["correlation"]) else 0)
    metrics["best_centrality_measure"] = best_centrality[0]
    metrics["best_centrality_correlation"] = best_centrality[1]["correlation"]

    # 4. Community Detection
    print("\n[4/7] Community Detection...")
    communities, purity, comm_stats = community_detection_louvain(G_labeled)
    metrics["community_purity"] = purity
    metrics["num_communities"] = len(comm_stats)

    # 5. BFS Propagation
    print("\n[5/7] BFS Propagation Analysis...")
    prop_df, prop_summary = bfs_risk_propagation(G_labeled)

    # 6. XGBoost Baseline
    print("\n[6/7] XGBoost Baseline...")
    try:
        from baseline_model import train_baseline_xgboost, evaluate_baseline
        xgb_model, X_train, X_val, y_train, y_val = train_baseline_xgboost(G_labeled, classes_df)
        xgb_results = evaluate_baseline(xgb_model, X_val, y_val)
        metrics["baseline_auc"] = xgb_results["auc"]
        metrics["baseline_f1"] = xgb_results["f1"]
        print(f"✓ XGBoost AUC={xgb_results['auc']:.4f}, F1={xgb_results['f1']:.4f}")
    except Exception as e:
        print(f"⚠ XGBoost failed: {e}")
        metrics["baseline_auc"] = None
        metrics["baseline_f1"] = None

    # 7. GNN
    print("\n[7/7] GNN Training (GCN, ~2-5 min on CPU)...")
    try:
        from gnn_model import build_pyg_data, GCNModel, train_gnn, evaluate_gnn
        gnn_data, node_to_idx = build_pyg_data(G_labeled, classes_df)
        gnn_model = GCNModel(gnn_data.num_features, hidden_channels=64, num_layers=2, dropout=0.5)
        gnn_model, train_idx, val_idx = train_gnn(gnn_model, gnn_data, epochs=50, lr=0.01, device="cpu")
        gnn_results = evaluate_gnn(gnn_model, gnn_data, train_idx, val_idx, device="cpu")
        metrics["gnn_auc"] = gnn_results["auc"]
        metrics["gnn_f1"] = gnn_results["f1"]
        print(f"✓ GNN AUC={gnn_results['auc']:.4f}, F1={gnn_results['f1']:.4f}")
    except Exception as e:
        print(f"⚠ GNN failed: {e}")
        metrics["gnn_auc"] = None
        metrics["gnn_f1"] = None

    # Results Summary
    print("\n" + "="*70)
    print("RESULTS SUMMARY")
    print("="*70)

    print("\nCentrality Analysis:")
    print(f"  Best measure: {metrics['best_centrality_measure']}")
    if not np.isnan(metrics['best_centrality_correlation']):
        print(f"  Correlation: {metrics['best_centrality_correlation']:.4f}")
    else:
        print(f"  Correlation: N/A (disconnected graph)")

    print("\nCommunity Detection:")
    print(f"  Detected communities: {metrics['num_communities']}")
    print(f"  Mean purity: {metrics['community_purity']:.4f}")

    print("\nModel Comparison:")
    if metrics.get("baseline_auc") is not None:
        print(f"  XGBoost (features only):  AUC={metrics['baseline_auc']:.4f}  F1={metrics['baseline_f1']:.4f}")
    if metrics.get("gnn_auc") is not None:
        print(f"  GCN (graph + features):   AUC={metrics['gnn_auc']:.4f}  F1={metrics['gnn_f1']:.4f}")

    # Create Visualizations
    print("\n" + "="*70)
    print("GENERATING VISUALIZATIONS")
    print("="*70)
    create_visualizations(G_labeled, centrality, communities, comm_stats)

    # Save Metrics
    print("\nSaving metrics...")
    metrics_path = "results/metrics.json"
    with open(metrics_path, "w") as f:
        metrics_clean = {}
        for k, v in metrics.items():
            if isinstance(v, (np.integer, np.floating)):
                metrics_clean[k] = float(v)
            else:
                metrics_clean[k] = v
        json.dump(metrics_clean, f, indent=2)

    print(f"✓ Metrics saved to {metrics_path}")
    check_api_calls()

    return metrics

def create_visualizations(G, centrality, communities, comm_stats):
    """Create and save visualizations."""

    # 1. Centrality Distribution
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))

    for idx, (name, cent_dict) in enumerate(centrality.items()):
        labeled_nodes = [n for n in G.nodes() if G.nodes[n]["label"] is not None]
        illicit_vals = [cent_dict[n] for n in labeled_nodes if G.nodes[n]["label"] == 1]
        licit_vals = [cent_dict[n] for n in labeled_nodes if G.nodes[n]["label"] == 0]

        axes[idx].hist(licit_vals, bins=30, alpha=0.6, label="Licit", color="blue")
        axes[idx].hist(illicit_vals, bins=30, alpha=0.6, label="Illicit", color="red")
        axes[idx].set_title(f"{name.capitalize()} Centrality")
        axes[idx].set_xlabel("Centrality Score")
        axes[idx].set_ylabel("Frequency")
        axes[idx].legend()

    plt.tight_layout()
    plt.savefig("results/centrality_distributions.png", dpi=150, bbox_inches="tight")
    print("✓ Saved: centrality_distributions.png")
    plt.close()

    # 2. Community Structure (sample subgraph)
    if G.number_of_nodes() > 1000:
        # Sample largest connected component
        largest_cc = max(nx.weakly_connected_components(G), key=len)
        G_sub = G.subgraph(list(largest_cc)[:1000]).copy()
    else:
        G_sub = G.copy()

    fig, ax = plt.subplots(figsize=(12, 10))

    pos = nx.spring_layout(G_sub, k=0.5, iterations=20, seed=42)

    # Color by community
    node_colors = [communities.get(n, 0) for n in G_sub.nodes()]
    edge_colors = ["gray" if G_sub.nodes[u]["label"] != 1 and G_sub.nodes[v]["label"] != 1
                   else "red" for u, v in G_sub.edges()]

    nx.draw_networkx_nodes(G_sub, pos, node_color=node_colors, node_size=50,
                          cmap="Set3", ax=ax, alpha=0.8)
    nx.draw_networkx_edges(G_sub, pos, edge_color=edge_colors, width=0.5,
                          ax=ax, alpha=0.3, arrows=False)

    ax.set_title("Transaction Network (Sample)\nCommunities by Color, Illicit Edges in Red")
    ax.axis("off")

    plt.tight_layout()
    plt.savefig("results/community_structure.png", dpi=150, bbox_inches="tight")
    print("✓ Saved: community_structure.png")
    plt.close()

    # 3. Community Purity Heatmap
    if comm_stats:
        purity_data = []
        for comm_id in sorted(comm_stats.keys())[:20]:  # Top 20 communities
            stats_dict = comm_stats[comm_id]
            illicit_pct = stats_dict["illicit"] / stats_dict["total"] * 100 if stats_dict["total"] > 0 else 0
            purity_data.append([illicit_pct, 100 - illicit_pct])

        if purity_data:
            purity_df = pd.DataFrame(purity_data, columns=["Illicit %", "Licit %"])

            fig, ax = plt.subplots(figsize=(8, 6))
            sns.heatmap(purity_df.T, cmap="RdYlGn_r", annot=True, fmt=".1f",
                       cbar_kws={"label": "Percentage"}, ax=ax)
            ax.set_xlabel("Community ID")
            ax.set_ylabel("Node Type")
            ax.set_title("Community Composition (Top 20)")

            plt.tight_layout()
            plt.savefig("results/community_purity.png", dpi=150, bbox_inches="tight")
            print("✓ Saved: community_purity.png")
            plt.close()

def check_api_calls():
    """Report API call statistics."""
    api_log = "results/api_call_log.csv"
    if os.path.exists(api_log):
        df = pd.read_csv(api_log)
        print("\n" + "="*70)
        print("API USAGE SUMMARY")
        print("="*70)
        print(f"Total external API calls: {len(df)}")
        print("Calls by tool:")
        print(df["tool"].value_counts().to_string())
        print("\n✓ Cost: $0 (all data sourced from free, public dataset)")

if __name__ == "__main__":
    metrics = run_full_evaluation()
    print("\n" + "="*70)
    print("EVALUATION COMPLETE")
    print("="*70)
