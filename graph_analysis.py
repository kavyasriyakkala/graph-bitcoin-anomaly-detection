import numpy as np
import pandas as pd
import networkx as nx
from scipy import stats
from collections import defaultdict

def compute_centrality_measures(G):
    """Compute degree, betweenness, and PageRank centrality."""
    print("\n=== Computing Centrality Measures ===")

    # Degree centrality
    print("Computing degree centrality...")
    degree_cent = nx.degree_centrality(G)

    # Betweenness centrality (approximate for large graphs)
    print("Computing betweenness centrality (approximate)...")
    if G.number_of_nodes() > 5000:
        # Use sampling for large graphs
        k = min(500, G.number_of_nodes() // 10)
        betweenness_cent = nx.betweenness_centrality(G, k=k, seed=42)
        print(f"  Using k={k} sampling due to graph size")
    else:
        betweenness_cent = nx.betweenness_centrality(G)

    # PageRank
    print("Computing PageRank...")
    pagerank = nx.pagerank(G)

    return {
        "degree": degree_cent,
        "betweenness": betweenness_cent,
        "pagerank": pagerank
    }

def analyze_centrality_correlation(G, centrality_measures):
    """Analyze correlation between centrality and illicit label."""
    print("\n=== Analyzing Centrality-Label Correlation ===")

    results = {}
    labeled_nodes = [n for n in G.nodes() if G.nodes[n]["label"] is not None]

    for cent_name, cent_dict in centrality_measures.items():
        labels = []
        values = []

        for node in labeled_nodes:
            if node in cent_dict:
                labels.append(G.nodes[node]["label"])
                values.append(cent_dict[node])

        labels = np.array(labels)
        values = np.array(values)

        # Correlation test — pointbiserialr returns NaN if std(values)~0 (very sparse centrality)
        auc = roc_auc_from_ranks(labels, values)
        if np.std(values) < 1e-12:
            corr, p_value = 0.0, 1.0
        else:
            corr, p_value = stats.pointbiserialr(labels, values)
            if np.isnan(corr):
                corr, p_value = 0.0, 1.0

        results[cent_name] = {
            "correlation": corr,
            "p_value": p_value,
            "auc": auc,
            "illicit_mean": values[labels == 1].mean(),
            "licit_mean": values[labels == 0].mean()
        }

        print(f"{cent_name:12} | corr={corr:7.4f} p={p_value:.2e} AUC={auc:.4f}")
        print(f"  illicit_mean={results[cent_name]['illicit_mean']:.6f}, "
              f"licit_mean={results[cent_name]['licit_mean']:.6f}")

    return results

def roc_auc_from_ranks(labels, scores):
    """Compute AUC from scores."""
    sorted_idx = np.argsort(-scores)
    sorted_labels = labels[sorted_idx]

    # Compute AUC
    n_pos = (labels == 1).sum()
    n_neg = (labels == 0).sum()
    if n_pos == 0 or n_neg == 0:
        return 0.5

    tp = np.cumsum(sorted_labels)
    fp = np.cumsum(1 - sorted_labels)
    tpr = tp / n_pos
    fpr = fp / n_neg

    # Add boundary points
    tpr = np.concatenate([[0], tpr])
    fpr = np.concatenate([[0], fpr])

    auc = np.trapz(tpr, fpr)
    return auc

def community_detection_louvain(G):
    """Detect communities using Louvain algorithm."""
    print("\n=== Community Detection (Louvain) ===")

    try:
        from community import community_louvain
        print("Using python-louvain...")
        communities = community_louvain.best_partition(G.to_undirected())
    except ImportError:
        print("python-louvain not available, using NetworkX...")
        from networkx.algorithms import community
        # Use greedy modularity communities
        communities = {}
        for i, comm in enumerate(community.greedy_modularity_communities(G.to_undirected())):
            for node in comm:
                communities[node] = i

    # Analyze community purity
    labeled_nodes = [n for n in G.nodes() if G.nodes[n]["label"] is not None]
    community_stats = defaultdict(lambda: {"illicit": 0, "licit": 0, "total": 0})

    for node in labeled_nodes:
        if node in communities:
            comm_id = communities[node]
            label = G.nodes[node]["label"]
            if label == 1:
                community_stats[comm_id]["illicit"] += 1
            else:
                community_stats[comm_id]["licit"] += 1
            community_stats[comm_id]["total"] += 1

    # Compute purity: average fraction of dominant class in each community
    purities = []
    illicit_heavy = 0
    for comm_id, stats_dict in community_stats.items():
        if stats_dict["total"] > 0:
            purity = max(stats_dict["illicit"], stats_dict["licit"]) / stats_dict["total"]
            purities.append(purity)
            if stats_dict["illicit"] > stats_dict["licit"]:
                illicit_heavy += 1

    if purities:
        mean_purity = np.mean(purities)
        print(f"✓ Detected {len(community_stats)} communities")
        print(f"✓ Mean community purity: {mean_purity:.4f}")
        print(f"✓ Illicit-heavy communities: {illicit_heavy}/{len(community_stats)}")
    else:
        mean_purity = 0

    return communities, mean_purity, community_stats

def bfs_risk_propagation(G, num_seeds=10):
    """Analyze risk propagation from illicit seed nodes via BFS."""
    print("\n=== BFS Risk Propagation Analysis ===")

    # Select illicit seed nodes
    illicit_nodes = [n for n in G.nodes() if G.nodes[n]["label"] == 1]

    if len(illicit_nodes) < num_seeds:
        num_seeds = len(illicit_nodes)
        print(f"Adjusting seeds to {num_seeds}")

    np.random.seed(42)
    seeds = np.random.choice(illicit_nodes, size=num_seeds, replace=False)

    results = []
    for seed in seeds:
        visited = set()
        queue = [(seed, 0)]  # (node, distance)
        distances = {seed: 0}

        while queue:
            node, dist = queue.pop(0)
            if node in visited:
                continue
            visited.add(node)

            for neighbor in G.successors(node):
                if neighbor not in visited and dist < 5:
                    distances[neighbor] = dist + 1
                    queue.append((neighbor, dist + 1))

        # Measure risk exposure at each distance
        for d in range(6):
            nodes_at_d = [n for n in distances if distances[n] == d]
            if nodes_at_d:
                illicit_count = sum(1 for n in nodes_at_d if G.nodes[n]["label"] == 1)
                total_count = len(nodes_at_d)
                results.append({
                    "seed": seed,
                    "distance": d,
                    "total_nodes": total_count,
                    "illicit_nodes": illicit_count,
                    "illicit_fraction": illicit_count / total_count if total_count > 0 else 0
                })

    results_df = pd.DataFrame(results)
    summary = results_df.groupby("distance").agg({
        "total_nodes": "mean",
        "illicit_nodes": "mean",
        "illicit_fraction": "mean"
    }).round(4)

    print("\nRisk exposure by distance from illicit seed:")
    print(summary)

    return results_df, summary

if __name__ == "__main__":
    from data_loader import download_elliptic_dataset, load_elliptic_data, build_networkx_graph

    data_dir = download_elliptic_dataset()
    classes_df, features_df, edges_df = load_elliptic_data(data_dir)
    G = build_networkx_graph(classes_df, features_df, edges_df, include_unlabeled=False)

    centrality = compute_centrality_measures(G)
    corr_results = analyze_centrality_correlation(G, centrality)
    communities, purity, comm_stats = community_detection_louvain(G)
    propagation_df, propagation_summary = bfs_risk_propagation(G)
