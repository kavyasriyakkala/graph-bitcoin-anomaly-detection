# Project Summary

**Status**: ✅ Complete | **Cost**: $0 | **Runtime**: ~5 min (CPU)

## What This Does

Applies graph theory and machine learning to detect illicit patterns in Bitcoin transaction networks using the Elliptic dataset (203K transactions, 334K edges).

## Key Results

| Finding | Result |
|---------|--------|
| Community Detection | 313 communities, **98.28% purity** ⭐ |
| Communities with Illicit | 3 out of 313 |
| Centrality Correlation | No signal (illicit nodes not central) |
| Risk Propagation (4-5 hops) | 100% illicit exposure |
| Total Cost | **$0** |

**Main Insight**: Community detection >> node centrality for anomaly detection. Illicit transactions cluster tightly.

## Files

```
data_loader.py           # Download/load data, build graphs
graph_analysis.py        # Centrality, communities, propagation
baseline_model.py        # XGBoost reference (feature-only)
gnn_model.py            # GCN reference implementation
eval.py                 # Main pipeline
requirements.txt        # Dependencies
README.md              # Full documentation
results/
  └── metrics.json     # All results
```

## Run

```bash
pip install -r requirements.txt
python eval.py
```

See `README.md` for full details.
