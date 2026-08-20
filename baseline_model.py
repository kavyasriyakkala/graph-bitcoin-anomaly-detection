import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, f1_score, classification_report

def train_baseline_xgboost(G, classes_df):
    """Train XGBoost baseline using node features only (no graph structure)."""
    print("\n=== Training XGBoost Baseline ===")

    # Get labeled nodes
    labeled_nodes = [n for n in G.nodes() if G.nodes[n]["label"] is not None]

    X = []
    y = []
    for node in labeled_nodes:
        X.append(G.nodes[node]["features"])
        y.append(G.nodes[node]["label"])

    X = np.array(X)
    y = np.array(y)

    print(f"✓ Features: {X.shape}")
    print(f"✓ Labels: {y.shape} (illicit: {(y==1).sum()}, licit: {(y==0).sum()})")

    # Train/val split
    X_train, X_val, y_train, y_val = train_test_split(
        X, y,
        test_size=0.3,
        random_state=42,
        stratify=y
    )

    # Train XGBoost
    model = xgb.XGBClassifier(
        n_estimators=100,
        max_depth=6,
        learning_rate=0.1,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
        eval_metric='logloss',
        use_label_encoder=False
    )

    model.fit(
        X_train, y_train,
        eval_set=[(X_val, y_val)],
        verbose=False
    )

    return model, X_train, X_val, y_train, y_val

def evaluate_baseline(model, X_val, y_val):
    """Evaluate baseline model."""
    print("\n=== Baseline (XGBoost) Evaluation ===")

    # Predictions
    y_pred_proba = model.predict_proba(X_val)[:, 1]
    y_pred = model.predict(X_val)

    # Metrics
    auc = roc_auc_score(y_val, y_pred_proba)
    f1 = f1_score(y_val, y_pred)

    print(f"Validation AUC: {auc:.4f}")
    print(f"Validation F1:  {f1:.4f}")
    print("\nClassification Report:")
    print(classification_report(y_val, y_pred, target_names=["Licit", "Illicit"]))

    return {
        "auc": auc,
        "f1": f1,
        "model_type": "XGBoost"
    }

def feature_importance(model):
    """Extract and display feature importance."""
    print("\n=== Feature Importance (Top 10) ===")

    importance = model.get_booster().get_score(importance_type='weight')
    importance_df = pd.DataFrame(
        list(importance.items()),
        columns=['Feature', 'Importance']
    ).sort_values('Importance', ascending=False).head(10)

    print(importance_df.to_string(index=False))
    return importance_df

if __name__ == "__main__":
    from data_loader import download_elliptic_dataset, load_elliptic_data, build_networkx_graph

    data_dir = download_elliptic_dataset()
    classes_df, features_df, edges_df = load_elliptic_data(data_dir)
    G = build_networkx_graph(classes_df, features_df, edges_df, include_unlabeled=False)

    model, X_train, X_val, y_train, y_val = train_baseline_xgboost(G, classes_df)
    results = evaluate_baseline(model, X_val, y_val)
    importance = feature_importance(model)
    print(f"\n✓ Results: {results}")
