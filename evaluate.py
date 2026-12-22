import json
import time
import warnings
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
    roc_auc_score,
)

warnings.filterwarnings("ignore", category=UserWarning)

PROJECT_ROOT = Path(__file__).resolve().parent
DATA_PATH = PROJECT_ROOT / "data" / "raw" / "Final_Preprocessed_DataSet.csv.gz"
MAPPING_PATH = PROJECT_ROOT / "encoding_mapping.json"  # provided; not modified
SCALER_PATH = PROJECT_ROOT / "scaler.joblib"  # provided; not modified
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

RANDOM_STATE = 42

# Exact 18 model input features in required order.
FEATURES = [
    "Protocol",
    "Destination Port",
    "Flow Duration",
    "Total Forward Packets",
    "Total Backward Packets",
    "Total Forward Bytes",
    "Total Backward Bytes",
    "Flow Bytes per Second",
    "Flow Packets per Second",
    "Packet Length Mean",
    "SYN Flag Count",
    "ACK Flag Count",
    "FIN Flag Count",
    "RST Flag Count",
    "Flow IAT Mean",
    "Average Packet Size",
    "Active Mean",
    "Idle Mean",
]
TARGET = "Attack_Type"
SPLIT_COL = "Split"
NORMAL_CODE = 6

ATTACK_NAMES = {
    0: "Botnet",
    1: "Brute Force",
    2: "DDoS",
    3: "DoS",
    4: "Heartbleed",
    5: "Infiltration",
    6: "Normal",
    7: "Port Scan",
    8: "Web Attack",
}


def load_mapping():
    with open(MAPPING_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


def ensure_dirs():
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)


def evaluate_classifier(name, model, X_test, y_test, labels, label_names, train_time_s):
    print(f"\nEvaluating {name}...")
    start = time.time()
    y_pred = model.predict(X_test)
    pred_time = time.time() - start

    acc = accuracy_score(y_test, y_pred)
    macro_p, macro_r, macro_f1, _ = precision_recall_fscore_support(
        y_test, y_pred, labels=labels, average="macro", zero_division=0
    )
    weighted_p, weighted_r, weighted_f1, _ = precision_recall_fscore_support(
        y_test, y_pred, labels=labels, average="weighted", zero_division=0
    )

    report = classification_report(
        y_test,
        y_pred,
        labels=labels,
        target_names=label_names,
        digits=4,
        zero_division=0,
        output_dict=True,
    )
    report_df = pd.DataFrame(report).transpose()
    report_path = REPORTS_DIR / f"{name.lower().replace(' ', '_')}_classification_report.csv"
    report_df.to_csv(report_path)

    cm = confusion_matrix(y_test, y_pred, labels=labels)
    cm_df = pd.DataFrame(cm, index=label_names, columns=label_names)
    cm_df.to_csv(REPORTS_DIR / f"{name.lower().replace(' ', '_')}_confusion_matrix.csv")

    # Plot confusion matrix (counts)
    plt.figure(figsize=(12, 9))
    sns.heatmap(cm_df, annot=False, fmt="d", cmap="Blues", cbar=True)
    plt.title(f"{name} - Confusion Matrix (Test Split)")
    plt.ylabel("True Label")
    plt.xlabel("Predicted Label")
    plt.tight_layout()
    fig_path = FIGURES_DIR / f"{name.lower().replace(' ', '_')}_confusion_matrix.png"
    plt.savefig(fig_path, dpi=180)
    plt.close()

    # Normalized confusion matrix for readability
    row_sums = cm.sum(axis=1, keepdims=True)
    cm_norm = np.divide(cm.astype(float), row_sums, out=np.zeros_like(cm, dtype=float), where=row_sums != 0)
    cm_norm_df = pd.DataFrame(cm_norm, index=label_names, columns=label_names)
    plt.figure(figsize=(12, 9))
    sns.heatmap(cm_norm_df, annot=True, fmt=".2f", cmap="Blues", cbar=True, vmin=0, vmax=1)
    plt.title(f"{name} - Normalized Confusion Matrix (Test Split)")
    plt.ylabel("True Label")
    plt.xlabel("Predicted Label")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / f"{name.lower().replace(' ', '_')}_confusion_matrix_normalized.png", dpi=180)
    plt.close()

    metrics = {
        "model": name,
        "accuracy": acc,
        "macro_precision": macro_p,
        "macro_recall": macro_r,
        "macro_f1": macro_f1,
        "weighted_precision": weighted_p,
        "weighted_recall": weighted_r,
        "weighted_f1": weighted_f1,
        "train_time_seconds": train_time_s,
        "prediction_time_seconds": round(pred_time, 4),
        "test_rows": int(len(y_test)),
    }
    return metrics, y_pred, report_df


def evaluate_isolation_forest(iso, X_test, y_test):
    print("\nEvaluating Isolation Forest (Normal vs Attack)...")
    # Ground truth: attack = 1, normal = 0
    y_true_attack = (y_test != NORMAL_CODE).astype(int)

    start = time.time()
    # IsolationForest: predict returns 1 for inlier (normal), -1 for outlier (anomaly/attack)
    raw_pred = iso.predict(X_test)
    pred_time = time.time() - start
    y_pred_attack = (raw_pred == -1).astype(int)

    # Anomaly scores: higher = more normal in sklearn; invert so higher = more anomalous
    normality_scores = iso.decision_function(X_test)
    anomaly_scores = -normality_scores

    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true_attack, y_pred_attack, average="binary", pos_label=1, zero_division=0
    )
    acc = accuracy_score(y_true_attack, y_pred_attack)
    try:
        roc_auc = roc_auc_score(y_true_attack, anomaly_scores)
    except Exception:
        roc_auc = float("nan")

    # Confusion matrix for binary view
    cm = confusion_matrix(y_true_attack, y_pred_attack, labels=[0, 1])
    cm_df = pd.DataFrame(cm, index=["Normal(0)", "Attack(1)"], columns=["Pred Normal(0)", "Pred Attack(1)"])
    cm_df.to_csv(REPORTS_DIR / "isolation_forest_confusion_matrix.csv")

    plt.figure(figsize=(6, 5))
    sns.heatmap(cm_df, annot=True, fmt="d", cmap="Oranges")
    plt.title("Isolation Forest - Normal vs Attack Confusion Matrix")
    plt.ylabel("True")
    plt.xlabel("Predicted")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "isolation_forest_confusion_matrix.png", dpi=180)
    plt.close()

    metrics = {
        "model": "Isolation Forest (Normal-vs-Attack)",
        "accuracy": acc,
        "precision_attack": precision,
        "recall_attack": recall,
        "f1_attack": f1,
        "roc_auc": roc_auc,
        "prediction_time_seconds": round(pred_time, 4),
        "test_rows": int(len(y_test)),
        "test_normal_rows": int((y_test == NORMAL_CODE).sum()),
        "test_attack_rows": int((y_test != NORMAL_CODE).sum()),
    }
    return metrics, anomaly_scores


def plot_correlation(X_test):
    print("\nGenerating correlation heatmap...")
    corr = X_test[FEATURES].corr()
    plt.figure(figsize=(14, 11))
    sns.heatmap(corr, cmap="coolwarm", center=0, square=False)
    plt.title("Feature Correlation Heatmap (18 Model Features, Test Split)")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "correlation_heatmap.png", dpi=180)
    plt.close()
    corr.to_csv(REPORTS_DIR / "feature_correlation.csv")


def permutation_importance_report(model, X_test, y_test, model_name):
    # Permutation importance on a stratified sample of the test set for runtime feasibility.
    print(f"\nComputing permutation importance for {model_name} (stratified test sample)...")
    sample_n = min(30000, len(X_test))
    # stratified sample
    rs = np.random.RandomState(RANDOM_STATE)
    idx = X_test.index.to_numpy()
    y = y_test.to_numpy()
    sample_idx = []
    for cls in np.unique(y):
        cls_idx = idx[y == cls]
        n_cls = max(1, int(round(sample_n * len(cls_idx) / len(idx))))
        n_cls = min(n_cls, len(cls_idx))
        sample_idx.extend(rs.choice(cls_idx, size=n_cls, replace=False).tolist())
    sample_idx = np.array(sample_idx)
    X_s = X_test.loc[sample_idx]
    y_s = y_test.loc[sample_idx]
    print(f"  Permutation importance sample size: {len(X_s)} (stratified from test split)")

    start = time.time()
    r = permutation_importance(
        model,
        X_s,
        y_s,
        n_repeats=3,
        random_state=RANDOM_STATE,
        n_jobs=-1,
        scoring="f1_macro",
    )
    elapsed = time.time() - start
    print(f"  Done in {elapsed:.1f}s")

    imp = pd.DataFrame({
        "feature": FEATURES,
        "importance_mean": r.importances_mean,
        "importance_std": r.importances_std,
    }).sort_values("importance_mean", ascending=False)
    out_csv = REPORTS_DIR / f"{model_name.lower().replace(' ', '_')}_permutation_importance.csv"
    imp.to_csv(out_csv, index=False)

    plt.figure(figsize=(10, 7))
    top = imp.head(18).iloc[::-1]
    plt.barh(top["feature"], top["importance_mean"], xerr=top["importance_std"])
    plt.xlabel("Mean decrease in macro F1 (permutation importance)")
    plt.title(f"{model_name} - Permutation Importance (Stratified Test Sample)")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / f"{model_name.lower().replace(' ', '_')}_permutation_importance.png", dpi=180)
    plt.close()
    return imp


def main():
    ensure_dirs()

    # Sanity checks
    for p in [DATA_PATH, MAPPING_PATH, SCALER_PATH]:
        if not p.exists():
            raise FileNotFoundError(f"Required file missing: {p}")
    for name in ["random_forest.joblib", "xgboost.joblib", "isolation_forest.joblib", "training_metadata.json"]:
        if not (MODELS_DIR / name).exists():
            raise FileNotFoundError(f"Required model/artifact missing: {MODELS_DIR / name}. Run train.py first.")

    with open(MODELS_DIR / "training_metadata.json", "r", encoding="utf-8") as f:
        meta = json.load(f)
    timings = meta.get("timings_seconds", {})

    print("Loading test split...")
    df = pd.read_csv(DATA_PATH, compression="gzip")
    test_df = df[df[SPLIT_COL] == 1].copy()
    X_test = test_df[FEATURES].astype(np.float32)
    y_test = test_df[TARGET].astype(np.int32)
    labels = sorted(ATTACK_NAMES.keys())
    label_names = [ATTACK_NAMES[i] for i in labels]
    print(f"Test rows: {len(test_df):,}")

    # Load models
    rf = joblib.load(MODELS_DIR / "random_forest.joblib")
    xgb = joblib.load(MODELS_DIR / "xgboost.joblib")
    iso = joblib.load(MODELS_DIR / "isolation_forest.joblib")

    # Evaluate classifiers
    rf_metrics, rf_pred, _ = evaluate_classifier(
        "Random Forest", rf, X_test, y_test, labels, label_names, timings.get("random_forest_train_seconds")
    )
    xgb_metrics, xgb_pred, _ = evaluate_classifier(
        "XGBoost", xgb, X_test, y_test, labels, label_names, timings.get("xgboost_train_seconds")
    )

    # Comparison table
    comparison = pd.DataFrame([rf_metrics, xgb_metrics])
    comparison = comparison[
        [
            "model", "accuracy", "macro_precision", "macro_recall", "macro_f1",
            "weighted_precision", "weighted_recall", "weighted_f1",
            "train_time_seconds", "prediction_time_seconds", "test_rows",
        ]
    ]
    comparison = comparison.sort_values("macro_f1", ascending=False).reset_index(drop=True)
    comparison["selected_as_primary"] = comparison["macro_f1"] == comparison["macro_f1"].max()
    comparison_path = REPORTS_DIR / "model_comparison.csv"
    comparison.to_csv(comparison_path, index=False)

    # Isolation Forest
    iso_metrics, _ = evaluate_isolation_forest(iso, X_test, y_test)
    pd.DataFrame([iso_metrics]).to_csv(REPORTS_DIR / "isolation_forest_metrics.csv", index=False)

    # Correlation heatmap
    plot_correlation(X_test)

    # Permutation importance for both models
    rf_imp = permutation_importance_report(rf, X_test, y_test, "Random Forest")
    xgb_imp = permutation_importance_report(xgb, X_test, y_test, "XGBoost")

    # Save summary
    summary = {
        "test_rows": int(len(test_df)),
        "class_distribution_test": {str(int(k)): int(v) for k, v in y_test.value_counts().sort_index().items()},
        "primary_model_by_macro_f1": comparison.iloc[0]["model"],
        "comparison_table": comparison.to_dict(orient="records"),
        "isolation_forest": iso_metrics,
        "notes": [
            "Evaluation performed on test rows only (Split == 1). No re-splitting.",
            "Accuracy alone is misleading because Normal dominates (~81%). Macro metrics are emphasized.",
            "Heartbleed (2 test rows) and Infiltration (7 test rows) have too few samples for reliable per-class metrics.",
            "Permutation importance computed on a stratified sample of the test split for runtime feasibility (scoring=f1_macro).",
        ],
    }
    with open(REPORTS_DIR / "evaluation_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    # Print final comparison table
    print("\n" + "=" * 100)
    print("FINAL MODEL COMPARISON (test split, Split==1)")
    print("=" * 100)
    display_cols = [
        "model", "accuracy", "macro_precision", "macro_recall", "macro_f1",
        "weighted_precision", "weighted_recall", "weighted_f1",
        "train_time_seconds", "prediction_time_seconds", "selected_as_primary",
    ]
    print(comparison[display_cols].to_string(index=False))

    print("\n" + "=" * 100)
    print("ISOLATION FOREST (Normal vs Attack) - test split")
    print("=" * 100)
    for k, v in iso_metrics.items():
        print(f"  {k}: {v}")

    print("\nPrimary model (by macro F1):", comparison.iloc[0]["model"])
    print("Reports saved to:", REPORTS_DIR)
    print("Figures saved to:", FIGURES_DIR)
    print("\nNOTE: Heartbleed (2 test rows) and Infiltration (7 test rows) are extremely small;")
    print("their per-class precision/recall/F1 are not reliable.")


if __name__ == "__main__":
    main()
