import json
import os
import time
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.utils.class_weight import compute_sample_weight
from xgboost import XGBClassifier

warnings.filterwarnings("ignore", category=UserWarning)

PROJECT_ROOT = Path(__file__).resolve().parent
DATA_PATH = PROJECT_ROOT / "data" / "raw" / "Final_Preprocessed_DataSet.csv.gz"
SCALER_PATH = PROJECT_ROOT / "scaler.joblib"  # provided; not modified
MAPPING_PATH = PROJECT_ROOT / "encoding_mapping.json"  # provided; not modified
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"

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

# Never used as model input (leakage/metadata/synthetic/split).
LEAKAGE_COLS = [
    "Source Port",
    "Source_Port_Synthetic",
    "Traffic_Classification",
    "Risk_Level",
    "Anomaly_Detection",
    "Alert_Generation",
    "Security_Recommendation",
    "Split",
]


def main():
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    # Sanity checks on required inputs.
    for p in [DATA_PATH, SCALER_PATH, MAPPING_PATH]:
        if not p.exists():
            raise FileNotFoundError(f"Required file missing: {p}")

    print("Loading dataset...")
    df = pd.read_csv(DATA_PATH, compression="gzip")
    print(f"Loaded shape: {df.shape}")

    expected_cols = 27
    if df.shape[1] != expected_cols:
        raise ValueError(f"Expected {expected_cols} columns, got {df.shape[1]}: {list(df.columns)}")
    for col in FEATURES + [TARGET, SPLIT_COL]:
        if col not in df.columns:
            raise ValueError(f"Required column missing: {col}")

    # Use only the predefined split; never re-split.
    train_df = df[df[SPLIT_COL] == 0].copy()
    test_df = df[df[SPLIT_COL] == 1].copy()
    print(f"Train rows: {len(train_df):,}  Test rows: {len(test_df):,}  Total: {len(df):,}")

    # Guard against leakage.
    used = set(FEATURES + [TARGET, SPLIT_COL])
    leaked = [c for c in LEAKAGE_COLS if c in FEATURES]
    if leaked:
        raise ValueError(f"Leakage columns found in FEATURES: {leaked}")
    print(f"Using {len(FEATURES)} input features (no leakage columns).")

    X_train = train_df[FEATURES].astype(np.float32)
    y_train = train_df[TARGET].astype(np.int32)
    X_test = test_df[FEATURES].astype(np.float32)
    y_test = test_df[TARGET].astype(np.int32)

    class_counts = y_train.value_counts().sort_index()
    print("\nTrain class distribution (Attack_Type code: count):")
    for code, count in class_counts.items():
        print(f"  {int(code)}: {int(count)}")
    print("NOTE: Heartbleed (4) and Infiltration (5) are extremely small; metrics will not be reliable.")

    timings = {}

    # 1) Random Forest
    print("\nTraining Random Forest...")
    rf = RandomForestClassifier(
        n_estimators=200,
        random_state=RANDOM_STATE,
        n_jobs=-1,
        class_weight="balanced",
        min_samples_leaf=1,
    )
    start = time.time()
    rf.fit(X_train, y_train)
    timings["random_forest_train_seconds"] = round(time.time() - start, 2)
    print(f"Random Forest trained in {timings['random_forest_train_seconds']}s")
    joblib.dump(rf, MODELS_DIR / "random_forest.joblib", compress=3)

    # 2) XGBoost
    print("\nTraining XGBoost...")
    sample_weights = compute_sample_weight(class_weight="balanced", y=y_train)
    xgb = XGBClassifier(
        n_estimators=300,
        max_depth=8,
        learning_rate=0.1,
        subsample=0.8,
        colsample_bytree=0.8,
        objective="multi:softprob",
        num_class=9,
        eval_metric="mlogloss",
        tree_method="hist",
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    start = time.time()
    xgb.fit(X_train, y_train, sample_weight=sample_weights, verbose=False)
    timings["xgboost_train_seconds"] = round(time.time() - start, 2)
    print(f"XGBoost trained in {timings['xgboost_train_seconds']}s")
    joblib.dump(xgb, MODELS_DIR / "xgboost.joblib", compress=3)

    # 3) Isolation Forest (trained on Normal training rows only)
    print("\nTraining Isolation Forest (Normal training rows only)...")
    normal_train = X_train[y_train == NORMAL_CODE]
    print(f"Normal-only training rows: {len(normal_train):,}")
    iso = IsolationForest(
        n_estimators=200,
        contamination="auto",
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    start = time.time()
    iso.fit(normal_train)
    timings["isolation_forest_train_seconds"] = round(time.time() - start, 2)
    print(f"Isolation Forest trained in {timings['isolation_forest_train_seconds']}s")
    joblib.dump(iso, MODELS_DIR / "isolation_forest.joblib", compress=3)

    # Save metadata
    meta = {
        "features": FEATURES,
        "target": TARGET,
        "split_column": SPLIT_COL,
        "n_train": int(len(train_df)),
        "n_test": int(len(test_df)),
        "train_class_counts": {str(int(k)): int(v) for k, v in class_counts.items()},
        "test_class_counts": {str(int(k)): int(v) for k, v in y_test.value_counts().sort_index().items()},
        "timings_seconds": timings,
        "random_state": RANDOM_STATE,
        "notes": [
            "Data was used as-is (already preprocessed). No re-cleaning, re-scaling, or re-splitting.",
            "Isolation Forest trained on Normal (Attack_Type==6) training rows only.",
            "Heartbleed and Infiltration have too few samples for reliable metrics.",
        ],
    }
    with open(MODELS_DIR / "training_metadata.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    print("\nSaved models:")
    for name in ["random_forest.joblib", "xgboost.joblib", "isolation_forest.joblib", "training_metadata.json"]:
        p = MODELS_DIR / name
        print(f"  {p} ({p.stat().st_size / 1024 / 1024:.2f} MB)")

    print("\nTraining complete.")


if __name__ == "__main__":
    main()
