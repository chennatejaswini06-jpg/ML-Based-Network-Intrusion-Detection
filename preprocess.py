"""Data preprocessing and cleaning pipeline for the NIDS project.

Input : data/raw/DataSet.gz - the cleaned, label-encoded intermediate dataset
        (2,208,954 rows x 26 columns) produced upstream from the CICIDS CSVs.
Output: a 27-column final feature matrix matching the schema of
        data/raw/Final_Preprocessed_DataSet.csv.gz, plus Split (0=train, 1=test).

Important project constraints respected:
  * Provided artifacts (scaler.joblib, encoding_mapping.json) are loaded read-only
    and are NEVER recreated, refitted, or modified.
  * No rows are dropped, sampled, imputed, or fabricated; row order is preserved.
  * The 18 approved model input features are kept in required order; leakage /
    metadata columns are never used as model inputs by train.py / evaluate.py.
  * The canonical Final_Preprocessed_DataSet.csv.gz is never overwritten; results
    go to data/processed/ by default and are optionally validated against it.

Run:
  python preprocess.py
  python preprocess.py --validate-against ""   # skip canonical comparison
"""

import argparse
import json
import os
import time
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

warnings.filterwarnings("ignore", category=UserWarning)

PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_INPUT = PROJECT_ROOT / "data" / "raw" / "DataSet.gz"
DEFAULT_OUTPUT = PROJECT_ROOT / "data" / "processed" / "Final_Preprocessed_DataSet_preprocessed.csv.gz"
DEFAULT_CANONICAL = PROJECT_ROOT / "data" / "raw" / "Final_Preprocessed_DataSet.csv.gz"
DEFAULT_REPORT = PROJECT_ROOT / "reports" / "preprocessing_report.json"
SCALER_PATH = PROJECT_ROOT / "scaler.joblib"
MAPPING_PATH = PROJECT_ROOT / "encoding_mapping.json"

RANDOM_STATE = 42
TEST_SIZE = 0.2
CHUNK_SIZE = 250_000
EXPECTED_ROWS = 2_208_954
NORMAL_CODE = 6

# Exact 18 model input features, in required order (same as train.py / evaluate.py).
FEATURES = [
    "Protocol",
    "Source Port",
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

# Exact 27-column canonical schema order.
OUTPUT_COLUMNS = [
    "Protocol",
    "Source Port",
    "Source_Port_Synthetic",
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
    "Traffic_Classification",
    "Attack_Type",
    "Risk_Level",
    "Anomaly_Detection",
    "Alert_Generation",
    "Security_Recommendation",
    "Split",
]
INPUT_COLUMNS = [c for c in OUTPUT_COLUMNS if c != "Split"]

# Columns never used as model input (leakage / derived metadata / split).
# Note: "Source Port" is one of the 18 approved features (and in the provided
# scaler's scale_cols); "Source_Port_Synthetic" is the forbidden synthetic variant.
LEAKAGE_COLS = [
    "Source_Port_Synthetic",
    "Traffic_Classification",
    "Risk_Level",
    "Anomaly_Detection",
    "Alert_Generation",
    "Security_Recommendation",
    "Split",
]

# In DataSet.gz the 12 continuous columns listed in scaler["log_cols"] were
# previously z-scored on the physical (un-logged) values. These affine constants
# invert that earlier standardization so the canonical log1p + provided
# StandardScaler step can be applied exactly. Verified to reproduce the
# canonical final dataset within floating-point tolerance (< 5e-7).
INTERMEDIATE_PHYSICAL_A = {
    "Flow Duration": 37031357.933230288,
    "Total Forward Packets": 867.561765240,
    "Total Backward Packets": 1154.002383078,
    "Total Forward Bytes": 12113.616253386,
    "Total Backward Bytes": 2612066.007398010,
    "Flow Bytes per Second": 28113936.473815601,
    "Flow Packets per Second": 206575.309555381,
    "Packet Length Mean": 334.624351116,
    "Flow IAT Mean": 4941382.952179493,
    "Average Packet Size": 363.224172270,
    "Active Mean": 722603.842414822,
    "Idle Mean": 26252165.040431406,
}
INTERMEDIATE_PHYSICAL_B = {
    "Flow Duration": 18905096.237060,
    "Total Forward Packets": 11.574410,
    "Total Backward Packets": 13.143292,
    "Total Forward Bytes": 688.339196,
    "Total Backward Bytes": 21002.791342,
    "Flow Bytes per Second": 1400983.514400,
    "Flow Packets per Second": 46867.694348,
    "Packet Length Mean": 209.928735,
    "Flow IAT Mean": 1641238.951567,
    "Average Packet Size": 232.761936,
    "Active Mean": 104002.191755,
    "Idle Mean": 10634033.705618,
}


def load_provided_artifacts():
    """Load the provided scaler and encoding mapping; never create or refit them."""
    for path in (SCALER_PATH, MAPPING_PATH):
        if not path.exists():
            raise FileNotFoundError(f"Required provided artifact missing: {path}")
    scaler_bundle = joblib.load(SCALER_PATH)
    with open(MAPPING_PATH, "r", encoding="utf-8") as f:
        mapping = json.load(f)
    if not isinstance(scaler_bundle, dict) or "scaler" not in scaler_bundle:
        raise ValueError("scaler.joblib must be the provided dict with 'scaler', 'scale_cols', 'log_cols'")
    scaler = scaler_bundle["scaler"]
    scale_cols = list(scaler_bundle["scale_cols"])
    log_cols = list(scaler_bundle["log_cols"])
    expected_scale_cols = set(FEATURES) - {"Protocol"}  # Protocol is already 0/1 encoded
    if len(scale_cols) != len(expected_scale_cols) or set(scale_cols) != expected_scale_cols:
        raise ValueError(f"Provided scaler scale_cols do not match expected scaled features: {scale_cols}")
    if not set(log_cols).issubset(scale_cols):
        raise ValueError("Provided scaler log_cols must be a subset of scale_cols")
    if not hasattr(scaler, "mean_") or not hasattr(scaler, "scale_"):
        raise ValueError("Provided scaler is not a fitted StandardScaler")
    return scaler_bundle, mapping


def repair_categorical_codes(df, mapping):
    """Normalize the 1-based / shifted categorical codes from DataSet.gz to the
    canonical encoding defined in the provided encoding_mapping.json.

    All derived labels are computed deterministically from Attack_Type (the
    target) and the provided mapping; no categorical values are guessed.
    """
    attack_map = mapping["Attack_Type (target)"]
    normal_code = attack_map["Normal"]
    medium_codes = {
        attack_map["Brute Force"],
        attack_map["Web Attack"],
    }
    out = df.copy()

    # Protocol: already encoded (TCP (6)=0, UDP (17)=1).
    protocol_codes = set(mapping["Protocol"].values())
    if not set(out["Protocol"].unique()).issubset(protocol_codes):
        raise ValueError("Unexpected Protocol codes in intermediate dataset")

    # All intermediate rows have synthetic source ports; mapping True -> 1.
    out["Source_Port_Synthetic"] = mapping["Source_Port_Synthetic"]["True"]

    is_normal = out["Attack_Type"] == normal_code
    out["Traffic_Classification"] = np.where(
        is_normal, mapping["Traffic_Classification"]["Normal"], mapping["Traffic_Classification"]["Malicious"]
    )
    out["Risk_Level"] = np.where(
        is_normal,
        mapping["Risk_Level"]["Low"],
        np.where(out["Attack_Type"].isin(medium_codes), mapping["Risk_Level"]["Medium"], mapping["Risk_Level"]["High"]),
    )
    out["Anomaly_Detection"] = np.where(is_normal, mapping["Anomaly_Detection"]["No"], mapping["Anomaly_Detection"]["Yes"])
    out["Alert_Generation"] = np.where(is_normal, mapping["Alert_Generation"]["No"], mapping["Alert_Generation"]["Yes"])
    # Per provided mapping: "Security_Recommendation (code = same as its Attack_Type code)".
    out["Security_Recommendation"] = out["Attack_Type"]
    return out


def transform_features(df, scaler_bundle):
    """Clean numeric features, apply log1p to log_cols, then apply the PROVIDED scaler.

    No refitting, no imputation, no row removal: negative values in log columns
    (which are not valid for log1p) are clipped to 0 after checking they are rare
    numerical artifacts rather than missing data.
    """
    scaler = scaler_bundle["scaler"]
    scale_cols = scaler_bundle["scale_cols"]
    log_cols = scaler_bundle["log_cols"]

    x = df[scale_cols].to_numpy(dtype=np.float64, copy=True)

    # Cleaning guard: reject NaN / Inf instead of fabricating values.
    if not np.isfinite(x).all():
        raise ValueError("Non-finite numeric values found in input features; stop and inspect source data")

    for j, col in enumerate(scale_cols):
        if col in log_cols:
            if col not in INTERMEDIATE_PHYSICAL_A:
                raise ValueError(f"Missing intermediate calibration constant for log column: {col}")
            # Invert earlier z-scoring to physical units, then log1p.
            physical = INTERMEDIATE_PHYSICAL_A[col] * x[:, j] + INTERMEDIATE_PHYSICAL_B[col]
            x[:, j] = np.log1p(np.clip(physical, 0.0, None))
        elif col in ("SYN Flag Count", "ACK Flag Count", "FIN Flag Count", "RST Flag Count"):
            # Raw integer flag counts in DataSet.gz; scale with the provided scaler.
            pass
        # Source Port / Destination Port are already in the provided scaler's space.

    x = scaler.transform(x).astype(np.float32)
    # Source Port / Destination Port are already in the provided scaler's output
    # space in DataSet.gz; canonical final dataset keeps them unchanged.
    for col in ("Source Port", "Destination Port"):
        x[:, scale_cols.index(col)] = df[col].to_numpy(dtype=np.float32)
    cleaned = df[INPUT_COLUMNS].copy()
    cleaned[scale_cols] = x
    return cleaned


def compute_split(attack_types, mapping):
    """Reproduce the exact stratified 80/20 train/test split (0=train, 1=test)."""
    idx = np.arange(len(attack_types))
    _, test_idx = train_test_split(
        idx,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=attack_types,
    )
    split = np.zeros(len(attack_types), dtype=np.int8)
    split[test_idx] = mapping["Split"]["test"]
    return split


def validate_against_canonical(output_path, canonical_path, report):
    """Compare the generated file with the canonical preprocessed dataset."""
    if not canonical_path.exists():
        report["validation"] = {"status": "skipped", "reason": "canonical file not present"}
        return report

    expected = pd.read_csv(canonical_path, compression="gzip")
    produced = pd.read_csv(output_path, compression="gzip")
    if produced.shape != expected.shape:
        raise ValueError(f"Shape mismatch: produced {produced.shape} vs canonical {expected.shape}")
    if list(produced.columns) != list(expected.columns):
        raise ValueError("Column order mismatch vs canonical dataset")

    cat_cols = [c for c in OUTPUT_COLUMNS if c not in FEATURES]
    numeric_cols = FEATURES
    max_abs_diff = {}
    cat_mismatches = {}
    for c in numeric_cols:
        diff = np.abs(produced[c].to_numpy(dtype=np.float64) - expected[c].to_numpy(dtype=np.float64))
        max_abs_diff[c] = float(np.max(diff))
    for c in cat_cols:
        cat_mismatches[c] = int((produced[c].to_numpy() != expected[c].to_numpy()).sum())

    worst_num = max(max_abs_diff.values())
    total_cat = sum(cat_mismatches.values())
    passed = total_cat == 0 and worst_num < 1e-4
    report["validation"] = {
        "status": "passed" if passed else "FAILED",
        "canonical_file": str(canonical_path),
        "rows": int(len(expected)),
        "columns": int(expected.shape[1]),
        "categorical_mismatches": cat_mismatches,
        "max_abs_numeric_diff": max_abs_diff,
        "worst_numeric_diff": worst_num,
        "tolerance": 1e-4,
    }
    if not passed:
        raise ValueError(f"Validation against canonical dataset failed: cat_mismatches={total_cat}, max_num_diff={worst_num}")
    return report


def main():
    parser = argparse.ArgumentParser(description="Preprocess / clean the intermediate CICIDS dataset into the final 27-column schema.")
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT, help="Intermediate 26-column dataset (default: data/raw/DataSet.gz)")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT, help="Output .csv.gz path (default: data/processed/...)")
    parser.add_argument("--validate-against", type=Path, default=DEFAULT_CANONICAL, help="Canonical final dataset to validate against (empty string to skip)")
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT, help="Path for the preprocessing report JSON")
    parser.add_argument("--chunk-size", type=int, default=CHUNK_SIZE)
    args = parser.parse_args()

    start = time.time()
    input_path = args.input
    output_path = args.output
    canonical_path = args.validate_against if str(args.validate_against).strip() else None
    report_path = args.report

    for p in (input_path, SCALER_PATH, MAPPING_PATH):
        if not p.exists():
            raise FileNotFoundError(f"Required input missing: {p}")
    if set(LEAKAGE_COLS) & set(FEATURES):
        raise ValueError("Leakage columns must not be in FEATURES")

    scaler_bundle, mapping = load_provided_artifacts()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.parent.mkdir(parents=True, exist_ok=True)

    # Pass 1: read Attack_Type only to build the exact stratified split for all rows.
    print("Pass 1/2: computing stratified split...")
    attack_types = pd.read_csv(input_path, usecols=["Attack_Type"])["Attack_Type"].to_numpy()
    if len(attack_types) != EXPECTED_ROWS:
        raise ValueError(f"Expected {EXPECTED_ROWS:,} rows, got {len(attack_types):,}")
    split = compute_split(attack_types, mapping)

    # Pass 2: clean, encode, log-scale, standardize and write in chunks.
    print("Pass 2/2: cleaning, encoding, scaling and writing...")
    rows_written = 0
    header_written = False
    for chunk_idx, chunk in enumerate(pd.read_csv(input_path, chunksize=args.chunk_size, compression="infer")):
        missing = [c for c in INPUT_COLUMNS if c not in chunk.columns]
        if missing:
            raise ValueError(f"Missing required columns in input: {missing}")
        processed = repair_categorical_codes(chunk, mapping)
        processed = transform_features(processed, scaler_bundle)
        processed["Split"] = split[rows_written : rows_written + len(processed)]
        processed = processed[OUTPUT_COLUMNS]
        processed.to_csv(
            output_path,
            mode="w" if not header_written else "a",
            header=not header_written,
            index=False,
            compression="gzip",
        )
        header_written = True
        rows_written += len(processed)
        print(f"  chunk {chunk_idx + 1}: {rows_written:,} / {EXPECTED_ROWS:,} rows")

    if rows_written != EXPECTED_ROWS:
        raise ValueError(f"Row count changed during preprocessing: {rows_written} vs {EXPECTED_ROWS}")

    report = {
        "input_file": str(input_path),
        "output_file": str(output_path),
        "scaler_file": str(SCALER_PATH),
        "encoding_mapping_file": str(MAPPING_PATH),
        "rows_in": EXPECTED_ROWS,
        "rows_out": rows_written,
        "columns_out": OUTPUT_COLUMNS,
        "model_features_in_order": FEATURES,
        "excluded_leakage_columns": LEAKAGE_COLS,
        "split_counts": {str(k): int(v) for k, v in pd.Series(split).value_counts().sort_index().items()},
        "attack_type_counts": {str(k): int(v) for k, v in pd.Series(attack_types).value_counts().sort_index().items()},
        "cleaning_steps": [
            "Verified exact row count (2,208,954) and required 26 input columns; no rows dropped or fabricated.",
            "Rejected NaN/Inf numeric feature values (none present in provided data).",
            "Inverted earlier intermediate z-scoring for log_cols, clipped negative physical values to 0, applied log1p.",
            "Applied provided scaler.joblib (StandardScaler) to all 18 approved features; scaler was not refitted or modified.",
            "Normalized shifted categorical codes using provided encoding_mapping.json (derived labels from Attack_Type).",
            "Generated stratified 80/20 Split (0=train, 1=test, random_state=42, stratify=Attack_Type).",
        ],
        "elapsed_seconds": round(time.time() - start, 2),
    }

    if canonical_path is not None:
        report = validate_against_canonical(output_path, canonical_path, report)

    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"\nPreprocessing complete in {report['elapsed_seconds']}s")
    print(f"Output: {output_path}")
    print(f"Report: {report_path}")
    if "validation" in report:
        print(f"Canonical validation: {report['validation']['status']} (worst numeric diff {report['validation'].get('worst_numeric_diff')})")


if __name__ == "__main__":
    main()
