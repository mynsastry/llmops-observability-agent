"""
anomaly_detector.py
--------------------
ML-based anomaly detection for LLM telemetry data.

Two complementary approaches:
  1. Z-Score (statistical baseline) — fast, interpretable
  2. Isolation Forest (unsupervised ML) — detects subtle multivariate anomalies

Both methods return a labeled DataFrame with an `anomaly_pred` column.
An evaluation utility computes Precision, Recall, and F1 against ground-truth labels.
"""

import json
import pandas as pd
import numpy as np
from scipy import stats
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import precision_score, recall_score, f1_score, classification_report
from typing import Tuple


# ---------------------------------------------------------------------------
# Data Loading
# ---------------------------------------------------------------------------

def load_telemetry(path: str = "telemetry.csv") -> pd.DataFrame:
    """Load telemetry CSV and parse timestamps."""
    df = pd.read_csv(path, parse_dates=["timestamp"])
    df = df.sort_values("timestamp").reset_index(drop=True)
    return df


def load_telemetry_json(path: str = "mock_metrics.json") -> pd.DataFrame:
    """Load telemetry from JSON (fallback if CSV not present)."""
    with open(path) as f:
        data = json.load(f)
    df = pd.DataFrame(data)
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df = df.sort_values("timestamp").reset_index(drop=True)
    return df


# ---------------------------------------------------------------------------
# Feature Engineering
# ---------------------------------------------------------------------------

def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Create ML-ready features from raw telemetry.
    Adds rolling statistics and time-based features.
    """
    df = df.copy()

    # Time features
    df["hour"] = df["timestamp"].dt.hour
    df["day_of_week"] = df["timestamp"].dt.dayofweek
    df["is_night"] = ((df["hour"] >= 22) | (df["hour"] <= 6)).astype(int)
    df["is_business_hours"] = ((df["hour"] >= 8) & (df["hour"] <= 18)).astype(int)

    # Derived token/cost features
    df["total_tokens"] = df["prompt_tokens"] + df["completion_tokens"]
    df["token_ratio"] = df["prompt_tokens"] / (df["completion_tokens"] + 1)
    df["cost_per_token"] = df["cost_usd"] / (df["total_tokens"] + 1)

    # Rolling statistics (30-minute window = 30 rows at 1-min granularity)
    for col in ["cost_usd", "latency_ms", "prompt_tokens"]:
        df[f"{col}_roll_mean"] = df[col].rolling(window=30, min_periods=1).mean()
        df[f"{col}_roll_std"] = df[col].rolling(window=30, min_periods=1).std().fillna(0)

    return df


# ---------------------------------------------------------------------------
# Method 1: Z-Score Statistical Detection
# ---------------------------------------------------------------------------

def detect_anomalies_zscore(
    df: pd.DataFrame,
    features: list = None,
    threshold: float = 3.0
) -> pd.DataFrame:
    """
    Flags rows where ANY feature exceeds `threshold` standard deviations from its mean.

    Args:
        df: Feature-engineered telemetry DataFrame.
        features: Columns to compute Z-scores on. Defaults to cost + latency + tokens.
        threshold: Z-score cutoff (3.0 = ~0.3% false positive rate for normal data).

    Returns:
        DataFrame with added `zscore_max` and `anomaly_zscore` columns.
    """
    if features is None:
        features = ["cost_usd", "latency_ms", "prompt_tokens", "total_tokens"]

    df = df.copy()
    z_scores = np.abs(stats.zscore(df[features].fillna(0)))
    df["zscore_max"] = z_scores.max(axis=1)
    df["anomaly_zscore"] = (df["zscore_max"] > threshold).astype(int)
    return df


# ---------------------------------------------------------------------------
# Method 2: Isolation Forest (Unsupervised ML)
# ---------------------------------------------------------------------------

def detect_anomalies_isolation_forest(
    df: pd.DataFrame,
    features: list = None,
    contamination: float = 0.05,
    random_state: int = 42
) -> Tuple[pd.DataFrame, IsolationForest]:
    """
    Uses Isolation Forest to detect anomalies in a multivariate feature space.

    Args:
        df: Feature-engineered telemetry DataFrame.
        features: Feature columns to train on.
        contamination: Expected fraction of anomalies (5% = realistic for our dataset).
        random_state: For reproducibility.

    Returns:
        Tuple of (labeled DataFrame, fitted IsolationForest model).
    """
    if features is None:
        features = [
            "cost_usd", "latency_ms", "prompt_tokens", "completion_tokens",
            "total_tokens", "token_ratio", "cost_per_token",
            "cost_usd_roll_mean", "cost_usd_roll_std",
            "latency_ms_roll_mean", "latency_ms_roll_std",
            "hour", "is_night",
        ]

    df = df.copy()
    X = df[features].fillna(0)

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    iso_forest = IsolationForest(
        n_estimators=200,
        contamination=contamination,
        random_state=random_state,
        n_jobs=-1,
    )
    preds = iso_forest.fit_predict(X_scaled)

    # Isolation Forest returns -1 for anomalies, 1 for normal → convert to 0/1
    df["anomaly_score_if"] = iso_forest.score_samples(X_scaled)
    df["anomaly_iforest"] = (preds == -1).astype(int)

    return df, iso_forest


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------

def evaluate_detector(
    df: pd.DataFrame,
    pred_col: str,
    truth_col: str = "anomaly_label"
) -> dict:
    """
    Compute Precision, Recall, and F1 for a binary anomaly detector.

    Args:
        df: DataFrame containing both predicted and ground-truth columns.
        pred_col: Column name with predicted anomaly labels (0/1).
        truth_col: Column name with ground-truth anomaly labels (0/1).

    Returns:
        Dictionary of evaluation metrics.
    """
    y_true = df[truth_col].values
    y_pred = df[pred_col].values

    metrics = {
        "precision": round(precision_score(y_true, y_pred, zero_division=0), 4),
        "recall":    round(recall_score(y_true, y_pred, zero_division=0), 4),
        "f1_score":  round(f1_score(y_true, y_pred, zero_division=0), 4),
        "n_anomalies_detected": int(y_pred.sum()),
        "n_anomalies_true":     int(y_true.sum()),
    }
    return metrics


# ---------------------------------------------------------------------------
# Combined Pipeline (used by app.py)
# ---------------------------------------------------------------------------

def run_anomaly_pipeline(df: pd.DataFrame) -> pd.DataFrame:
    """
    Full pipeline: feature engineering → Z-score → Isolation Forest.
    Returns enriched DataFrame with both sets of anomaly predictions.
    """
    df = engineer_features(df)
    df = detect_anomalies_zscore(df)
    df, _ = detect_anomalies_isolation_forest(df)

    # Ensemble: flag if EITHER method agrees
    df["anomaly_ensemble"] = (
        (df["anomaly_zscore"] == 1) | (df["anomaly_iforest"] == 1)
    ).astype(int)

    return df


# ---------------------------------------------------------------------------
# CLI entry point — quick sanity check
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import os

    print("🔍 Loading telemetry data...")
    if os.path.exists("telemetry.csv"):
        df = load_telemetry("telemetry.csv")
    else:
        print("⚠️  telemetry.csv not found, loading from mock_metrics.json...")
        df = load_telemetry_json("mock_metrics.json")

    print(f"   → {len(df):,} records loaded.")
    print(f"   → Ground-truth anomalies: {df['anomaly_label'].sum():,} "
          f"({100 * df['anomaly_label'].mean():.1f}%)")

    print("\n⚙️  Running anomaly detection pipeline...")
    df_enriched = run_anomaly_pipeline(df)

    print("\n📊 Z-Score Detection Results:")
    z_metrics = evaluate_detector(df_enriched, "anomaly_zscore")
    for k, v in z_metrics.items():
        print(f"   {k}: {v}")

    print("\n📊 Isolation Forest Results:")
    if_metrics = evaluate_detector(df_enriched, "anomaly_iforest")
    for k, v in if_metrics.items():
        print(f"   {k}: {v}")

    print("\n📊 Ensemble Results:")
    ens_metrics = evaluate_detector(df_enriched, "anomaly_ensemble")
    for k, v in ens_metrics.items():
        print(f"   {k}: {v}")

    print("\n✅ Anomaly detection complete!")
