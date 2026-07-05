"""app/tools/anomaly_tools.py
──────────────────────────────────────────────────────────────────────────────
ADK tool functions for the AnomalyDetectionAgent.
These wrap anomaly_detector.py so the agent can call ML detection as a tool.
"""

import sys
import os
import json

import numpy as np

# Allow importing from the project root
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from anomaly_detector import (
    load_telemetry,
    load_telemetry_json,
    run_anomaly_pipeline,
    evaluate_detector,
)


def _native(obj):
    """
    Recursively convert numpy scalars / arrays to plain Python types so that
    ADK / Pydantic can serialise the tool return value without errors.
    """
    if isinstance(obj, dict):
        return {k: _native(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_native(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    return obj


def run_anomaly_scan(start_hour: int, end_hour: int) -> dict:
    """
    Run the full ML anomaly detection pipeline (Z-Score + Isolation Forest ensemble)
    on the specified hour window and return detection metrics and flagged records.

    Args:
        start_hour: Beginning of the hour window to scan (0-23).
        end_hour:   End of the hour window to scan (0-23).

    Returns:
        dict with detection method scores and top anomalous records in the window.
    """
    try:
        if os.path.exists("telemetry.csv"):
            df = load_telemetry("telemetry.csv")
        else:
            df = load_telemetry_json("mock_metrics.json")
    except FileNotFoundError:
        return {"error": "No telemetry data found. Run telemetry_generator.py first."}

    # Run the full pipeline
    df_enriched = run_anomaly_pipeline(df)

    # Filter to the requested window
    window_df = df_enriched[
        (df_enriched["timestamp"].dt.hour >= start_hour) &
        (df_enriched["timestamp"].dt.hour <= end_hour)
    ]

    if window_df.empty:
        return {"error": f"No data found for hours {start_hour}-{end_hour}."}

    # Evaluation metrics
    z_metrics  = evaluate_detector(window_df, "anomaly_zscore")
    if_metrics = evaluate_detector(window_df, "anomaly_iforest")
    en_metrics = evaluate_detector(window_df, "anomaly_ensemble")

    # Top anomalous rows (by cost descending)
    flagged = window_df[window_df["anomaly_ensemble"] == 1].nlargest(5, "cost_usd")
    top_anomalies = flagged[[
        "timestamp", "user_ip", "model_name", "prompt_tokens",
        "cost_usd", "latency_ms", "error_code"
    ]].copy()
    top_anomalies["timestamp"] = top_anomalies["timestamp"].astype(str)

    return _native({
        "window":             f"{start_hour:02d}:00–{end_hour:02d}:59",
        "total_requests":     int(len(window_df)),
        "anomalies_detected": int(window_df["anomaly_ensemble"].sum()),
        "anomaly_rate":       f"{window_df['anomaly_ensemble'].mean():.1%}",
        "zscore_metrics":     z_metrics,
        "isolation_forest_metrics": if_metrics,
        "ensemble_metrics":   en_metrics,
        "top_anomalous_records": top_anomalies.to_dict(orient="records"),
    })


def get_flagged_ips(start_hour: int, end_hour: int) -> dict:
    """
    Identify all source IP addresses generating suspiciously high token volumes
    within the specified time window.

    Args:
        start_hour: Beginning of the hour window (0-23).
        end_hour:   End of the hour window (0-23).

    Returns:
        dict with ranked list of suspicious IPs and their token/cost footprint.
    """
    try:
        if os.path.exists("telemetry.csv"):
            df = load_telemetry("telemetry.csv")
        else:
            df = load_telemetry_json("mock_metrics.json")
    except FileNotFoundError:
        return {"error": "No telemetry data found."}

    window = df[
        (df["timestamp"].dt.hour >= start_hour) &
        (df["timestamp"].dt.hour <= end_hour)
    ]

    if window.empty:
        return {"flagged_ips": [], "message": "No data in this window."}

    # Group by IP and compute stats
    ip_groups = window.groupby("user_ip").agg(
        total_cost_usd=("cost_usd", "sum"),
        total_tokens=("prompt_tokens", "sum"),
        request_count=("cost_usd", "count"),
        max_prompt_tokens=("prompt_tokens", "max"),
    ).reset_index()

    # Flag IPs with >5000 tokens in a single request OR top 10% of cost
    cost_threshold = ip_groups["total_cost_usd"].quantile(0.90)
    suspicious = ip_groups[
        (ip_groups["max_prompt_tokens"] > 5000) |
        (ip_groups["total_cost_usd"] >= cost_threshold)
    ].sort_values("total_cost_usd", ascending=False)

    return _native({
        "window":       f"{start_hour:02d}:00–{end_hour:02d}:59",
        "flagged_ips":  suspicious.round(4).to_dict(orient="records"),
        "total_ips_in_window": int(window["user_ip"].nunique()),
    })
