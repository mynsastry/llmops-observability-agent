"""
agent_tools.py
--------------
Standalone data-access tools callable by the Gemini function-calling agent.
"""

import json
from datetime import datetime


def fetch_system_metrics(start_hour: int, end_hour: int) -> list:
    """
    Queries the time-series metric data store for token usage, costs, and latency spikes.

    Args:
        start_hour: Beginning hour of the inspection window (0–23).
        end_hour:   Ending hour of the inspection window (0–23).

    Returns:
        List of metric records falling within the specified hour range.
    """
    with open("mock_metrics.json", "r") as f:
        metrics = json.load(f)

    filtered = []
    for m in metrics:
        dt = datetime.fromisoformat(m["timestamp"])
        if start_hour <= dt.hour <= end_hour:
            filtered.append(m)

    return filtered


def fetch_cloud_logs(severity_filter: str = None) -> list:
    """
    Queries system infrastructure logs filtered by severity level.

    Args:
        severity_filter: One of 'INFO', 'WARN', 'ERROR', or None for all severities.

    Returns:
        List of log entries matching the severity filter.
    """
    try:
        with open("mock_logs.json", "r") as f:
            logs = json.load(f)
    except FileNotFoundError:
        return [{"error": "mock_logs.json not found. Run telemetry_generatory.py first."}]

    if severity_filter:
        logs = [lg for lg in logs if lg.get("severity") == severity_filter.upper()]

    return logs


def get_error_summary() -> dict:
    """
    Returns a summary of error code frequencies from the telemetry dataset.
    Useful for quick triage of ongoing incidents.
    """
    try:
        with open("mock_metrics.json", "r") as f:
            metrics = json.load(f)
    except FileNotFoundError:
        return {"error": "mock_metrics.json not found."}

    summary: dict = {}
    for m in metrics:
        code = m.get("error_code", "UNKNOWN")
        summary[code] = summary.get(code, 0) + 1

    # Sort by frequency descending
    return dict(sorted(summary.items(), key=lambda x: x[1], reverse=True))