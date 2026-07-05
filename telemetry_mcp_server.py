"""
telemetry_mcp_server.py
-----------------------
A Python MCP (Model Context Protocol) server that exposes LLM telemetry data
as tools for ADK agents to consume.

This demonstrates the MCP server concept required by the course.

Tools exposed:
  - get_telemetry_window(start_hour, end_hour)  → filtered metrics + baseline
  - get_error_summary()                          → error code frequency table
  - get_top_costly_users(top_n)                  → top N most expensive IPs

Run standalone:
    python telemetry_mcp_server.py

ADK agents connect via StdioConnectionParams (subprocess stdio transport).
"""

import json
import sys
from datetime import datetime
from collections import defaultdict

from mcp.server.fastmcp import FastMCP

# ─────────────────────────────────────────────────────────────────────────────
# MCP Server Setup
# ─────────────────────────────────────────────────────────────────────────────

mcp = FastMCP(
    name="llmops-telemetry-server",
    instructions=(
        "You are connected to a live LLM operations telemetry database. "
        "Use the available tools to retrieve metrics, error summaries, and cost breakdowns "
        "for any time window within the past 7 days."
    ),
)


# ─────────────────────────────────────────────────────────────────────────────
# Data Loader (shared across tools)
# ─────────────────────────────────────────────────────────────────────────────

def _load_metrics() -> list:
    """Load metrics from the JSON store. Returns empty list if not found."""
    try:
        with open("mock_metrics.json", "r") as f:
            return json.load(f)
    except FileNotFoundError:
        return []


def _summarise(rows: list) -> dict:
    """Compute aggregate statistics from a list of metric rows."""
    if not rows:
        return {"request_count": 0, "message": "No data for this window."}

    costs   = [r["cost_usd"]    for r in rows]
    latency = [r["latency_ms"]  for r in rows]
    tokens  = [r["prompt_tokens"] + r["completion_tokens"] for r in rows]
    flagged = next(
        (r["user_ip"] for r in rows if r.get("prompt_tokens", 0) > 5000),
        "None detected"
    )
    return {
        "request_count":            len(rows),
        "total_cost_usd":           round(sum(costs), 4),
        "avg_cost_per_request_usd": round(sum(costs) / len(costs), 6),
        "avg_tokens_per_request":   round(sum(tokens) / len(tokens), 1),
        "avg_latency_ms":           round(sum(latency) / len(latency), 1),
        "peak_latency_ms":          max(latency),
        "flagged_suspicious_ip":    flagged,
    }


# ─────────────────────────────────────────────────────────────────────────────
# MCP Tools
# ─────────────────────────────────────────────────────────────────────────────

@mcp.tool()
def get_telemetry_window(start_hour: int, end_hour: int) -> dict:
    """
    Retrieve aggregated LLM telemetry for a specific hour window,
    with a side-by-side baseline from all other hours for comparison.

    Args:
        start_hour: Start of the inspection window (0-23, inclusive).
        end_hour:   End of the inspection window (0-23, inclusive).

    Returns:
        A dict with window_stats, baseline_stats, and pre-computed multipliers.
    """
    if not (0 <= start_hour <= 23 and 0 <= end_hour <= 23):
        return {"error": "Hours must be integers between 0 and 23."}
    if start_hour > end_hour:
        return {"error": "start_hour must be <= end_hour."}

    metrics = _load_metrics()
    if not metrics:
        return {"error": "No telemetry data found. Run telemetry_generator.py first."}

    window, baseline = [], []
    for m in metrics:
        h = datetime.fromisoformat(m["timestamp"]).hour
        (window if start_hour <= h <= end_hour else baseline).append(m)

    ws = _summarise(window)
    bs = _summarise(baseline)

    cost_mult    = round(ws.get("avg_cost_per_request_usd", 0) /
                         max(bs.get("avg_cost_per_request_usd", 1e-9), 1e-9), 2)
    latency_mult = round(ws.get("avg_latency_ms", 0) /
                         max(bs.get("avg_latency_ms", 1e-9), 1e-9), 2)

    return {
        "queried_window":    f"{start_hour:02d}:00–{end_hour:02d}:59",
        "window_stats":      ws,
        "baseline_stats":    bs,
        "cost_multiplier":   f"{cost_mult}x vs baseline",
        "latency_multiplier":f"{latency_mult}x vs baseline",
    }


@mcp.tool()
def get_error_summary() -> dict:
    """
    Return a frequency breakdown of all error codes in the telemetry dataset.
    Useful for rapid incident triage — shows which error types are most prevalent.

    Returns:
        A dict mapping error_code → count, sorted by frequency descending.
    """
    metrics = _load_metrics()
    if not metrics:
        return {"error": "No telemetry data found."}

    counts: dict = defaultdict(int)
    for m in metrics:
        counts[m.get("error_code", "UNKNOWN")] += 1

    return {
        "total_requests": len(metrics),
        "error_breakdown": dict(sorted(counts.items(), key=lambda x: x[1], reverse=True)),
    }


@mcp.tool()
def get_top_costly_users(top_n: int) -> dict:
    """
    Identify the top N most expensive source IPs by total API spend.
    Useful for detecting abuse, runaway agents, or billing anomalies.

    Args:
        top_n: Number of top users to return (e.g., 5 or 10).

    Returns:
        A dict with ranked list of IPs and their total cost and request count.
    """
    if top_n < 1 or top_n > 50:
        return {"error": "top_n must be between 1 and 50."}

    metrics = _load_metrics()
    if not metrics:
        return {"error": "No telemetry data found."}

    ip_stats: dict = defaultdict(lambda: {"total_cost_usd": 0.0, "request_count": 0})
    for m in metrics:
        ip = m.get("user_ip", "unknown")
        ip_stats[ip]["total_cost_usd"] += m.get("cost_usd", 0)
        ip_stats[ip]["request_count"]  += 1

    ranked = sorted(ip_stats.items(), key=lambda x: x[1]["total_cost_usd"], reverse=True)

    return {
        "top_costly_users": [
            {
                "rank":            i + 1,
                "user_ip":         ip,
                "total_cost_usd":  round(stats["total_cost_usd"], 4),
                "request_count":   stats["request_count"],
                "avg_cost":        round(stats["total_cost_usd"] / stats["request_count"], 6),
            }
            for i, (ip, stats) in enumerate(ranked[:top_n])
        ]
    }


# ─────────────────────────────────────────────────────────────────────────────
# Entry point
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("🚀 LLMOps Telemetry MCP Server starting...", file=sys.stderr)
    print("   Tools: get_telemetry_window | get_error_summary | get_top_costly_users",
          file=sys.stderr)
    mcp.run(transport="stdio")
