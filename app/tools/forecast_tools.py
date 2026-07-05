"""app/tools/forecast_tools.py
──────────────────────────────────────────────────────────────────────────────
ADK tool functions for the CostForecastAgent.
These wrap forecaster.py so the agent can call ARIMA forecasting as a tool.
"""

import sys
import os

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from forecaster import load_and_resample, forecast_costs, check_stationarity


def _native(obj):
    """
    Recursively convert numpy scalars / arrays to plain Python types so that
    ADK / Pydantic can serialise the tool return value without errors.
    """
    if isinstance(obj, dict):
        return {k: _native(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_native(v) for v in obj]
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    return obj


def get_forecast_24h() -> dict:
    """
    Run ARIMA(2,1,2) forecasting on historical hourly LLM costs and return
    the predicted spend for the next 24 hours with confidence intervals.

    Returns:
        dict with hourly forecast values, confidence bounds, model fit metrics,
        and a budget alert recommendation.
    """
    try:
        df_hourly = load_and_resample()
    except FileNotFoundError:
        return {"error": "No telemetry data found. Run telemetry_generator.py first."}

    try:
        forecast_df, fitted = forecast_costs(df_hourly, hours_ahead=24)
    except Exception as e:
        return {"error": f"Forecasting failed: {str(e)}"}

    # Budget alert: warn if upper CI exceeds 2× the historical mean
    historical_mean = float(df_hourly["hourly_cost_usd"].mean())
    max_upper_ci    = float(forecast_df["upper_ci"].max())
    budget_alert    = bool(max_upper_ci > (2 * historical_mean))

    # Convert timestamps to strings for JSON serialisation
    forecast_df["timestamp"] = forecast_df["timestamp"].astype(str)
    forecast_records = forecast_df.round(6).to_dict(orient="records")

    return _native({
        "model":                "ARIMA(2,1,2)",
        "model_aic":            round(float(fitted.aic), 2),
        "historical_mean_hourly_cost_usd": round(historical_mean, 6),
        "forecast_total_24h_usd":          round(float(forecast_df["forecast"].sum()), 4),
        "forecast_upper_bound_24h_usd":    round(float(forecast_df["upper_ci"].sum()), 4),
        "budget_alert":         budget_alert,
        "budget_alert_message": (
            f"⚠️ Upper confidence bound (${forecast_df['upper_ci'].sum():.4f}) "
            f"exceeds 2× historical mean (${2 * historical_mean * 24:.4f}/day). "
            "Consider setting a cost cap." if budget_alert else
            "✅ Forecast within normal budget range."
        ),
        "hourly_forecast": forecast_records,
    })


def get_hourly_cost_trend(day_offset: int) -> dict:
    """
    Retrieve the actual hourly LLM cost series for a specific day in the dataset.
    Useful for comparing today's pattern against a previous day.

    Args:
        day_offset: 0 = most recent day, 1 = day before, up to 6 (7-day dataset).

    Returns:
        dict with hourly cost values and summary statistics for that day.
    """
    if not (0 <= day_offset <= 6):
        return {"error": "day_offset must be between 0 (today) and 6 (6 days ago)."}

    try:
        df_hourly = load_and_resample()
    except FileNotFoundError:
        return {"error": "No telemetry data found."}

    # Get unique days and select the requested one
    df_hourly["date"] = df_hourly["timestamp"].dt.date
    unique_days = sorted(df_hourly["date"].unique(), reverse=True)

    if day_offset >= len(unique_days):
        return {"error": f"Only {len(unique_days)} days of data available."}

    target_day = unique_days[day_offset]
    day_data = df_hourly[df_hourly["date"] == target_day].copy()
    day_data["timestamp"] = day_data["timestamp"].astype(str)

    costs = day_data["hourly_cost_usd"].values
    return _native({
        "date":              str(target_day),
        "day_label":         "today" if day_offset == 0 else f"{day_offset} day(s) ago",
        "total_cost_usd":    round(float(costs.sum()), 4),
        "peak_hour_cost":    round(float(costs.max()), 4),
        "avg_hourly_cost":   round(float(costs.mean()), 6),
        "peak_hour":         int(day_data.loc[day_data["hourly_cost_usd"].idxmax(), "timestamp"][11:13]),
        "hourly_series":     day_data[["timestamp", "hourly_cost_usd"]].round(6).to_dict(orient="records"),
    })
