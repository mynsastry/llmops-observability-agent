"""
forecaster.py
-------------
Time-series cost forecasting for LLM telemetry using ARIMA (statsmodels).

Pipeline:
  1. Resample per-minute data to hourly cost totals
  2. Fit ARIMA(2,1,2) on the historical series
  3. Forecast the next `hours_ahead` hours with 95% confidence intervals
  4. Return a DataFrame ready for Streamlit charting
"""

import json
import warnings
import os
import pandas as pd
import numpy as np
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.stattools import adfuller

warnings.filterwarnings("ignore")


# ---------------------------------------------------------------------------
# Data Loading & Resampling
# ---------------------------------------------------------------------------

def load_and_resample(path: str = "telemetry.csv") -> pd.DataFrame:
    """
    Load telemetry and resample to hourly cost totals.
    Falls back to JSON if CSV not found.
    """
    if os.path.exists(path):
        df = pd.read_csv(path, parse_dates=["timestamp"])
    else:
        with open("mock_metrics.json") as f:
            raw = json.load(f)
        df = pd.DataFrame(raw)
        df["timestamp"] = pd.to_datetime(df["timestamp"])

    df = df.sort_values("timestamp")
    hourly = (
        df.set_index("timestamp")
        .resample("h")["cost_usd"]
        .sum()
        .rename("hourly_cost_usd")
    )
    return hourly.reset_index()


# ---------------------------------------------------------------------------
# Stationarity Check
# ---------------------------------------------------------------------------

def check_stationarity(series: pd.Series) -> dict:
    """
    Augmented Dickey-Fuller test for stationarity.
    Returns a summary dict for display in the notebook.
    """
    result = adfuller(series.dropna())
    return {
        "adf_statistic": round(result[0], 4),
        "p_value": round(result[1], 6),
        "is_stationary": result[1] < 0.05,
        "critical_values": {k: round(v, 4) for k, v in result[4].items()},
    }


# ---------------------------------------------------------------------------
# ARIMA Forecasting
# ---------------------------------------------------------------------------

def forecast_costs(
    df_hourly: pd.DataFrame = None,
    hours_ahead: int = 24,
    order: tuple = (2, 1, 2),
    alpha: float = 0.05,
) -> pd.DataFrame:
    """
    Fit ARIMA on historical hourly costs and forecast `hours_ahead` future hours.

    Args:
        df_hourly: DataFrame with columns ['timestamp', 'hourly_cost_usd'].
                   If None, loads and resamples from telemetry.csv / mock_metrics.json.
        hours_ahead: Number of hours to forecast (default: 24).
        order: ARIMA (p, d, q) order. Default (2,1,2) works well for this data pattern.
        alpha: Significance level for confidence intervals (0.05 = 95% CI).

    Returns:
        DataFrame with columns:
          - timestamp (future datetime index)
          - forecast (point estimate)
          - lower_ci (lower confidence bound)
          - upper_ci (upper confidence bound)
    """
    if df_hourly is None:
        df_hourly = load_and_resample()

    series = df_hourly.set_index("timestamp")["hourly_cost_usd"].asfreq("h")

    # Fit ARIMA model
    model = ARIMA(series, order=order)
    fitted = model.fit()

    # Forecast
    forecast_result = fitted.get_forecast(steps=hours_ahead)
    mean_forecast = forecast_result.predicted_mean
    conf_int = forecast_result.conf_int(alpha=alpha)

    forecast_df = pd.DataFrame({
        "timestamp": mean_forecast.index,
        "forecast":  mean_forecast.values.clip(min=0),  # costs can't be negative
        "lower_ci":  conf_int.iloc[:, 0].values.clip(min=0),
        "upper_ci":  conf_int.iloc[:, 1].values,
    })

    return forecast_df, fitted


def get_model_summary(fitted_model) -> str:
    """Return ARIMA model summary as a string for notebook display."""
    return str(fitted_model.summary())


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    print("📈 Loading and resampling telemetry to hourly cost series...")
    df_hourly = load_and_resample()
    print(f"   → {len(df_hourly)} hourly observations loaded.")
    print(f"   → Date range: {df_hourly['timestamp'].min()} → {df_hourly['timestamp'].max()}")

    series = df_hourly.set_index("timestamp")["hourly_cost_usd"]
    stat = check_stationarity(series)
    print(f"\n📊 ADF Stationarity Test:")
    print(f"   ADF Statistic : {stat['adf_statistic']}")
    print(f"   p-value       : {stat['p_value']}")
    print(f"   Stationary?   : {'✅ Yes' if stat['is_stationary'] else '❌ No (differencing needed)'}")

    print("\n⚙️  Fitting ARIMA(2,1,2) model...")
    forecast_df, fitted = forecast_costs(df_hourly, hours_ahead=24)
    print(f"   → Model AIC: {fitted.aic:.2f}")
    print(f"\n📅 24-Hour Cost Forecast (first 5 rows):")
    print(forecast_df.head().to_string(index=False))

    total_forecast = forecast_df["forecast"].sum()
    print(f"\n💰 Predicted total LLM spend (next 24h): ${total_forecast:.4f}")
    print("\n✅ Forecasting complete!")
