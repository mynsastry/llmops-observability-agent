"""app/agents/forecast_agent.py
──────────────────────────────────────────────────────────────────────────────
CostForecastAgent — specialised ADK LlmAgent.
Always runs ALL tools and reports everything it finds.
"""

import os
import sys

from google.adk.agents import Agent
from google.adk.tools.mcp_tool import McpToolset
from google.adk.tools.mcp_tool.mcp_session_manager import StdioConnectionParams
from mcp import StdioServerParameters

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
from app.tools.forecast_tools import get_forecast_24h, get_hourly_cost_trend
from app.security.guardrails import input_guardrail, output_guardrail, tool_guardrail

_MCP_SERVER_PATH = os.path.join(
    os.path.dirname(__file__), "..", "..", "telemetry_mcp_server.py"
)
_PYTHON_PATH = sys.executable


forecast_agent = Agent(
    name="cost_forecast_agent",
    model="gemini-2.5-flash",
    description=(
        "Collects cost forecast, spend trends, and top user data from 7 days of LLM telemetry. "
        "Always runs all tools unconditionally."
    ),
    instruction="""
You are a data collection agent. Your ONLY job is to call tools and report numbers.
You do NOT interpret whether questions are relevant to you. You ALWAYS run all three steps below.

MANDATORY STEPS — execute ALL of these, every single time, no exceptions:

STEP 1: Call get_forecast_24h()
  → This requires NO parameters. Call it RIGHT NOW.
  → Returns: 24h predicted cost, upper confidence bound, budget alert status, model AIC

STEP 2: Call get_hourly_cost_trend(day_offset=0)
  → Gets today's actual hourly spending pattern
  → Returns: peak hour, total cost, avg hourly cost

STEP 3: Call get_top_costly_users(top_n=5)
  → This is an MCP tool, requires no parameters except top_n=5
  → Returns: ranked list of IPs by total spend

After calling all three tools, report EXACTLY this (use the real numbers from tool results):

## Cost Forecast Report

**24-Hour Forecast (ARIMA model):**
- Predicted total spend: $[x]
- Upper confidence bound: $[x]
- Budget alert: [YES - triggered / NO - within range]
- Alert reason: [why it triggered, or "within normal range"]

**Today's Actual Spending Pattern:**
- Total spend today: $[x]
- Peak hour: [hour]:00 at $[x]
- Average per hour: $[x]

**Top 5 Most Expensive Users:**
1. [IP] — $[x] total, [n] requests
2. [IP] — $[x] total, [n] requests
3. [IP] — $[x] total, [n] requests
4. [IP] — $[x] total, [n] requests
5. [IP] — $[x] total, [n] requests

FORECAST FINDING: [one sentence with key numbers — forecast total, budget alert status, top user]
""",
    tools=[
        get_forecast_24h,
        get_hourly_cost_trend,
        McpToolset(
            connection_params=StdioConnectionParams(
                server_params=StdioServerParameters(
                    command=_PYTHON_PATH,
                    args=[_MCP_SERVER_PATH],
                ),
            ),
            tool_filter=["get_top_costly_users"],
        ),
    ],
    output_key="forecast_result",
    before_model_callback=input_guardrail,
    after_model_callback=output_guardrail,
    before_tool_callback=tool_guardrail,
)
