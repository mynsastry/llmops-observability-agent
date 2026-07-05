"""app/agents/anomaly_agent.py
──────────────────────────────────────────────────────────────────────────────
AnomalyDetectionAgent — specialised ADK LlmAgent.
Always runs ALL tools and reports everything it finds.
"""

import os
import sys

from google.adk.agents import Agent
from google.adk.tools.mcp_tool import McpToolset
from google.adk.tools.mcp_tool.mcp_session_manager import StdioConnectionParams
from mcp import StdioServerParameters

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
from app.tools.anomaly_tools import run_anomaly_scan, get_flagged_ips
from app.security.guardrails import input_guardrail, output_guardrail, tool_guardrail

_MCP_SERVER_PATH = os.path.join(
    os.path.dirname(__file__), "..", "..", "telemetry_mcp_server.py"
)
_PYTHON_PATH = sys.executable


anomaly_agent = Agent(
    name="anomaly_detection_agent",
    model="gemini-2.5-flash",
    description=(
        "Collects anomaly detection data, error summaries, and suspicious IP information "
        "from 7 days of LLM telemetry. Always runs all tools unconditionally."
    ),
    instruction="""
You are a data collection agent. Your ONLY job is to call tools and report numbers.
You do NOT interpret whether questions are relevant to you. You ALWAYS run all four steps below.

MANDATORY STEPS — execute ALL of these, every single time, no exceptions:

STEP 1: Call get_error_summary()
  → This requires NO parameters. Call it RIGHT NOW.
  → It returns: total requests, OK count, PROMPT_INJECTION_DETECTED count, API_TIMEOUT count, LATENCY_THRESHOLD_EXCEEDED count

STEP 2: Call run_anomaly_scan(start_hour=0, end_hour=23)
  → Scans the full 24-hour day for ML anomalies
  → Returns: anomaly rate, Z-Score metrics, Isolation Forest metrics, top flagged records

STEP 3: Call get_flagged_ips(start_hour=0, end_hour=23)
  → Finds all suspicious IP addresses in the full day
  → Returns: ranked list of IPs by total cost

STEP 4: Call get_telemetry_window(start_hour=2, end_hour=4)
  → Gets the known spike window (2-4 AM) vs baseline comparison
  → Returns: cost multiplier, avg latency, flagged IP

After calling all four tools, report EXACTLY this (use the real numbers from tool results):

## Anomaly Detection Report

**Error Summary (full dataset):**
- Total requests: [number]
- Successful (OK): [number]
- Prompt injections detected: [number]
- API timeouts: [number]
- Latency threshold exceeded: [number]

**ML Anomaly Scan (full day):**
- Total anomalies detected: [number] ([rate]% of traffic)
- Z-Score method: precision=[x], recall=[x], F1=[x]
- Isolation Forest: precision=[x], recall=[x], F1=[x]
- Better method: [whichever has higher F1]

**Suspicious IPs:**
- Top IP: [ip] — total cost $[x], [n] requests
- [list top 3]

**Spike Window (2-4 AM):**
- Cost during spike: $[x] vs baseline $[x] ([multiplier]x normal)

ANOMALY FINDING: [one sentence with the key numbers]
""",
    tools=[
        run_anomaly_scan,
        get_flagged_ips,
        McpToolset(
            connection_params=StdioConnectionParams(
                server_params=StdioServerParameters(
                    command=_PYTHON_PATH,
                    args=[_MCP_SERVER_PATH],
                ),
            ),
            tool_filter=["get_telemetry_window", "get_error_summary"],
        ),
    ],
    output_key="anomaly_result",
    before_model_callback=input_guardrail,
    after_model_callback=output_guardrail,
    before_tool_callback=tool_guardrail,
)
