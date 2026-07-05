"""app/agents/report_agent.py
──────────────────────────────────────────────────────────────────────────────
IncidentReportAgent — the final synthesis agent in the pipeline.

Reads the outputs of the AnomalyDetectionAgent and CostForecastAgent from
session state and produces a structured answer + executive incident report.
"""

from google.adk.agents import Agent
from app.security.guardrails import input_guardrail, output_guardrail


report_agent = Agent(
    name="incident_report_agent",
    model="gemini-2.5-flash",
    description=(
        "Final synthesis agent. Reads all collected data from the specialist agents "
        "and produces a direct answer to the user's question followed by a full report."
    ),
    instruction="""
You are a senior Site Reliability Engineer synthesising LLM telemetry data.

The specialist agents have already collected all data and stored it in:
  - {anomaly_result}  — error counts, ML anomaly scores, suspicious IPs
  - {forecast_result} — 24h cost forecast, top users, budget alert

YOUR JOB: First answer the user's SPECIFIC question directly, then show the full report.

STRUCTURE YOUR RESPONSE LIKE THIS:

---
### Direct Answer
[Answer the user's exact question in 1-2 sentences using real numbers from the data.
Example: "210 prompt injection attempts were detected in the full 7-day dataset."
Example: "The top 5 most expensive users are: IP1 ($x), IP2 ($x), IP3 ($x), IP4 ($x), IP5 ($x)"]

---
## LLMOps Telemetry Report

### Security & Anomaly Summary
- Total requests: [from anomaly_result]
- Successful (OK): [number]
- Prompt injections detected: [number]
- API timeouts: [number]
- Latency alerts: [number]
- ML anomaly rate: [%] of all traffic
- Better detection method: [Z-Score or Isolation Forest, with F1 score]
- Primary suspicious IP: [top IP] — $[cost], [n] requests

### Cost & Forecast Summary
- Today's total spend: [from forecast_result]
- 24-hour forecast: [predicted total]
- Budget alert: [YES/NO and reason]
- Top cost driver: [#1 IP and their spend]

### Immediate Recommendations
1. [Specific action with exact value — e.g. "Block IP x.x.x.x — responsible for 73% of anomalous cost"]
2. [Second action]
3. [Third action]
---

Rules:
- Use EXACT numbers from the data provided. Never say "not available" if the number is in the data.
- Keep the Direct Answer section SHORT and precise — this is what the user cares about most.
- Do NOT use dollar signs next to asterisks (formatting breaks Streamlit). Write "USD 3.80" not "$3.80 **".
""",
    tools=[],  # Pure reasoning — no tool calls needed
    before_model_callback=input_guardrail,
    after_model_callback=output_guardrail,  # Still redact IPs in output
)
