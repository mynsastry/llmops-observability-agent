"""app/agent.py
──────────────────────────────────────────────────────────────────────────────
Root agent definition for the LLMOps Multi-Agent Observability System.

Architecture:
  root_agent  (SequentialAgent)
    └── ParallelAgent          ← anomaly_agent + forecast_agent run concurrently
    └── report_agent           ← synthesises both results into incident report

This module exposes `root_agent` — required by `adk run app`.

Concepts demonstrated:
  ✅ Multi-agent system     — SequentialAgent + ParallelAgent + 3 LlmAgents
  ✅ MCP server             — anomaly_agent + forecast_agent connect via McpToolset
  ✅ Agent skills (tools)   — each specialist has dedicated typed tool functions
  ✅ Security features      — input/output/tool guardrails on all agents
"""

from google.adk.agents import SequentialAgent, ParallelAgent

from app.agents.anomaly_agent import anomaly_agent
from app.agents.forecast_agent import forecast_agent
from app.agents.report_agent import report_agent

# ── Step 1: Run anomaly detection and cost forecasting IN PARALLEL ────────────
# Both agents receive the same user query and write their findings to
# separate session state keys (anomaly_result and forecast_result).
parallel_analysis = ParallelAgent(
    name="parallel_analysis",
    description="Runs anomaly detection and cost forecasting concurrently.",
    sub_agents=[anomaly_agent, forecast_agent],
)

# ── Step 2: Synthesise the parallel results into one executive report ─────────
# report_agent reads {anomaly_result} and {forecast_result} from session state.

# ── Root Agent: SequentialAgent orchestrates the full pipeline ────────────────
root_agent = SequentialAgent(
    name="llmops_orchestrator",
    description=(
        "LLMOps multi-agent observability system. "
        "Runs parallel anomaly detection and cost forecasting, "
        "then synthesises findings into an executive incident report."
    ),
    sub_agents=[parallel_analysis, report_agent],
)
