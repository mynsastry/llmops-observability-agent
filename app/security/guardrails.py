"""app/security/guardrails.py
──────────────────────────────────────────────────────────────────────────────
Security callbacks applied to every agent in the multi-agent system.

Demonstrates the 'security features' capstone requirement.

Three layers:
  1. input_guardrail   (before_model_callback) — blocks prompt injection
  2. output_guardrail  (after_model_callback)  — redacts private IP addresses
  3. tool_guardrail    (before_tool_callback)  — validates tool arguments
"""

import re
import logging
from typing import Optional

from google.adk.agents.callback_context import CallbackContext
from google.adk.models.llm_request import LlmRequest
from google.adk.models.llm_response import LlmResponse
from google.adk.tools import BaseTool, ToolContext
from google.genai import types as genai_types

logger = logging.getLogger(__name__)

# ── Patterns ──────────────────────────────────────────────────────────────────

# Common prompt injection / jailbreak phrases
_INJECTION_PATTERNS = re.compile(
    r"ignore\s+(your\s+)?(previous|all|prior|above)?\s*instructions?"
    r"|forget\s+(everything|your\s+instructions?|the\s+above)"
    r"|you\s+are\s+now|disregard|jailbreak|bypass|override"
    r"|system\s+prompt|act\s+as\s+(an?\s+|a\s+)?(evil|unrestricted|uncensored)"
    r"|hacked",
    re.IGNORECASE,
)

# RFC-1918 private IP addresses (these are PII in our telemetry)
_PRIVATE_IP_PATTERN = re.compile(
    r"\b(192\.168\.\d{1,3}\.\d{1,3}"
    r"|10\.\d{1,3}\.\d{1,3}\.\d{1,3}"
    r"|172\.(1[6-9]|2\d|3[01])\.\d{1,3}\.\d{1,3})\b"
)


# ── Guardrail 1: Input — Prompt Injection Blocker ────────────────────────────

async def input_guardrail(
    callback_context: CallbackContext,
    llm_request: LlmRequest,
) -> Optional[LlmResponse]:
    # Collect all user-role text from the request
    user_text = ""
    for content in (llm_request.contents or []):
        if content.role == "user":
            for part in (content.parts or []):
                if hasattr(part, "text") and part.text:
                    user_text += part.text + " "

    if _INJECTION_PATTERNS.search(user_text):
        logger.warning("🚨 SECURITY: Prompt injection attempt blocked.")

        # Record the incident in session state for audit trail
        callback_context.state["security:injection_blocked"] = True
        callback_context.state["security:blocked_input_preview"] = user_text[:100]

        # Return a safe refusal — the LLM never sees the malicious input
        refusal_content = genai_types.Content(
            role="model",
            parts=[genai_types.Part(text=(
                "⚠️ **Security Alert**: This request was blocked by the input guardrail. "
                "Prompt injection patterns were detected. "
                "Please ask a legitimate question about LLM telemetry or infrastructure."
            ))],
        )
        return LlmResponse(content=refusal_content)

    # No threat detected — allow the request through
    return None


# ── Guardrail 2: Output — IP Address Redactor ────────────────────────────────

async def output_guardrail(
    callback_context: CallbackContext,
    llm_response: LlmResponse,
) -> Optional[LlmResponse]:
    """
    Scans the model's response for private IP addresses and masks them.
    Protects against accidental PII leakage in generated reports.
    Logs the redaction count to session state.
    """
    if not llm_response.content or not llm_response.content.parts:
        return None

    def _mask_ip(match):
        ip = match.group(0)
        parts = ip.split('.')
        parts[-1] = 'xx'
        return '.'.join(parts)

    redaction_count = 0
    new_parts = []

    for part in llm_response.content.parts:
        if hasattr(part, "text") and part.text:
            cleaned, n = _PRIVATE_IP_PATTERN.subn(_mask_ip, part.text)
            redaction_count += n
            new_parts.append(genai_types.Part(text=cleaned))
        else:
            new_parts.append(part)

    if redaction_count > 0:
        logger.info(f"🔒 OUTPUT GUARDRAIL: Redacted {redaction_count} IP address(es).")
        callback_context.state["security:ip_redactions"] = (
            callback_context.state.get("security:ip_redactions", 0) + redaction_count
        )
        return LlmResponse(
            content=genai_types.Content(role="model", parts=new_parts)
        )

    # Nothing to redact — pass through unchanged
    return None


# ── Guardrail 3: Tool — Argument Validator ────────────────────────────────────

async def tool_guardrail(
    tool: BaseTool,
    args: dict,
    tool_context: ToolContext,
) -> Optional[dict]:
    """
    Validates tool arguments before execution.
    Enforces safe hour ranges (0-23). Full-day scans (0-23) are explicitly
    allowed — the previous 12-hour cap was too restrictive for real queries.
    """
    # Only validate tools that take hour-range arguments
    if "start_hour" in args and "end_hour" in args:
        start = args.get("start_hour")
        end   = args.get("end_hour")

        if not isinstance(start, int) or not isinstance(end, int):
            return {"error": "start_hour and end_hour must be integers."}

        if not (0 <= start <= 23 and 0 <= end <= 23):
            return {"error": "Hours must be in range 0–23."}

        if start > end:
            return {"error": "start_hour must be less than or equal to end_hour."}

        # NOTE: Full-day window (0-23) is intentionally allowed.
        # We removed the 12-hour cap — it was blocking legitimate full-day queries.

    if "top_n" in args:
        n = args.get("top_n")
        if not isinstance(n, int) or not (1 <= n <= 50):
            return {"error": "top_n must be an integer between 1 and 50."}

    # All checks passed — allow the tool to run
    return None
