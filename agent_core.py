import os
import json
from datetime import datetime
from google import genai
from google.genai import types

# Load API key — set the GEMINI_API_KEY environment variable before running
GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY")
if not GEMINI_API_KEY:
    raise EnvironmentError(
        "GEMINI_API_KEY environment variable is not set.\n"
        "Run: export GEMINI_API_KEY='your-key-here'"
    )

# 1. Initialize the Gemini Client
# Make sure your GEMINI_API_KEY environment variable is set
client = genai.Client(api_key=GEMINI_API_KEY)


# 2. Define the Actual Tools the Agent Can Call
def get_aggregated_metrics(start_hour: int, end_hour: int) -> str:
    """
    Queries the time-series metric data store for token usage, financial costs, and latency spikes.
    Returns stats for the requested window AND a baseline from all other hours so the
    agent can make a grounded comparison without guessing what is 'normal'.
    Args:
        start_hour: The beginning hour of the window to inspect (0-23)
        end_hour: The ending hour of the window to inspect (0-23)
    """
    try:
        with open("mock_metrics.json", "r") as f:
            metrics = json.load(f)
    except FileNotFoundError:
        return "Error: mock_metrics.json not found. Run telemetry_generator.py first."

    window_rows = []
    baseline_rows = []

    for m in metrics:
        dt = datetime.fromisoformat(m["timestamp"])
        if start_hour <= dt.hour <= end_hour:
            window_rows.append(m)
        else:
            baseline_rows.append(m)

    def summarise(rows):
        if not rows:
            return {}
        tokens   = [r["prompt_tokens"] + r["completion_tokens"] for r in rows]
        costs    = [r["cost_usd"]    for r in rows]
        latency  = [r["latency_ms"]  for r in rows]
        attacker = next(
            (r["user_ip"] for r in rows if r["prompt_tokens"] > 5000), "None detected"
        )
        return {
            "request_count":            len(rows),
            "total_cost_usd":           round(sum(costs), 4),
            "avg_cost_per_request_usd": round(sum(costs) / len(costs), 6),
            "avg_tokens_per_request":   round(sum(tokens) / len(tokens), 1),
            "avg_latency_ms":           round(sum(latency) / len(latency), 1),
            "peak_latency_ms":          max(latency),
            "flagged_suspicious_ip":    attacker,
        }

    window_stats   = summarise(window_rows)
    baseline_stats = summarise(baseline_rows)

    # Pre-compute ratios so Gemini reasons from hard numbers, not guesswork
    cost_ratio    = round(window_stats["avg_cost_per_request_usd"] /
                          max(baseline_stats["avg_cost_per_request_usd"], 1e-9), 2)
    latency_ratio = round(window_stats["avg_latency_ms"] /
                          max(baseline_stats["avg_latency_ms"], 1e-9), 2)

    return json.dumps({
        "queried_window":  f"{start_hour:02d}:00 – {end_hour:02d}:59",
        "window_stats":    window_stats,
        "baseline_stats":  baseline_stats,
        "cost_multiplier":    f"{cost_ratio}x vs baseline",
        "latency_multiplier": f"{latency_ratio}x vs baseline",
    }, indent=2)


# 3. Establish the Agent's Professional Persona
system_instruction = """
You are 'SRE-Agent-Alpha', an expert Cloud Site Reliability Engineer (SRE) and LLMOps Specialist.
Your job is to investigate infrastructure anomalies, high-latency bottlenecks, and runaway LLM billing costs.

Guidelines:
1. Always base your conclusions strictly on the data returned by your available tools.
2. When answering, provide a structured markdown executive summary.
3. Be concise, technical, and pinpoint the exact root cause (e.g., specific time, IP addresses, or thresholds crossed).
"""


# 4. Execute the Agent Loop
def run_devops_agent(user_query: str):
    print(f"🤖 User: {user_query}\n")
    print("⚙️ Agent is analyzing data pools...")

    # Bundle tools together for Gemini to access natively
    my_tools = [get_aggregated_metrics]

    response = client.models.generate_content(
        model='gemini-2.5-flash',
        contents=user_query,
        config=types.GenerateContentConfig(
            system_instruction=system_instruction,
            tools=my_tools,
            temperature=0.2,  # Lower temperature ensures deterministic analytical reasoning
        )
    )

    # Check if Gemini decided to call a tool
    if response.function_calls:
        for call in response.function_calls:
            print(f"🔧 [Tool Call Detected]: {call.name} with args {call.args}")

            # Execute the function locally map strings to function references
            if call.name == "get_aggregated_metrics":
                tool_result = get_aggregated_metrics(
                    start_hour=int(call.args["start_hour"]),
                    end_hour=int(call.args["end_hour"])
                )

                print("🔄 Sending tool analysis back to Agent Core...")
                # Send the data back to Gemini so it can formulate the final analysis
                final_response = client.models.generate_content(
                    model='gemini-2.5-flash',
                    contents=[
                        types.Content(role="user", parts=[types.Part.from_text(text=user_query)]),
                        response.candidates[0].content,  # Include the model's function call intent
                        types.Content(role="tool", parts=[
                            types.Part.from_function_response(
                                name=call.name,
                                response={"result": tool_result}
                            )
                        ])
                    ],
                    config=types.GenerateContentConfig(system_instruction=system_instruction)
                )
                print("\n📝 Final Post-Mortem Report from Agent:")
                print(final_response.text)
    else:
        print("\n📝 Agent Response:")
        print(response.text)


if __name__ == "__main__":
    # Test our query right against the 3:00 AM spike window we generated earlier!
    sample_query = "Why did our LLM costs spike drastically between 2 AM and 4 AM?"
    run_devops_agent(sample_query)