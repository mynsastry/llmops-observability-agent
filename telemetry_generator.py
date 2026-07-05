import json
import random
import csv
from datetime import datetime, timedelta
from pydantic import BaseModel
from typing import List, Tuple


# --- PYDANTIC SCHEMAS ---
class CloudLogEntry(BaseModel):
    timestamp: str
    service_name: str
    severity: str
    message: str
    trace_id: str
    region: str
    error_code: str


class LLMMetricSample(BaseModel):
    timestamp: str
    endpoint: str
    model_name: str
    request_type: str
    user_id: str
    user_ip: str
    region: str
    prompt_tokens: int
    completion_tokens: int
    latency_ms: int
    cost_usd: float
    error_code: str
    # Ground truth anomaly label for ML evaluation
    anomaly_label: int  # 0 = normal, 1 = anomaly


# --- CONSTANTS ---
MODELS = ["gemini-2.5-flash", "gemini-2.5-pro", "gemini-1.5-flash"]
REQUEST_TYPES = ["chat_completion", "rag_retrieval", "summarization", "embedding"]
REGIONS = ["us-central1", "us-east1", "europe-west1", "asia-northeast1"]
USERS = [f"user_{i:04d}" for i in range(1, 51)]

# LLM pricing (per 1k tokens)
PRICING = {
    "gemini-2.5-flash":  {"prompt": 0.0015, "completion": 0.002},
    "gemini-2.5-pro":    {"prompt": 0.0035, "completion": 0.007},
    "gemini-1.5-flash":  {"prompt": 0.00075, "completion": 0.001},
}


def _compute_cost(model: str, prompt_tokens: int, completion_tokens: int) -> float:
    p = PRICING[model]
    return round((prompt_tokens / 1000) * p["prompt"] + (completion_tokens / 1000) * p["completion"], 6)


# --- DATA GENERATOR ---
def generate_mock_telemetry(
    num_days: int = 7,
    start_date: str = None
) -> Tuple[List[CloudLogEntry], List[LLMMetricSample]]:
    """
    Generates num_days of realistic per-minute LLM telemetry with injected anomalies.

    Anomaly windows (same pattern injected each day for ML detectability):
      - Hours 02:00–03:00  → RAG latency bottleneck (high latency, WARN severity)
      - Hours 03:00–03:30  → Prompt injection attack (maxed context, cost explosion, ERROR)
      - Hours 14:00–14:30  → Error storm (elevated error codes, moderate latency)
    """
    logs: List[CloudLogEntry] = []
    metrics: List[LLMMetricSample] = []

    if start_date is None:
        base_time = datetime.now() - timedelta(days=num_days - 1)
        base_time = base_time.replace(hour=0, minute=0, second=0, microsecond=0)
    else:
        base_time = datetime.strptime(start_date, "%Y-%m-%d")

    for day in range(num_days):
        day_base = base_time + timedelta(days=day)

        for minute in range(0, 1440):
            current_time = day_base + timedelta(minutes=minute)
            time_str = current_time.isoformat()
            trace_id = f"tr-{random.randint(100000, 999999)}"
            model = random.choice(MODELS)
            request_type = random.choices(
                REQUEST_TYPES, weights=[0.5, 0.25, 0.15, 0.10]
            )[0]
            region = random.choice(REGIONS)
            user_id = random.choice(USERS)
            anomaly_label = 0
            error_code = "OK"

            hour = current_time.hour
            minute_of_day = minute

            # --- Anomaly Window 1: RAG Latency Bottleneck (02:00–03:00) ---
            if 120 <= (minute % 1440) < 180:
                latency = random.randint(3500, 6000)
                prompt_tokens = random.randint(800, 1200)
                completion_tokens = random.randint(200, 400)
                severity = "WARN"
                log_msg = "Vector DB query latency exceeded threshold. Target index: embeddings_v2."
                user_ip = f"192.168.1.{random.randint(10, 50)}"
                anomaly_label = 1
                error_code = "LATENCY_THRESHOLD_EXCEEDED"

            # --- Anomaly Window 2: Prompt Injection Attack (03:00–03:30) ---
            elif 180 <= (minute % 1440) < 210:
                latency = random.randint(8000, 12000)
                prompt_tokens = 8192
                completion_tokens = 4096
                severity = "ERROR"
                log_msg = "CRITICAL: Recursive prompt injection loop detected. Context overflow imminent."
                user_ip = "192.168.1.99"
                user_id = "user_0000"  # The attacker
                model = "gemini-2.5-pro"  # Attacker targets most expensive model
                anomaly_label = 1
                error_code = "PROMPT_INJECTION_DETECTED"

            # --- Anomaly Window 3: Afternoon Error Storm (14:00–14:30) ---
            elif 840 <= (minute % 1440) < 870:
                latency = random.randint(1500, 3000)
                prompt_tokens = random.randint(400, 700)
                completion_tokens = random.randint(50, 150)
                severity = "ERROR"
                log_msg = "Upstream model API timeout. Retry budget exhausted."
                user_ip = f"10.0.0.{random.randint(1, 20)}"
                anomaly_label = 1
                error_code = "API_TIMEOUT"

            # --- Normal Baseline ---
            else:
                # Realistic traffic pattern: higher during business hours
                if 8 <= hour <= 18:
                    latency = random.randint(200, 600)
                    prompt_tokens = random.randint(300, 800)
                    completion_tokens = random.randint(100, 400)
                else:
                    latency = random.randint(150, 350)
                    prompt_tokens = random.randint(150, 400)
                    completion_tokens = random.randint(80, 200)
                severity = "INFO"
                log_msg = "Chat completion processed successfully."
                user_ip = f"192.168.1.{random.randint(10, 50)}"

            cost = _compute_cost(model, prompt_tokens, completion_tokens)

            metrics.append(LLMMetricSample(
                timestamp=time_str,
                endpoint="/v1/chat/agent",
                model_name=model,
                request_type=request_type,
                user_id=user_id,
                user_ip=user_ip,
                region=region,
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                latency_ms=latency,
                cost_usd=cost,
                error_code=error_code,
                anomaly_label=anomaly_label,
            ))

            logs.append(CloudLogEntry(
                timestamp=time_str,
                service_name="rag-chat-service",
                severity=severity,
                message=log_msg,
                trace_id=trace_id,
                region=region,
                error_code=error_code,
            ))

    return logs, metrics


if __name__ == "__main__":
    print("🔄 Generating 7-day LLM telemetry dataset...")
    logs, metrics = generate_mock_telemetry(num_days=7)

    print(f"✅ Generated {len(logs)} log entries and {len(metrics)} metric samples.")
    print(f"   → Anomalous samples: {sum(m.anomaly_label for m in metrics)} "
          f"({100 * sum(m.anomaly_label for m in metrics) / len(metrics):.1f}%)")

    # Save as JSON (for Streamlit app)
    with open("mock_metrics.json", "w") as f:
        json.dump([m.model_dump() for m in metrics], f, indent=2)
    print("📁 Saved mock_metrics.json")

    # Save as CSV (for Kaggle notebook / pandas)
    fieldnames = list(metrics[0].model_dump().keys())
    with open("telemetry.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for m in metrics:
            writer.writerow(m.model_dump())
    print("📁 Saved telemetry.csv")

    # Save logs as JSON
    with open("mock_logs.json", "w") as f:
        json.dump([lg.model_dump() for lg in logs], f, indent=2)
    print("📁 Saved mock_logs.json")
    print("\n🚀 Dataset ready! Run: streamlit run app.py")