import logging
from threading import Lock

from app.llm_gateway.schemas import GatewayMetrics, GatewayResponse

logger = logging.getLogger(__name__)

# USD per 1M tokens (approximate; used for cost tracking).
COST_PER_MILLION: dict[str, dict[str, float]] = {
    "groq": {
        "llama-3.3-70b-versatile": {"input": 0.59, "output": 0.79},
        "llama-3.1-8b-instant": {"input": 0.05, "output": 0.08},
        "openai/gpt-oss-120b": {"input": 0.15, "output": 0.60},
    },
    "gemini": {
        "gemini-2.5-flash-lite": {"input": 0.10, "output": 0.40},
        "gemini-2.5-flash": {"input": 0.30, "output": 2.50},
    },
}


def estimate_cost(provider: str, model: str, input_tokens: int, output_tokens: int) -> float:
    rates = COST_PER_MILLION.get(provider, {}).get(model, {"input": 0.10, "output": 0.30})
    return (input_tokens * rates["input"] + output_tokens * rates["output"]) / 1_000_000


class MetricsCollector:
    def __init__(self) -> None:
        self._metrics = GatewayMetrics()
        self._lock = Lock()

    def record(self, response: GatewayResponse, cache_miss: bool = False) -> None:
        with self._lock:
            self._metrics.total_requests += 1
            if response.cache_hit:
                self._metrics.cache_hits += 1
            elif cache_miss:
                self._metrics.cache_misses += 1
            if not response.cache_hit:
                self._metrics.total_cost_usd += response.cost_usd
                self._metrics.total_input_tokens += response.input_tokens
                self._metrics.total_output_tokens += response.output_tokens
            self._metrics.latencies_ms.append(response.latency_ms)

    def record_failover_attempt(self) -> None:
        with self._lock:
            self._metrics.failover_attempts += 1

    def record_failover_success(self) -> None:
        with self._lock:
            self._metrics.failover_successes += 1

    def record_provider_error(self, provider: str) -> None:
        with self._lock:
            self._metrics.provider_errors[provider] = self._metrics.provider_errors.get(provider, 0) + 1

    def snapshot(self) -> GatewayMetrics:
        with self._lock:
            return GatewayMetrics.model_validate(self._metrics.model_dump())
