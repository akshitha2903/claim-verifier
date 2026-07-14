from enum import Enum

from pydantic import BaseModel, Field, computed_field


class TaskType(str, Enum):
    DECOMPOSE = "decompose"
    VERIFY = "verify"
    ADJUDICATE = "adjudicate"
    RETRIEVE = "retrieve"
    GATE = "gate"


class Message(BaseModel):
    role: str
    content: str


class GatewayResponse(BaseModel):
    content: str
    provider: str
    model: str
    task_type: TaskType
    input_tokens: int
    output_tokens: int
    cost_usd: float
    latency_ms: float
    cache_hit: bool = False
    failover_used: bool = False


class GatewayMetrics(BaseModel):
    total_requests: int = 0
    cache_hits: int = 0
    cache_misses: int = 0
    failover_attempts: int = 0
    failover_successes: int = 0
    total_cost_usd: float = 0.0
    total_input_tokens: int = 0
    total_output_tokens: int = 0
    provider_errors: dict[str, int] = Field(default_factory=dict)
    latencies_ms: list[float] = Field(default_factory=list)

    @computed_field
    @property
    def cache_hit_rate(self) -> float:
        total = self.cache_hits + self.cache_misses
        return self.cache_hits / total if total else 0.0

    @computed_field
    @property
    def cache_cost_saved_usd(self) -> float:
        if not self.cache_hits:
            return 0.0
        avg_cost = self.total_cost_usd / max(self.cache_misses, 1)
        return avg_cost * self.cache_hits
