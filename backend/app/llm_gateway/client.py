import logging
import time

import httpx
from redis.asyncio import Redis

from app.core.config import Settings
from app.llm_gateway.cache import SemanticCache
from app.llm_gateway.metrics import MetricsCollector, estimate_cost
from app.observability import log_generation
from app.llm_gateway.providers.base import ProviderAdapter
from app.llm_gateway.providers.gemini import GeminiProvider
from app.llm_gateway.providers.groq import GroqProvider
from app.llm_gateway.resilience import CircuitBreaker, RateLimiter, backoff_sleep
from app.llm_gateway.routing import RouteTarget, get_route
from app.llm_gateway.schemas import GatewayResponse, Message, TaskType

logger = logging.getLogger(__name__)


class Gateway:
    def __init__(self, settings: Settings, redis: Redis) -> None:
        self._settings = settings
        self._providers: dict[str, ProviderAdapter] = {
            "groq": GroqProvider(
                api_key=settings.groq_api_key,
                base_url=settings.groq_base_url,
                timeout=settings.gateway_timeout_seconds,
                max_completion_tokens=settings.groq_max_completion_tokens,
                reasoning_effort=settings.groq_reasoning_effort,
                temperature=settings.groq_temperature,
                top_p=settings.groq_top_p,
            ),
            "gemini": GeminiProvider(
                api_key=settings.google_api_key,
                base_url=settings.gemini_base_url,
                timeout=settings.gateway_timeout_seconds,
            ),
        }
        self._cache = SemanticCache(
            redis=redis,
            google_api_key=settings.google_api_key,
            gemini_base_url=settings.gemini_base_url,
            embedding_model=settings.gemini_embedding_model,
            threshold=settings.cache_similarity_threshold,
            request_timeout=settings.gateway_timeout_seconds,
        )
        self._circuit_breaker = CircuitBreaker(
            failure_threshold=settings.circuit_breaker_failures,
            recovery_seconds=settings.circuit_breaker_recovery_seconds,
        )
        self._rate_limiter = RateLimiter(max_per_minute=settings.rate_limit_per_minute)
        self._metrics = MetricsCollector()

    @property
    def metrics(self) -> MetricsCollector:
        return self._metrics

    def _cache_enabled_for_task(self, task_type: TaskType) -> bool:
        toggle_map = {
            TaskType.DECOMPOSE: self._settings.cache_enabled_decompose,
            TaskType.VERIFY: self._settings.cache_enabled_verify,
            TaskType.ADJUDICATE: self._settings.cache_enabled_adjudicate,
            TaskType.RETRIEVE: self._settings.cache_enabled_retrieve,
            TaskType.GATE: self._settings.cache_enabled_gate,
        }
        return toggle_map.get(task_type, False)

    async def complete(
        self,
        messages: list[Message],
        task_type: TaskType,
        *,
        cache_enabled: bool | None = None,
        route_override: RouteTarget | None = None,
    ) -> GatewayResponse:
        should_cache = self._cache_enabled_for_task(task_type)
        if cache_enabled is not None:
            should_cache = cache_enabled

        if should_cache:
            cached = await self._cache.lookup(messages, task_type)
            if cached:
                self._metrics.record(cached)
                return cached

        start = time.perf_counter()
        if route_override is not None:
            target = route_override
            result, target = await self._call_route(target, messages)
            failover_used = False
        else:
            plan = get_route(task_type, self._settings)
            failover_used = False

            try:
                result, target = await self._call_route(plan.primary, messages)
            except Exception as primary_error:
                if plan.secondary is None:
                    self._metrics.record_provider_error(plan.primary.provider)
                    raise RuntimeError(
                        f"Provider failed for task_type={task_type.value}: {primary_error}"
                    ) from primary_error

                logger.warning(
                    "Primary provider failed (%s/%s): %s — failing over to %s/%s",
                    plan.primary.provider,
                    plan.primary.model,
                    primary_error,
                    plan.secondary.provider,
                    plan.secondary.model,
                )
                self._metrics.record_failover_attempt()
                self._metrics.record_provider_error(plan.primary.provider)
                failover_used = True
                try:
                    result, target = await self._call_route(plan.secondary, messages)
                    self._metrics.record_failover_success()
                except Exception as secondary_error:
                    self._metrics.record_provider_error(plan.secondary.provider)
                    logger.error("Failover provider also failed: %s", secondary_error)
                    raise RuntimeError(
                        f"All providers failed for task_type={task_type.value}"
                    ) from secondary_error

        latency_ms = (time.perf_counter() - start) * 1000
        cost = estimate_cost(target.provider, target.model, result.input_tokens, result.output_tokens)
        response = GatewayResponse(
            content=result.content,
            provider=target.provider,
            model=target.model,
            task_type=task_type,
            input_tokens=result.input_tokens,
            output_tokens=result.output_tokens,
            cost_usd=cost,
            latency_ms=latency_ms,
            cache_hit=False,
            failover_used=failover_used,
        )
        self._metrics.record(response, cache_miss=True)
        log_generation(
            model=response.model,
            provider=response.provider,
            input_tokens=response.input_tokens,
            output_tokens=response.output_tokens,
            cost_usd=response.cost_usd,
            latency_ms=response.latency_ms,
            cache_hit=response.cache_hit,
            task_type=task_type.value,
            input_messages=[message.model_dump() for message in messages],
            output_text=response.content,
        )
        if should_cache:
            await self._cache.store(messages, task_type, response)
        return response

    async def _call_route(self, target: RouteTarget, messages: list[Message]):
        provider = self._providers[target.provider]
        if self._circuit_breaker.is_open(target.provider):
            raise RuntimeError(f"Circuit breaker open for {target.provider}")
        if not self._rate_limiter.allow(target.provider):
            raise RuntimeError(f"Rate limit exceeded for {target.provider}")

        last_error: Exception | None = None
        for attempt in range(self._settings.gateway_max_retries):
            try:
                result = await provider.complete(messages, target.model)
                self._circuit_breaker.record_success(target.provider)
                return result, target
            except (httpx.HTTPError, ValueError) as exc:
                last_error = exc
                self._circuit_breaker.record_failure(target.provider)
                if attempt < self._settings.gateway_max_retries - 1:
                    await backoff_sleep(
                        attempt,
                        self._settings.backoff_base_seconds,
                        self._settings.backoff_max_seconds,
                    )
        raise last_error or RuntimeError(f"Provider {target.provider} failed")
