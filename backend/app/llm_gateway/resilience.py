import asyncio
import logging
import random
import time

logger = logging.getLogger(__name__)


class CircuitBreaker:
    def __init__(self, failure_threshold: int, recovery_seconds: float) -> None:
        self._failure_threshold = failure_threshold
        self._recovery_seconds = recovery_seconds
        self._failures: dict[str, int] = {}
        self._opened_at: dict[str, float] = {}

    def is_open(self, provider: str) -> bool:
        opened = self._opened_at.get(provider)
        if opened is None:
            return False
        if time.monotonic() - opened >= self._recovery_seconds:
            self._opened_at.pop(provider, None)
            self._failures[provider] = 0
            logger.info("Circuit breaker HALF-OPEN for provider=%s", provider)
            return False
        return True

    def record_success(self, provider: str) -> None:
        self._failures[provider] = 0
        self._opened_at.pop(provider, None)

    def record_failure(self, provider: str) -> None:
        count = self._failures.get(provider, 0) + 1
        self._failures[provider] = count
        if count >= self._failure_threshold:
            self._opened_at[provider] = time.monotonic()
            logger.warning(
                "Circuit breaker OPEN for provider=%s after %d failures",
                provider,
                count,
            )


class RateLimiter:
    def __init__(self, max_per_minute: int) -> None:
        self._max_per_minute = max_per_minute
        self._timestamps: dict[str, list[float]] = {}

    def allow(self, provider: str) -> bool:
        now = time.monotonic()
        window = self._timestamps.setdefault(provider, [])
        window[:] = [t for t in window if now - t < 60]
        if len(window) >= self._max_per_minute:
            return False
        window.append(now)
        return True


async def backoff_sleep(attempt: int, base: float, max_delay: float) -> None:
    delay = min(base * (2 ** attempt), max_delay)
    jitter = random.uniform(0, delay * 0.1)
    await asyncio.sleep(delay + jitter)
