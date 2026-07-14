from __future__ import annotations

import logging
from typing import Any

from app.core.config import Settings

logger = logging.getLogger(__name__)

_lf_client: Any | None = None


def init_langfuse(settings: Settings) -> Any:
    global _lf_client
    if _lf_client is not None:
        return _lf_client

    if not settings.langfuse_secret_key or not settings.langfuse_public_key:
        logger.info("Langfuse keys not configured; observability disabled.")
        return None

    try:
        from langfuse import Langfuse
        _lf_client = Langfuse(
            public_key=settings.langfuse_public_key,
            secret_key=settings.langfuse_secret_key,
            host=settings.langfuse_base_url,
        )
        logger.info("Langfuse client initialized successfully.")
    except Exception as exc:
        logger.warning("Could not initialize Langfuse client: %s", exc)
        _lf_client = None
    return _lf_client


def get_langfuse_client() -> Any:
    global _lf_client
    if _lf_client is None:
        from app.core.config import Settings
        init_langfuse(Settings())
    return _lf_client


async def flush_langfuse() -> None:
    lf = get_langfuse_client()
    if lf is None:
        return
    try:
        lf.flush()
    except Exception:
        logger.warning("Failed to flush Langfuse client", exc_info=True)


def log_generation(
    model: str,
    provider: str,
    input_tokens: int,
    output_tokens: int,
    cost_usd: float,
    latency_ms: float,
    cache_hit: bool,
    task_type: str | None = None,
    input_messages: list[dict[str, str]] | None = None,
    output_text: str | None = None,
) -> None:
    logger.info(
        "[LLM] provider=%s model=%s input_tokens=%d output_tokens=%d cost=$%.5f latency=%.0fms cache_hit=%s",
        provider, model, input_tokens, output_tokens, cost_usd, latency_ms, cache_hit,
    )

    lf = get_langfuse_client()
    if lf is None:
        return
    try:
        with lf.start_as_current_observation(
            as_type="generation",
            name=f"{provider}:{model}",
            model=model,
            input=input_messages,
        ) as gen:
            gen.update(
                output=output_text,
                usage_details={"input": input_tokens, "output": output_tokens},
                total_cost=cost_usd,
                metadata={
                    "task_type": task_type,
                    "cache_hit": cache_hit,
                    "latency_ms": latency_ms,
                    "provider": provider,
                },
            )
    except Exception:
        # Never let observability logging break the actual request.
        logger.warning("Failed to log generation to Langfuse", exc_info=True)
