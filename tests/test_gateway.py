from unittest.mock import AsyncMock, patch

import httpx
import pytest
from app.core.config import Settings
from app.llm_gateway.client import Gateway
from app.llm_gateway.metrics import estimate_cost
from app.llm_gateway.routing import TaskType, get_route
from app.llm_gateway.schemas import Message

TEST_SETTINGS = Settings(
    groq_api_key="test-groq",
    google_api_key="test-google",
    decompose_provider="groq",
    decompose_model="openai/gpt-oss-120b",
    verify_provider="gemini",
    verify_model="gemini-2.5-flash",
    adjudicate_provider="gemini",
    adjudicate_model="gemini-2.5-flash",
    gateway_failover_enabled=False,
)


def test_get_route_decompose_uses_groq() -> None:
    plan = get_route(TaskType.DECOMPOSE, TEST_SETTINGS)
    assert plan.primary.provider == "groq"
    assert plan.primary.model == "openai/gpt-oss-120b"
    assert plan.secondary is None


def test_estimate_cost_positive() -> None:
    cost = estimate_cost("groq", "openai/gpt-oss-120b", 1000, 500)
    assert cost > 0


@pytest.mark.asyncio
async def test_gateway_complete_with_mocked_providers() -> None:
    from redis.asyncio import Redis

    redis = AsyncMock(spec=Redis)
    redis.get = AsyncMock(return_value=None)
    redis.set = AsyncMock()
    redis.lrange = AsyncMock(return_value=[])
    redis.lpush = AsyncMock()
    redis.ltrim = AsyncMock()

    gateway = Gateway(TEST_SETTINGS, redis)

    groq_response = httpx.Response(
        200,
        json={
            "choices": [{"message": {"content": "hello"}}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 5},
        },
    )
    embed_response = httpx.Response(
        200,
        json={"embedding": {"values": [1.0, 0.0, 0.0]}},
    )

    async def mock_post(url, **kwargs):
        if "embedContent" in url:
            return embed_response
        return groq_response

    with patch("httpx.AsyncClient.post", new=AsyncMock(side_effect=mock_post)):
        result = await gateway.complete(
            [Message(role="user", content="test claim")],
            TaskType.DECOMPOSE,
        )

    assert result.content == "hello"
    assert result.provider == "groq"
    assert result.model == "openai/gpt-oss-120b"
    assert result.cache_hit is False


@pytest.mark.asyncio
async def test_gateway_metrics_endpoint_with_mock() -> None:
    from redis.asyncio import Redis

    redis = AsyncMock(spec=Redis)
    redis.get = AsyncMock(return_value=None)
    redis.set = AsyncMock()
    redis.lrange = AsyncMock(return_value=[])
    redis.lpush = AsyncMock()
    redis.ltrim = AsyncMock()

    gateway = Gateway(TEST_SETTINGS, redis)
    groq_response = httpx.Response(
        200,
        json={
            "choices": [{"message": {"content": "ok"}}],
            "usage": {"prompt_tokens": 1, "completion_tokens": 1},
        },
    )
    embed_response = httpx.Response(200, json={"embedding": {"values": [1.0, 0.0]}})

    async def mock_post(url, **kwargs):
        if "embedContent" in url:
            return embed_response
        return groq_response

    with patch("httpx.AsyncClient.post", new=AsyncMock(side_effect=mock_post)):
        await gateway.complete([Message(role="user", content="x")], TaskType.DECOMPOSE)

    metrics = gateway.metrics.snapshot()
    assert metrics.total_requests == 1
    assert metrics.cache_misses == 1


def test_gateway_metrics_route(client) -> None:
    response = client.get("/gateway/metrics")
    assert response.status_code == 200
    data = response.json()
    assert "total_requests" in data
    assert "cache_hit_rate" in data
