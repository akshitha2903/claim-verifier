from collections.abc import Generator
from unittest.mock import AsyncMock, patch

import pytest
from app.main import app
from fastapi.testclient import TestClient
from redis.asyncio import Redis


def _make_mock_redis() -> AsyncMock:
    redis = AsyncMock(spec=Redis)
    redis.get = AsyncMock(return_value=None)
    redis.set = AsyncMock()
    redis.lrange = AsyncMock(return_value=[])
    redis.lpush = AsyncMock()
    redis.ltrim = AsyncMock()
    redis.aclose = AsyncMock()
    return redis


@pytest.fixture
def client() -> Generator[TestClient, None, None]:
    mock_redis = _make_mock_redis()
    with patch("app.llm_gateway.deps.get_redis", AsyncMock(return_value=mock_redis)):
        with patch("app.main.init_db", AsyncMock()):
            with TestClient(app) as test_client:
                yield test_client
