from redis.asyncio import Redis

from app.core.config import Settings, get_settings
from app.llm_gateway.client import Gateway

_redis: Redis | None = None
_gateway: Gateway | None = None


def init_gateway(settings: Settings, redis: Redis) -> Gateway:
    global _gateway
    _gateway = Gateway(settings, redis)
    return _gateway


def get_gateway() -> Gateway:
    if _gateway is None:
        settings = get_settings()
        redis = Redis(
            host=settings.redis_host,
            port=settings.redis_port,
            password=settings.redis_password or None,
            ssl=settings.redis_tls,
            decode_responses=True,
        )
        return init_gateway(settings, redis)
    return _gateway


async def get_redis() -> Redis:
    global _redis
    if _redis is None:
        settings = get_settings()
        _redis = Redis(
            host=settings.redis_host,
            port=settings.redis_port,
            password=settings.redis_password or None,
            ssl=settings.redis_tls,
            decode_responses=True,
        )
    return _redis


async def close_gateway() -> None:
    global _redis, _gateway
    if _redis is not None:
        await _redis.aclose()
        _redis = None
    _gateway = None
