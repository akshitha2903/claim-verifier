from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI

from app.core.config import get_settings
from app.core.database import dispose_engine
from app.gateway.deps import close_gateway, get_redis, init_gateway
from app.routes.gateway import router as gateway_router
from app.routes.health import router as health_router


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    settings = get_settings()
    redis = await get_redis()
    init_gateway(settings, redis)
    yield
    await close_gateway()
    await dispose_engine()


app = FastAPI(title="Claim Verifier", version="0.1.0", lifespan=lifespan)
app.include_router(health_router)
app.include_router(gateway_router)
