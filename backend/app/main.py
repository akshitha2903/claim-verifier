from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
import logging
import sys

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.core.config import get_settings
from app.database import dispose_engine, init_db
from app.llm_gateway.deps import close_gateway, get_redis, init_gateway
from app.observability import flush_langfuse, init_langfuse
from app.rag.deps import close_qdrant_client
from app.routes_endpoints.gateway import router as gateway_router
from app.routes_endpoints.health import router as health_router
from app.routes_endpoints.rag import router as rag_router
from app.routes_endpoints.verify import router as verify_router


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    settings = get_settings()

    # Configure logging once at startup
    logging.basicConfig(
        level=getattr(logging, settings.log_level.upper(), logging.INFO),
        format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%H:%M:%S",
        stream=sys.stdout,
        force=True,
    )
    # Quiet down noisy third-party loggers
    for noisy in ("httpx", "httpcore", "openai", "anthropic", "watchfiles"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    await init_db()
    redis = await get_redis()
    init_gateway(settings, redis)
    init_langfuse(settings)
    yield
    await close_gateway()
    await flush_langfuse()
    await close_qdrant_client()
    await dispose_engine()


app = FastAPI(title="Claim Verifier", version="0.1.0", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
app.include_router(health_router)
app.include_router(gateway_router)
app.include_router(rag_router)
app.include_router(verify_router)
