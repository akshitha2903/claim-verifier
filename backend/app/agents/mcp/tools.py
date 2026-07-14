from __future__ import annotations

from uuid import UUID

from sqlalchemy.ext.asyncio import AsyncSession

from app.api_types.claim import Evidence
from app.core.config import get_settings
from app.database import get_sessionmaker
from app.llm_gateway.deps import get_gateway
from app.rag.retrieve import retrieve


async def retrieve_evidence(
    assertion_text: str,
    assertion_id: str,
    query: str | None = None,
    use_query_rewrite: bool = True,
    session: AsyncSession | None = None,
) -> list[Evidence]:
    settings = get_settings()
    gateway = get_gateway() if settings.rag_use_query_rewrite else None
    parsed_id = UUID(assertion_id)

    if session is not None:
        return await retrieve(
            assertion_text=assertion_text,
            session=session,
            settings=settings,
            gateway=gateway,
            assertion_id=parsed_id,
            query=query,
            use_query_rewrite=use_query_rewrite,
        )

    sessionmaker = get_sessionmaker()
    async with sessionmaker() as owned_session:
        return await retrieve(
            assertion_text=assertion_text,
            session=owned_session,
            settings=settings,
            gateway=gateway,
            assertion_id=parsed_id,
            query=query,
            use_query_rewrite=use_query_rewrite,
        )
