from uuid import UUID

from fastapi import APIRouter
from pydantic import BaseModel, Field

from app.api_types.claim import Evidence
from app.core.config import get_settings
from app.database import get_sessionmaker
from app.llm_gateway.deps import get_gateway
from app.rag.retrieve import retrieve

router = APIRouter(prefix="/rag", tags=["rag"])


class RetrieveRequest(BaseModel):
    assertion: str = Field(min_length=1)
    assertion_id: UUID | None = None
    use_rewrite: bool | None = None


class RetrieveResponse(BaseModel):
    evidence: list[Evidence]


@router.post("/retrieve", response_model=RetrieveResponse)
async def retrieve_evidence(body: RetrieveRequest) -> RetrieveResponse:
    settings = get_settings()
    effective_settings = settings
    if body.use_rewrite is not None:
        effective_settings = settings.model_copy(update={"rag_use_query_rewrite": body.use_rewrite})

    gateway = get_gateway() if effective_settings.rag_use_query_rewrite else None
    sessionmaker = get_sessionmaker()
    async with sessionmaker() as session:
        evidence = await retrieve(
            assertion_text=body.assertion,
            session=session,
            settings=effective_settings,
            gateway=gateway,
            assertion_id=body.assertion_id,
        )
    return RetrieveResponse(evidence=evidence)
