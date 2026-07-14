from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from app.llm_gateway.deps import get_gateway
from app.llm_gateway.schemas import GatewayMetrics, GatewayResponse, Message, TaskType

router = APIRouter(prefix="/gateway", tags=["gateway"])


class CompleteRequest(BaseModel):
    messages: list[Message]
    task_type: TaskType


@router.post("/complete", response_model=GatewayResponse)
async def gateway_complete(body: CompleteRequest) -> GatewayResponse:
    try:
        return await get_gateway().complete(body.messages, body.task_type)
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@router.get("/metrics", response_model=GatewayMetrics)
async def gateway_metrics() -> GatewayMetrics:
    return get_gateway().metrics.snapshot()
