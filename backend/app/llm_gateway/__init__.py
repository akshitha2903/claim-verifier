from app.llm_gateway.client import Gateway
from app.llm_gateway.deps import get_gateway
from app.llm_gateway.schemas import GatewayResponse, Message, TaskType

__all__ = ["Gateway", "GatewayResponse", "Message", "TaskType", "complete", "get_gateway"]


async def complete(messages: list[Message], task_type: TaskType) -> GatewayResponse:
    return await get_gateway().complete(messages, task_type)
