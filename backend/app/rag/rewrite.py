from app.llm_gateway.client import Gateway
from app.llm_gateway.schemas import Message, TaskType

REWRITE_SYSTEM = (
    "Rewrite the user assertion as a short Wikipedia search query. "
    "Return only the rewritten query text."
)


async def rewrite_query(assertion: str, gateway: Gateway) -> str:
    response = await gateway.complete(
        [
            Message(role="system", content=REWRITE_SYSTEM),
            Message(role="user", content=assertion),
        ],
        TaskType.DECOMPOSE,
    )
    rewritten = response.content.strip()
    return rewritten or assertion
