from __future__ import annotations

from app.agents.parsing import extract_json_object
from app.agents.prompts import DECOMPOSE_SYSTEM
from app.api_types.claim import Assertion, Claim
from app.llm_gateway.client import Gateway
from app.llm_gateway.schemas import Message, TaskType


async def decompose_claim(claim: Claim, gateway: Gateway) -> list[Assertion]:
    response = await gateway.complete(
        [
            Message(role="system", content=DECOMPOSE_SYSTEM),
            Message(role="user", content=claim.text),
        ],
        TaskType.DECOMPOSE,
    )
    payload = extract_json_object(response.content)
    raw_assertions = payload.get("assertions", [])
    if not isinstance(raw_assertions, list) or not raw_assertions:
        return [Assertion(claim_id=claim.id, text=claim.text)]

    assertions: list[Assertion] = []
    seen: set[str] = set()
    for item in raw_assertions:
        text = str(item).strip()
        if not text or text in seen:
            continue
        seen.add(text)
        assertions.append(Assertion(claim_id=claim.id, text=text))
    return assertions or [Assertion(claim_id=claim.id, text=claim.text)]
