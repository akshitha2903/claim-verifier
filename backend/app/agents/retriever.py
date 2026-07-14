from __future__ import annotations

from sqlalchemy.ext.asyncio import AsyncSession

from app.agents.parsing import extract_json_object
from app.agents.prompts import EVIDENCE_GATE_SYSTEM
from app.api_types.claim import Assertion, Evidence
from app.core.config import Settings
from app.llm_gateway.client import Gateway
from app.llm_gateway.schemas import Message, TaskType
from app.rag.retrieve import retrieve


def _evidence_block(evidence: list[Evidence]) -> str:
    if not evidence:
        return "No evidence retrieved."
    lines = []
    for index, item in enumerate(evidence, start=1):
        lines.append(f"{index}. [{item.source_id}] {item.snippet} (score={item.score:.3f})")
    return "\n".join(lines)


async def _assess_evidence(
    assertion: Assertion, evidence: list[Evidence], gateway: Gateway
) -> tuple[bool, str | None]:
    response = await gateway.complete(
        [
            Message(role="system", content=EVIDENCE_GATE_SYSTEM),
            Message(
                role="user",
                content=(
                    f"Assertion: {assertion.text}\n\n"
                    f"Evidence:\n{_evidence_block(evidence)}"
                ),
            ),
        ],
        TaskType.GATE,
        cache_enabled=False,
    )
    payload = extract_json_object(response.content)
    sufficient = bool(payload.get("sufficient", False))
    rewrite_query = payload.get("rewrite_query")
    if isinstance(rewrite_query, str):
        rewrite_query = rewrite_query.strip() or None
    else:
        rewrite_query = None
    return sufficient, rewrite_query


async def retrieve_for_assertions(
    assertions: list[Assertion],
    session: AsyncSession,
    settings: Settings,
    gateway: Gateway | None,
) -> list[Evidence]:
    evidence: list[Evidence] = []
    for assertion in assertions:
        hits = await retrieve(
            assertion_text=assertion.text,
            session=session,
            settings=settings,
            gateway=gateway,
            assertion_id=assertion.id,
        )
        evidence.extend(hits)
    return evidence
