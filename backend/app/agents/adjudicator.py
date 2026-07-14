from __future__ import annotations

from app.agents.parsing import extract_json_object
from app.agents.prompts import ADJUDICATE_SYSTEM
from app.api_types.claim import (
    Assertion,
    AssertionVerdict,
    Citation,
    Claim,
    ClaimVerdict,
    Evidence,
    VerdictLabel,
)
from app.llm_gateway.client import Gateway
from app.llm_gateway.schemas import GatewayResponse, Message, TaskType


def _sub_verdict_block(assertions: list[Assertion], verdicts: list[AssertionVerdict]) -> str:
    by_id = {verdict.assertion_id: verdict for verdict in verdicts}
    lines = []
    for assertion in assertions:
        verdict = by_id.get(assertion.id)
        if verdict is None:
            continue
        lines.append(
            f"- {assertion.text} => {verdict.label.value} "
            f"(confidence={verdict.confidence:.2f})"
        )
    return "\n".join(lines) or "No sub-verdicts."


def _parse_label(raw: str) -> VerdictLabel:
    normalized = raw.strip().lower().replace(" ", "_")
    if normalized in {"supported", "support", "true"}:
        return VerdictLabel.SUPPORTED
    if normalized in {"refuted", "refute", "false", "contradicted"}:
        return VerdictLabel.REFUTED
    return VerdictLabel.NEI


async def adjudicate_claim(
    claim: Claim,
    assertions: list[Assertion],
    evidence: list[Evidence],
    sub_verdicts: list[AssertionVerdict],
    gateway: Gateway,
) -> ClaimVerdict:
    response = await gateway.complete(
        [
            Message(role="system", content=ADJUDICATE_SYSTEM),
            Message(
                role="user",
                content=(
                    f"Claim: {claim.text}\n\n"
                    f"Sub-verdicts:\n{_sub_verdict_block(assertions, sub_verdicts)}\n\n"
                    f"Evidence count: {len(evidence)}"
                ),
            ),
        ],
        TaskType.ADJUDICATE,
    )
    return _parse_claim_verdict(claim.id, sub_verdicts, evidence, response)


def _parse_claim_verdict(
    claim_id,
    sub_verdicts: list[AssertionVerdict],
    evidence: list[Evidence],
    response: GatewayResponse,
) -> ClaimVerdict:
    payload = extract_json_object(response.content)
    label = _parse_label(str(payload.get("label", "not_enough_info")))
    confidence = float(payload.get("confidence", 0.5))
    confidence = max(0.0, min(1.0, confidence))
    citations: list[Citation] = []
    for item in payload.get("citations", []):
        if not isinstance(item, dict):
            continue
        source_id = str(item.get("source_id", "")).strip()
        snippet = str(item.get("snippet", "")).strip()
        if source_id and snippet:
            citations.append(Citation(source_id=source_id, snippet=snippet))
    if not citations:
        citations = _citations_from_evidence(evidence)
    return ClaimVerdict(
        claim_id=claim_id,
        label=label,
        confidence=confidence,
        citations=citations,
        sub_verdicts=sub_verdicts,
    )


def _citations_from_evidence(evidence: list[Evidence], limit: int = 5) -> list[Citation]:
    seen: set[tuple[str, str]] = set()
    citations: list[Citation] = []
    for item in sorted(evidence, key=lambda entry: entry.score, reverse=True):
        key = (item.source_id, item.snippet)
        if key in seen:
            continue
        seen.add(key)
        citations.append(Citation(source_id=item.source_id, snippet=item.snippet))
        if len(citations) >= limit:
            break
    return citations
