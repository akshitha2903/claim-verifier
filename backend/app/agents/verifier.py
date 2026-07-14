from __future__ import annotations

import asyncio
from uuid import UUID

from app.agents.parsing import extract_json_object
from app.agents.prompts import VERIFY_SYSTEM
from app.api_types.claim import Assertion, AssertionVerdict, Evidence, VerdictLabel
from app.core.config import get_settings
from app.llm_gateway.client import Gateway
from app.llm_gateway.routing import RouteTarget
from app.llm_gateway.schemas import GatewayResponse, Message, TaskType


def _evidence_block(evidence: list[Evidence]) -> str:
    if not evidence:
        return "No evidence retrieved."
    lines = []
    for index, item in enumerate(evidence, start=1):
        lines.append(f"{index}. [{item.source_id}] {item.snippet} (score={item.score:.3f})")
    return "\n".join(lines)


def _parse_label(raw: str) -> VerdictLabel:
    normalized = raw.strip().lower().replace(" ", "_")
    if normalized in {"supported", "support", "true"}:
        return VerdictLabel.SUPPORTED
    if normalized in {"refuted", "refute", "false", "contradicted"}:
        return VerdictLabel.REFUTED
    return VerdictLabel.NEI


async def verify_assertion(
    assertion: Assertion,
    evidence: list[Evidence],
    gateway: Gateway,
) -> AssertionVerdict:
    settings = get_settings()
    messages = [
        Message(role="system", content=VERIFY_SYSTEM),
        Message(
            role="user",
            content=f"Assertion: {assertion.text}\n\nEvidence:\n{_evidence_block(evidence)}",
        ),
    ]
    primary_route = RouteTarget(provider=settings.verify_provider, model=settings.verify_model)

    secondary_provider = settings.verify_secondary_provider.strip()
    secondary_model = settings.verify_secondary_model.strip()
    if secondary_provider and secondary_model:
        secondary_route = RouteTarget(provider=secondary_provider, model=secondary_model)
        responses = await asyncio.gather(
            gateway.complete(
                messages,
                TaskType.VERIFY,
                cache_enabled=False,
                route_override=primary_route,
            ),
            gateway.complete(
                messages,
                TaskType.VERIFY,
                cache_enabled=False,
                route_override=secondary_route,
            ),
            return_exceptions=True,
        )
        parsed_verdicts = [
            _parse_verdict_response(assertion.id, response)
            for response in responses
            if not isinstance(response, Exception)
        ]
        if parsed_verdicts:
            return _merge_verdicts(assertion.id, parsed_verdicts)

    response = await gateway.complete(
        messages,
        TaskType.VERIFY,
        cache_enabled=False,
        route_override=primary_route,
    )
    return _parse_verdict_response(assertion.id, response)


def _merge_verdicts(assertion_id: UUID, verdicts: list[AssertionVerdict]) -> AssertionVerdict:
    if not verdicts:
        return AssertionVerdict(
            assertion_id=assertion_id,
            label=VerdictLabel.NEI,
            confidence=0.5,
            model="dual-model",
            reasoning="No verification response available.",
        )
    if len(verdicts) == 1:
        return verdicts[0]

    combined_model = " + ".join(
        dict.fromkeys(verdict.model for verdict in verdicts)
    )

    if len({verdict.label for verdict in verdicts}) == 1:
        label = verdicts[0].label
        confidence = min(1.0, sum(verdict.confidence for verdict in verdicts) / len(verdicts))
        reasoning = " | ".join(verdict.reasoning for verdict in verdicts)
        return AssertionVerdict(
            assertion_id=assertion_id,
            label=label,
            confidence=confidence,
            model=combined_model,
            reasoning=reasoning,
        )

    non_nei = [verdict for verdict in verdicts if verdict.label != VerdictLabel.NEI]
    if non_nei:
        preferred = max(non_nei, key=lambda item: (item.confidence, item.label != VerdictLabel.NEI))
        reasoning = " | ".join(verdict.reasoning for verdict in verdicts)
        return AssertionVerdict(
            assertion_id=assertion_id,
            label=preferred.label,
            confidence=min(1.0, preferred.confidence),
            model=combined_model,
            reasoning=reasoning,
        )

    preferred = max(verdicts, key=lambda item: item.confidence)
    return AssertionVerdict(
        assertion_id=assertion_id,
        label=preferred.label,
        confidence=preferred.confidence,
        model=combined_model,
        reasoning=" | ".join(verdict.reasoning for verdict in verdicts),
    )


def _parse_verdict_response(assertion_id: UUID, response: GatewayResponse) -> AssertionVerdict:
    payload = extract_json_object(response.content)
    label = _parse_label(str(payload.get("label", "not_enough_info")))
    confidence = float(payload.get("confidence", 0.5))
    confidence = max(0.0, min(1.0, confidence))
    reasoning = str(payload.get("reasoning", "")).strip() or "No reasoning provided."
    return AssertionVerdict(
        assertion_id=assertion_id,
        label=label,
        confidence=confidence,
        model=f"{response.provider}/{response.model}",
        reasoning=reasoning,
    )


async def verify_assertions(
    assertions: list[Assertion],
    evidence: list[Evidence],
    gateway: Gateway,
) -> list[AssertionVerdict]:
    return await asyncio.gather(
        *(
            verify_assertion(
                assertion,
                [item for item in evidence if item.assertion_id == assertion.id],
                gateway,
            )
            for assertion in assertions
        )
    )
