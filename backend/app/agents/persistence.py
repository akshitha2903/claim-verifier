from __future__ import annotations

from typing import TypedDict
from uuid import UUID

from app.api_types.claim import Assertion, AssertionVerdict, Claim, ClaimVerdict, Evidence
from app.database import get_sessionmaker
from app.postgres_models.verification import (
    AssertionVerdictRecord,
    ClaimAssertionRecord,
    ClaimEvidenceRecord,
    ClaimRun,
    GateAttemptRecord,
)


class GateAttempt(TypedDict):
    assertion_id: str
    attempt: int
    query: str
    evidence_count: int
    sufficient: bool
    exhausted: bool
    decision: str
    rewrite_query: str | None


async def persist_claim_run(
    claim: Claim,
    assertions: list[Assertion],
    evidence: list[Evidence],
    gate_attempts: list[GateAttempt],
    assertion_verdicts: list[AssertionVerdict],
    verdict: ClaimVerdict,
) -> None:
    sessionmaker = get_sessionmaker()
    async with sessionmaker() as session:
        async with session.begin():
            run = ClaimRun(
                claim_id=claim.id,
                claim_text=claim.text,
                final_label=verdict.label.value,
                final_confidence=verdict.confidence,
                citations=[citation.model_dump(mode="json") for citation in verdict.citations],
            )
            session.add(run)
            await session.flush()

            session.add_all(
                ClaimAssertionRecord(
                    id=assertion.id,
                    run_id=run.id,
                    text=assertion.text,
                    position=index,
                )
                for index, assertion in enumerate(assertions)
            )
            session.add_all(
                ClaimEvidenceRecord(
                    run_id=run.id,
                    assertion_id=item.assertion_id,
                    source_id=item.source_id,
                    snippet=item.snippet,
                    score=item.score,
                )
                for item in evidence
            )
            session.add_all(
                AssertionVerdictRecord(
                    run_id=run.id,
                    assertion_id=item.assertion_id,
                    label=item.label.value,
                    confidence=item.confidence,
                    model=item.model,
                    reasoning=item.reasoning,
                )
                for item in assertion_verdicts
            )
            session.add_all(
                GateAttemptRecord(
                    run_id=run.id,
                    assertion_id=UUID(attempt["assertion_id"]),
                    attempt=attempt["attempt"],
                    query=attempt["query"],
                    evidence_count=attempt["evidence_count"],
                    sufficient=attempt["sufficient"],
                    exhausted=attempt["exhausted"],
                    decision=attempt["decision"],
                    rewrite_query=attempt["rewrite_query"],
                )
                for attempt in gate_attempts
            )
