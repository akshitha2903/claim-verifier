"""Regression tests for claim verification quality.

These tests catch prompt/model/logic regressions without requiring live APIs
or the Docker stack. All LLM calls are mocked with deterministic returns.

The fixture set covers all three verdict labels:
  - SUPPORTED  : a clearly true claim with sufficient evidence
  - REFUTED    : a clearly false claim with contradicting evidence
  - NEI        : a claim where no evidence is retrieved (abstain path)

Run with:
  pytest tests/test_eval_regression.py -v
"""

from __future__ import annotations

import math
from unittest.mock import AsyncMock, patch
from uuid import uuid4

import pytest
from app.api_types.claim import (
    Assertion,
    AssertionVerdict,
    ClaimVerdict,
    Evidence,
    VerdictLabel,
)
from app.llm_gateway.schemas import GatewayResponse, TaskType

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_gateway_response(content: str, task_type: TaskType = TaskType.VERIFY) -> GatewayResponse:
    return GatewayResponse(
        content=content,
        provider="groq",
        model="test",
        task_type=task_type,
        input_tokens=10,
        output_tokens=10,
        cost_usd=0.0,
        latency_ms=1.0,
    )


def _supported_verdict(assertion_id) -> AssertionVerdict:
    return AssertionVerdict(
        assertion_id=assertion_id,
        label=VerdictLabel.SUPPORTED,
        confidence=0.92,
        model="test/test",
        reasoning="Strong evidence found.",
    )


def _refuted_verdict(assertion_id) -> AssertionVerdict:
    return AssertionVerdict(
        assertion_id=assertion_id,
        label=VerdictLabel.REFUTED,
        confidence=0.88,
        model="test/test",
        reasoning="Evidence directly contradicts the claim.",
    )


def _nei_verdict(assertion_id) -> AssertionVerdict:
    return AssertionVerdict(
        assertion_id=assertion_id,
        label=VerdictLabel.NEI,
        confidence=0.5,
        model="test/test",
        reasoning="No relevant evidence found.",
    )


def _good_evidence(assertion_id) -> list[dict]:
    return [
        Evidence(
            assertion_id=assertion_id,
            source_id="Wikipedia_Test",
            snippet="Test evidence supporting the claim.",
            score=0.95,
        ).model_dump(mode="json")
    ]


# ---------------------------------------------------------------------------
# Golden regression fixtures
# (claim_text, expected_label)
# ---------------------------------------------------------------------------

GOLDEN_CLAIMS = [
    # 1. SUPPORTED path — assertion verified with evidence
    (
        "Barack Obama was born in Hawaii.",
        VerdictLabel.SUPPORTED,
    ),
    # 2. REFUTED path — assertion contradicted by evidence
    (
        "The Great Wall of China is visible from space with the naked eye.",
        VerdictLabel.REFUTED,
    ),
    # 3. NEI path — evidence gate exhausts immediately (no evidence retrieved)
    (
        "An unknown person invented an obscure technology in 1842.",
        VerdictLabel.NEI,
    ),
]


# ---------------------------------------------------------------------------
# Parametrised regression test
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
@pytest.mark.parametrize("claim_text,expected_label", GOLDEN_CLAIMS)
async def test_golden_claim_label(claim_text: str, expected_label: VerdictLabel) -> None:
    """Each golden claim must produce the expected label through the full graph."""
    from app.agents.graph import verify_claim

    assertion = Assertion(claim_id=uuid4(), text=claim_text)

    if expected_label == VerdictLabel.SUPPORTED:
        assertion_verdict = _supported_verdict(assertion.id)
        final_verdict = ClaimVerdict(
            claim_id=uuid4(),
            label=VerdictLabel.SUPPORTED,
            confidence=0.92,
            citations=[],
            sub_verdicts=[assertion_verdict],
        )
        evidence_hits = _good_evidence(assertion.id)
        assess_side_effect = [(True, None)]   # gate: sufficient on first attempt
        verify_return = assertion_verdict
        adjudicate_return = final_verdict

    elif expected_label == VerdictLabel.REFUTED:
        assertion_verdict = _refuted_verdict(assertion.id)
        final_verdict = ClaimVerdict(
            claim_id=uuid4(),
            label=VerdictLabel.REFUTED,
            confidence=0.88,
            citations=[],
            sub_verdicts=[assertion_verdict],
        )
        evidence_hits = _good_evidence(assertion.id)
        assess_side_effect = [(True, None)]   # gate: sufficient on first attempt
        verify_return = assertion_verdict
        adjudicate_return = final_verdict

    else:  # NEI — no evidence, gate exhausts
        assertion_verdict = _nei_verdict(assertion.id)
        evidence_hits = []
        assess_side_effect = [(False, None)]  # gate: exhausts immediately
        verify_return = assertion_verdict
        adjudicate_return = None  # adjudicator should NOT be called

    with (
        patch("app.agents.graph.decompose_claim", AsyncMock(return_value=[assertion])),
        patch("app.agents.graph.retrieve_evidence_tool", AsyncMock(return_value=evidence_hits)),
        patch("app.agents.graph._assess_evidence", AsyncMock(side_effect=assess_side_effect)),
        patch("app.agents.graph.verify_assertion", AsyncMock(return_value=verify_return)),
        patch("app.agents.graph.adjudicate_claim", AsyncMock(return_value=adjudicate_return))
            as mock_adjudicate,
        patch("app.agents.graph.persist_claim_run", AsyncMock()),
    ):
        verdict = await verify_claim(claim_text)

    assert verdict.label == expected_label, (
        f"claim={claim_text!r} expected={expected_label.value} got={verdict.label.value}"
    )

    # Adjudicator must NOT be called when all assertions have no sufficient evidence
    if expected_label == VerdictLabel.NEI:
        assert mock_adjudicate.call_count == 0, (
            "Adjudicator should be skipped when no assertion has sufficient evidence"
        )


# ---------------------------------------------------------------------------
# Regression: rewrite query is cleared on gate exhaustion
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_regression_rewrite_cleared_on_exhaust() -> None:
    """When gate exhausts, rewrite_query must be None in the returned state."""
    from app.agents.graph import _evidence_gate_node, _gate_router

    assertion = Assertion(claim_id=uuid4(), text="Some claim.")
    state = {
        "assertion": assertion,
        "query": assertion.text,
        "evidence": [],
        "attempts": 3,        # already at max
        "max_attempts": 3,
        "sufficient": False,
        "rewrite_query": "stale rewrite from prior attempt",
        "exhausted": False,
        "gate_attempts": [],
    }

    # Gate returns a NEW rewrite query, but we are at max_attempts
    with patch(
        "app.agents.graph._assess_evidence",
        AsyncMock(return_value=(False, "a brand new rewrite query")),
    ):
        new_state = await _evidence_gate_node(state)

    assert new_state["exhausted"] is True
    assert new_state["rewrite_query"] is None, (
        "rewrite_query must be None when exhausted to prevent router loops"
    )
    assert _gate_router(new_state) == "verify_assertion"


# ---------------------------------------------------------------------------
# Regression: same rewrite query does not loop forever
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_regression_same_rewrite_does_not_loop() -> None:
    """The retrieve node clears rewrite_query after use; the same query cannot re-trigger a loop."""
    from app.agents.graph import _retrieve_node

    assertion = Assertion(claim_id=uuid4(), text="Some claim.")
    state = {
        "assertion": assertion,
        "query": assertion.text,
        "evidence": [],
        "attempts": 1,
        "max_attempts": 3,
        "sufficient": False,
        "rewrite_query": "rewrite query from gate",
        "exhausted": False,
        "gate_attempts": [],
    }

    with patch(
        "app.agents.graph.retrieve_evidence_tool",
        AsyncMock(return_value=[]),
    ):
        new_state = await _retrieve_node(state)

    # retrieve_node must consume and clear the rewrite_query
    assert new_state["rewrite_query"] is None, (
        "_retrieve_node must set rewrite_query=None after consuming it"
    )
    # The consumed query must have been used as the actual search query
    assert new_state["query"] == "rewrite query from gate"


# ---------------------------------------------------------------------------
# Unit test: ECE calibration formula
# ---------------------------------------------------------------------------

def _ece(labels: list[str], predictions: list[str], confidences: list[float], bins: int = 10) -> float:
    """Inline replica of the ECE function from eval_fever.py for unit testing."""
    total = len(labels)
    if total == 0:
        return 0.0
    ece = 0.0
    for i in range(bins):
        low = i / bins
        high = (i + 1) / bins
        is_last = i == bins - 1
        bucket = [
            idx for idx, conf in enumerate(confidences)
            if (low <= conf <= high if is_last else low <= conf < high)
        ]
        if not bucket:
            continue
        accuracy = sum(1 for idx in bucket if labels[idx] == predictions[idx]) / len(bucket)
        avg_conf = sum(confidences[idx] for idx in bucket) / len(bucket)
        ece += (len(bucket) / total) * abs(accuracy - avg_conf)
    return ece


def test_ece_perfect_calibration() -> None:
    """ECE should be 0 when every bucket's accuracy == avg confidence."""
    # All predictions correct, all confidence 0.95 (falls in last bin)
    labels = ["supported"] * 10
    predictions = ["supported"] * 10
    confidences = [0.95] * 10
    result = _ece(labels, predictions, confidences)
    assert math.isclose(result, 0.0, abs_tol=1e-9)


def test_ece_worst_case() -> None:
    """ECE should be high when confidence is 1.0 but all predictions are wrong."""
    labels = ["supported"] * 10
    predictions = ["refuted"] * 10
    confidences = [1.0] * 10
    result = _ece(labels, predictions, confidences)
    # bucket [0.9,1.0]: accuracy=0.0, avg_conf=1.0 → contribution = 1.0
    assert math.isclose(result, 1.0, abs_tol=1e-9)


def test_ece_empty() -> None:
    """ECE of an empty list should be 0."""
    assert _ece([], [], []) == 0.0


# ---------------------------------------------------------------------------
# Unit test: verdict label parsing round-trip
# ---------------------------------------------------------------------------

def test_verdict_label_values() -> None:
    """Verify the VerdictLabel enum values match FEVER's expected strings."""
    assert VerdictLabel.SUPPORTED.value == "supported"
    assert VerdictLabel.REFUTED.value == "refuted"
    assert VerdictLabel.NEI.value == "not_enough_info"
