from unittest.mock import AsyncMock, patch
from uuid import uuid4

import pytest
from app.agents.decomposer import decompose_claim
from app.api_types.claim import (
    Assertion,
    AssertionVerdict,
    Claim,
    ClaimVerdict,
    Evidence,
    VerdictLabel,
)
from app.llm_gateway.schemas import GatewayResponse, TaskType


@pytest.mark.asyncio
async def test_decompose_claim_parses_assertions() -> None:
    claim = Claim(text="Obama was born in Hawaii and served as president.")
    gateway = AsyncMock()
    gateway.complete = AsyncMock(
        return_value=GatewayResponse(
            content='{"assertions": ["Obama was born in Hawaii.", "Obama served as president."]}',
            provider="groq",
            model="test",
            task_type=TaskType.DECOMPOSE,
            input_tokens=1,
            output_tokens=1,
            cost_usd=0.0,
            latency_ms=1.0,
        )
    )
    assertions = await decompose_claim(claim, gateway)
    assert len(assertions) == 2
    assert assertions[0].claim_id == claim.id


def test_verify_endpoint_returns_claim_verdict(client) -> None:
    from app.api_types.claim import ClaimVerdict, VerdictLabel

    mock_verdict = ClaimVerdict(
        claim_id=uuid4(),
        label=VerdictLabel.SUPPORTED,
        confidence=0.9,
        citations=[],
        sub_verdicts=[],
    )
    with patch("app.routes_endpoints.verify.verify_claim", AsyncMock(return_value=mock_verdict)):
        response = client.post("/verify", json={"text": "Obama was born in Hawaii."})
    assert response.status_code == 200
    data = response.json()
    assert data["label"] == "supported"
    assert data["confidence"] == 0.9


@pytest.mark.asyncio
async def test_verify_claim_loops_until_evidence_sufficient() -> None:
    from app.agents.graph import verify_claim

    claim_text = "Obama was born in Hawaii."
    assertion = Assertion(claim_id=uuid4(), text=claim_text)
    assertion_verdict = AssertionVerdict(
        assertion_id=assertion.id,
        label=VerdictLabel.SUPPORTED,
        confidence=0.9,
        model="test-model",
        reasoning="Evidence supports the claim.",
    )
    final_verdict = ClaimVerdict(
        claim_id=uuid4(),
        label=VerdictLabel.SUPPORTED,
        confidence=0.95,
        citations=[],
        sub_verdicts=[assertion_verdict],
    )

    retrieve_calls: list[str | None] = []

    async def retrieve_side_effect(
        *,
        assertion_text,
        assertion_id,
        query=None,
        use_query_rewrite=None,
    ) -> list[dict]:
        retrieve_calls.append(query)
        if len(retrieve_calls) == 1:
            return []
        return [
            Evidence(
                assertion_id=assertion.id,
                source_id="Obama",
                snippet="Barack Obama was born in Hawaii.",
                score=0.95,
            ).model_dump(mode="json")
        ]

    with patch("app.agents.graph.decompose_claim", AsyncMock(return_value=[assertion])), \
        patch("app.agents.graph.retrieve_evidence_tool", AsyncMock(side_effect=retrieve_side_effect)), \
        patch(
            "app.agents.graph._assess_evidence",
            AsyncMock(side_effect=[(False, "Obama Hawaii birthplace"), (True, None)]),
        ), \
        patch("app.agents.graph.verify_assertion", AsyncMock(return_value=assertion_verdict)), \
        patch("app.agents.graph.adjudicate_claim", AsyncMock(return_value=final_verdict)), \
        patch("app.agents.graph.persist_claim_run", AsyncMock()) as mock_persist:
        verdict = await verify_claim(claim_text)

    assert retrieve_calls == [claim_text, "Obama Hawaii birthplace"]
    assert mock_persist.call_count == 1

    assert verdict.label == VerdictLabel.SUPPORTED
    assert verdict.confidence == 0.95
    assert len(verdict.sub_verdicts) == 1


@pytest.mark.asyncio
async def test_evidence_gate_marks_exhausted_when_no_rewrite_query() -> None:
    from app.agents.graph import _evidence_gate_node, _gate_router

    assertion = Assertion(claim_id=uuid4(), text="Obama was born in Hawaii.")
    state = {
        "assertion": assertion,
        "query": assertion.text,
        "evidence": [],
        "attempts": 1,
        "max_attempts": 2,
        "sufficient": False,
        "rewrite_query": None,
        "exhausted": False,
    }

    with patch(
        "app.agents.graph._assess_evidence",
        AsyncMock(return_value=(False, None)),
    ):
        new_state = await _evidence_gate_node(state)

    assert new_state["exhausted"] is True
    assert new_state["rewrite_query"] is None
    assert _gate_router(new_state) == "verify_assertion"


@pytest.mark.asyncio
async def test_evidence_gate_clears_rewrite_query_when_exhausted() -> None:
    from app.agents.graph import _evidence_gate_node, _gate_router

    assertion = Assertion(claim_id=uuid4(), text="Obama was born in Hawaii.")
    state = {
        "assertion": assertion,
        "query": assertion.text,
        "evidence": [],
        "attempts": 2,
        "max_attempts": 2,
        "sufficient": False,
        "rewrite_query": "stale query",
        "exhausted": False,
        "gate_attempts": [],
    }

    with patch(
        "app.agents.graph._assess_evidence",
        AsyncMock(return_value=(False, "Obama Hawaii birthplace")),
    ):
        new_state = await _evidence_gate_node(state)

    assert new_state["exhausted"] is True
    assert new_state["rewrite_query"] is None
    assert new_state["gate_attempts"][0]["decision"] == "exhausted"
    assert _gate_router(new_state) == "verify_assertion"


@pytest.mark.asyncio
async def test_verify_claim_abstains_when_all_assertions_exhausted_without_support() -> None:
    from app.agents.graph import verify_claim

    claim_text = "Obama was born in Hawaii."
    assertion = Assertion(claim_id=uuid4(), text=claim_text)
    supported_verdict = AssertionVerdict(
        assertion_id=assertion.id,
        label=VerdictLabel.SUPPORTED,
        confidence=0.95,
        model="test-model",
        reasoning="The verifier hallucinated support.",
    )

    with patch("app.agents.graph.decompose_claim", AsyncMock(return_value=[assertion])), \
        patch("app.agents.graph.retrieve_evidence_tool", AsyncMock(return_value=[])), \
        patch("app.agents.graph._assess_evidence", AsyncMock(return_value=(False, None))), \
        patch("app.agents.graph.verify_assertion", AsyncMock(return_value=supported_verdict)), \
        patch("app.agents.graph.adjudicate_claim", AsyncMock()) as mock_adjudicate, \
        patch("app.agents.graph.persist_claim_run", AsyncMock()) as mock_persist:
        verdict = await verify_claim(claim_text)

    assert mock_adjudicate.call_count == 0
    assert mock_persist.call_count == 1
    assert verdict.label == VerdictLabel.NEI
    assert verdict.confidence == 0.5
    assert verdict.sub_verdicts == [supported_verdict]


@pytest.mark.asyncio
async def test_verify_claim_proceeds_to_verify_when_gate_exhausted() -> None:
    from app.agents.graph import verify_claim

    claim_text = "Obama was born in Hawaii."
    assertion = Assertion(claim_id=uuid4(), text=claim_text)
    assertion_verdict = AssertionVerdict(
        assertion_id=assertion.id,
        label=VerdictLabel.NEI,
        confidence=0.5,
        model="test-model",
        reasoning="No evidence available.",
    )
    final_verdict = ClaimVerdict(
        claim_id=uuid4(),
        label=VerdictLabel.NEI,
        confidence=0.5,
        citations=[],
        sub_verdicts=[assertion_verdict],
    )

    with patch("app.agents.graph.decompose_claim", AsyncMock(return_value=[assertion])), \
        patch("app.agents.graph.retrieve_evidence_tool", AsyncMock(return_value=[])), \
        patch("app.agents.graph._assess_evidence", AsyncMock(return_value=(False, None))), \
        patch("app.agents.graph.verify_assertion", AsyncMock(return_value=assertion_verdict)), \
        patch("app.agents.graph.adjudicate_claim", AsyncMock(return_value=final_verdict)), \
        patch("app.agents.graph.persist_claim_run", AsyncMock()):
        verdict = await verify_claim(claim_text)

    assert verdict.label == VerdictLabel.NEI
    assert verdict.confidence == 0.5
    assert len(verdict.sub_verdicts) == 1
