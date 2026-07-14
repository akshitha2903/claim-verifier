from __future__ import annotations

import logging
import operator
import time
from contextlib import asynccontextmanager
from typing import Annotated, Any, Literal, TypedDict

from langgraph.graph import END, START, StateGraph
from langgraph.types import Send

from app.agents.adjudicator import adjudicate_claim
from app.agents.decomposer import decompose_claim
from app.agents.mcp.server import retrieve_evidence_tool
from app.agents.persistence import GateAttempt, persist_claim_run
from app.agents.retriever import _assess_evidence
from app.agents.state import new_claim
from app.agents.verifier import verify_assertion
from app.api_types.claim import (
    Assertion,
    AssertionVerdict,
    Claim,
    ClaimVerdict,
    Evidence,
    VerdictLabel,
)
from app.core.config import Settings, get_settings
from app.llm_gateway.client import Gateway
from app.llm_gateway.deps import get_gateway
from app.observability import get_langfuse_client

logger = logging.getLogger(__name__)


def _take_last(_left: Claim, right: Claim) -> Claim:
    """Reducer for the shared 'claim' field.

    Every parallel per-assertion branch carries its own copy of the same
    Claim object (copied in at fan-out time) and hands it back unchanged when
    it finishes. Without a reducer, LangGraph treats those simultaneous
    writes as a conflict ("Can receive only one value per step") once more
    than one branch completes in the same step. Since the value is always
    identical across branches, we simply keep the most recently written copy.
    """
    return right


# ---------------------------------------------------------------------------
# State definitions
# ---------------------------------------------------------------------------

class OrchestratorState(TypedDict, total=False):
    """Top-level graph state — shared across all nodes."""
    claim: Annotated[Claim, _take_last]
    assertions: list[Assertion]
    evidence: Annotated[list[Evidence], operator.add]
    gate_attempts: Annotated[list[GateAttempt], operator.add]
    assertion_verdicts: Annotated[list[AssertionVerdict], operator.add]  # fan-in reducer
    assertion_sufficiencies: Annotated[list[bool], operator.add]  # fan-in reducer
    verdict: ClaimVerdict | None


class AssertionBranchState(TypedDict, total=False):
    """Per-assertion branch state — one copy per Send."""
    claim: Claim
    assertion: Assertion
    query: str
    evidence: list[Evidence]
    attempts: int
    max_attempts: int
    sufficient: bool
    rewrite_query: str | None
    exhausted: bool
    gate_attempts: list[GateAttempt]
    assertion_verdicts: list[AssertionVerdict]
    assertion_sufficiencies: list[bool]


# ---------------------------------------------------------------------------
# Span helper
# ---------------------------------------------------------------------------

@asynccontextmanager
async def _node_span(lf: Any, name: str, input: dict):
    logger.info(">>> [%s] starting | input=%s", name, input)
    t0 = time.perf_counter()
    span = None
    try:
        if lf is not None:
            span = lf.start_as_current_observation(as_type="span", name=name, input=input)
            span.__enter__()
        yield span
    except Exception as exc:
        elapsed = (time.perf_counter() - t0) * 1000
        logger.error("<<< [%s] FAILED after %.0fms | error=%s", name, elapsed, exc)
        if span is not None:
            try:
                span.__exit__(type(exc), exc, exc.__traceback__)
            except Exception:
                pass
        raise
    else:
        elapsed = (time.perf_counter() - t0) * 1000
        logger.info("<<< [%s] done in %.0fms", name, elapsed)
        if span is not None:
            try:
                span.__exit__(None, None, None)
            except Exception:
                pass


# ---------------------------------------------------------------------------
# Orchestrator nodes (fan-out / fan-in)
# ---------------------------------------------------------------------------

async def _decompose_node(state: OrchestratorState) -> dict:
    lf = get_langfuse_client()
    claim: Claim = state["claim"]
    async with _node_span(lf, "decompose", {"claim": claim.text}):
        gateway = get_gateway()
        assertions = await decompose_claim(claim, gateway)
        logger.info("  [decompose] produced %d assertion(s):", len(assertions))
        for i, a in enumerate(assertions, 1):
            logger.info("    %d. %s", i, a.text)
        return {
            "assertions": assertions,
            "evidence": [],
            "gate_attempts": [],
            "assertion_verdicts": [],
            "assertion_sufficiencies": [],
        }


def _fan_out(state: OrchestratorState) -> list[Send]:
    """Send one branch per assertion to the retrieve node."""
    settings = get_settings()
    sends = []
    for assertion in state["assertions"]:
        branch_state = AssertionBranchState(
            claim=state["claim"],
            assertion=assertion,
            query=assertion.text,
            evidence=[],
            attempts=0,
            max_attempts=settings.rag_max_retrieval_attempts,
            sufficient=False,
            rewrite_query=None,
            exhausted=False,
            gate_attempts=[],
        )
        sends.append(Send("retrieve", branch_state))
    return sends


async def _adjudicate_node(state: OrchestratorState) -> dict:
    lf = get_langfuse_client()
    assertion_verdicts: list[AssertionVerdict] = state["assertion_verdicts"]
    assertions: list[Assertion] = state["assertions"]

    any_sufficient = any(state.get("assertion_sufficiencies", []))
    all_exhausted = all(v.confidence == 0.0 for v in assertion_verdicts)
    evidence: list[Evidence] = state.get("evidence", [])

    # A confident verdict only counts if it was actually backed by retrieved evidence.
    # Without this check, a verifier that hallucinates high confidence with zero
    # evidence (see test_verify_claim_abstains_when_all_assertions_exhausted_without_support)
    # would bypass the safety net just like a genuinely well-evidenced case would.
    any_confident_verdict = bool(evidence) and any(v.confidence >= 0.7 for v in assertion_verdicts)

    async with _node_span(lf, "adjudicate", {
        "sub_verdict_count": len(assertion_verdicts),
        "all_exhausted": all_exhausted,
        "any_sufficient": any_sufficient,
        "any_confident_verdict": any_confident_verdict,
    }):
        gateway = get_gateway()

        if not any_sufficient and not any_confident_verdict:
            logger.info("  [adjudicate] no sufficient evidence and no confident verdict → NEI")
            verdict = ClaimVerdict(
                claim_id=state["claim"].id,
                label=VerdictLabel.NEI,
                confidence=0.5,
                citations=[],
                sub_verdicts=assertion_verdicts,
            )
        else:
            verdict = await adjudicate_claim(
                state["claim"], assertions, evidence, assertion_verdicts, gateway,
            )

        logger.info(
            "  [adjudicate] FINAL verdict: label=%s confidence=%.2f citations=%d",
            verdict.label.value, verdict.confidence, len(verdict.citations),
        )
        return {"verdict": verdict}


# ---------------------------------------------------------------------------
# Per-assertion branch nodes (one parallel copy per assertion)
# ---------------------------------------------------------------------------

async def _retrieve_node(state: AssertionBranchState) -> dict:
    lf = get_langfuse_client()
    assertion: Assertion = state["assertion"]
    attempts: int = state["attempts"]
    max_attempts: int = state["max_attempts"]
    query: str = state.get("rewrite_query") or state["query"]

    async with _node_span(lf, "retrieve", {"assertion": assertion.text[:60], "attempt": attempts + 1}):
        logger.info(
            "  [retrieve] assertion='%s' attempt=%d/%d query='%s'",
            assertion.text[:80], attempts + 1, max_attempts, query[:80],
        )

        tool_hits = await retrieve_evidence_tool(
            assertion_text=assertion.text,
            assertion_id=str(assertion.id),
            query=query,
            use_query_rewrite=(attempts == 0),
        )
        hits = [Evidence.model_validate(hit) for hit in tool_hits]

        existing = state.get("evidence", [])
        seen = {(e.source_id, e.snippet) for e in existing}
        new_evidence = existing.copy()
        new_hits = 0
        for hit in hits:
            key = (hit.source_id, hit.snippet)
            if key not in seen:
                new_evidence.append(hit)
                seen.add(key)
                new_hits += 1

        logger.info(
            "  [retrieve] found %d new hit(s) (total evidence=%d)",
            new_hits, len(new_evidence),
        )
        return {
            **state,
            "query": query,
            "evidence": new_evidence,
            "attempts": attempts + 1,
            "rewrite_query": None,
        }


async def _evidence_gate_node(state: AssertionBranchState) -> dict:
    lf = get_langfuse_client()
    assertion: Assertion = state["assertion"]
    attempts: int = state["attempts"]
    max_attempts: int = state["max_attempts"]
    evidence: list[Evidence] = state.get("evidence", [])

    async with _node_span(lf, "evidence_gate", {"assertion": assertion.text[:60], "evidence": len(evidence)}):
        gateway = get_gateway()
        sufficient, rewrite_query = await _assess_evidence(assertion, evidence, gateway)

        if sufficient:
            decision = "sufficient"
            exhausted = False
        elif attempts < max_attempts and rewrite_query:
            decision = "retry"
            exhausted = False
        else:
            decision = "exhausted"
            exhausted = True
            rewrite_query = None  # clear stale query on exhaust

        gate_attempt: GateAttempt = {
            "assertion_id": str(assertion.id),
            "attempt": attempts,
            "query": state.get("query", assertion.text),
            "evidence_count": len(evidence),
            "sufficient": sufficient,
            "exhausted": exhausted,
            "decision": decision,
            "rewrite_query": rewrite_query,
        }

        logger.info(
            "  [evidence_gate] assertion='%s' evidence=%d decision=%s rewrite_query=%s",
            assertion.text[:80], len(evidence), decision,
            f"'{rewrite_query[:60]}'" if rewrite_query else "None",
        )
        return {
            **state,
            "sufficient": sufficient,
            "exhausted": exhausted,
            "rewrite_query": rewrite_query,
            "gate_attempts": [*state.get("gate_attempts", []), gate_attempt],
        }


def _gate_router(state: AssertionBranchState) -> Literal["retrieve", "verify_assertion"]:
    if state.get("sufficient") or state.get("exhausted"):
        logger.info("  [gate_router] → verify_assertion")
        return "verify_assertion"
    logger.info("  [gate_router] → retrieve (retry with rewritten query)")
    return "retrieve"


async def _verify_assertion_node(state: AssertionBranchState) -> dict:
    """Runs dual-model verification for a single assertion and returns its verdict
    as a single-element list so the orchestrator's reducer can accumulate them."""
    lf = get_langfuse_client()
    assertion: Assertion = state["assertion"]
    evidence: list[Evidence] = state.get("evidence", [])

    async with _node_span(lf, "verify", {"assertion": assertion.text[:60], "evidence": len(evidence)}):
        gateway = get_gateway()
        logger.info(
            "  [verify] assertion='%s' with %d evidence piece(s)",
            assertion.text[:80], len(evidence),
        )
        verdict = await verify_assertion(assertion, evidence, gateway)
        logger.info(
            "  [verify] label=%s confidence=%.2f model=%s",
            verdict.label.value, verdict.confidence, verdict.model,
        )
        # Return a list so the Annotated reducer on assertion_verdicts can concat
        return {
            "evidence": evidence,
            "gate_attempts": state.get("gate_attempts", []),
            "assertion_verdicts": [verdict],
            "assertion_sufficiencies": [state.get("sufficient", False)],
        }


# ---------------------------------------------------------------------------
# Graph construction
# ---------------------------------------------------------------------------

def build_verify_graph():
    # --- Orchestrator subgraph ---
    orch = StateGraph(OrchestratorState)
    orch.add_node("decompose", _decompose_node)
    orch.add_node("adjudicate", _adjudicate_node)

    # --- Per-assertion branch subgraph ---
    branch = StateGraph(AssertionBranchState)
    branch.add_node("retrieve", _retrieve_node)
    branch.add_node("evidence_gate", _evidence_gate_node)
    branch.add_node("verify_assertion", _verify_assertion_node)
    branch.add_edge(START, "retrieve")
    branch.add_edge("retrieve", "evidence_gate")
    branch.add_conditional_edges(
        "evidence_gate",
        _gate_router,
        path_map={"retrieve": "retrieve", "verify_assertion": "verify_assertion"},
    )
    branch.add_edge("verify_assertion", END)
    branch_graph = branch.compile()

    # Wire orchestrator: decompose → fan-out (Send per assertion) → adjudicate
    orch.add_node("retrieve", branch_graph)   # LangGraph will run one copy per Send
    orch.add_edge(START, "decompose")
    orch.add_conditional_edges("decompose", _fan_out, path_map={"retrieve": "retrieve"})
    orch.add_edge("retrieve", "adjudicate")
    orch.add_edge("adjudicate", END)
    return orch.compile()


_VERIFY_GRAPH = build_verify_graph()


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------

async def verify_claim(
    claim_text: str,
    settings: Settings | None = None,
    gateway: Gateway | None = None,
) -> ClaimVerdict:
    _ = settings, gateway
    lf = get_langfuse_client()
    logger.info("=" * 60)
    logger.info("VERIFY CLAIM: '%s'", claim_text)
    logger.info("=" * 60)
    t0 = time.perf_counter()

    initial_state: OrchestratorState = {
        "claim": new_claim(claim_text),
        "assertions": [],
        "evidence": [],
        "gate_attempts": [],
        "assertion_verdicts": [],
        "assertion_sufficiencies": [],
        "verdict": None,
    }

    if lf is not None:
        with lf.start_as_current_observation(
            as_type="span",
            name="verify_claim",
            input={"claim": claim_text},
        ) as root_span:
            final_state = await _VERIFY_GRAPH.ainvoke(initial_state)
            verdict = final_state.get("verdict")
            if verdict is None:
                raise RuntimeError("Verification graph did not produce a verdict")
            await persist_claim_run(
                final_state["claim"],
                final_state.get("assertions", []),
                final_state.get("evidence", []),
                final_state.get("gate_attempts", []),
                final_state.get("assertion_verdicts", []),
                verdict,
            )
            root_span.update(output={"label": verdict.label.value, "confidence": verdict.confidence})
    else:
        final_state = await _VERIFY_GRAPH.ainvoke(initial_state)
        verdict = final_state.get("verdict")
        if verdict is None:
            raise RuntimeError("Verification graph did not produce a verdict")
        await persist_claim_run(
            final_state["claim"],
            final_state.get("assertions", []),
            final_state.get("evidence", []),
            final_state.get("gate_attempts", []),
            final_state.get("assertion_verdicts", []),
            verdict,
        )

    elapsed = (time.perf_counter() - t0) * 1000
    logger.info("=" * 60)
    logger.info("DONE in %.0fms | label=%s confidence=%.2f", elapsed, verdict.label.value, verdict.confidence)
    logger.info("=" * 60)
    return verdict
