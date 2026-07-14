"""Evaluate RAG quality using Ragas metrics.

Runs a subset of FEVER claims through the full pipeline, collects
(assertion_text, retrieved_contexts, verdict_reasoning) per claim,
then scores with four Ragas metrics:

  - LLMContextRecall      — did retrieval surface the needed evidence?
  - ContextPrecision      — of what was retrieved, how much was relevant?
  - Faithfulness          — does the reasoning stay grounded in the context?
  - AnswerRelevancy       — is the verdict reasoning responsive to the assertion?

Usage (Docker stack + ingested corpus running):
  .\\venv\\Scripts\\python scripts\\eval_ragas.py --subset-size 20
  .\\venv\\Scripts\\python scripts\\eval_ragas.py --subset-size 50 --output results/ragas.json

Ragas uses Groq (llama-3.3-70b-versatile) as its judge LLM — same key as
the gateway, no extra credentials needed. Set GROQ_API_KEY in your shell
or .env before running.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BACKEND_DIR = ROOT / "backend"
if not (BACKEND_DIR / "app").exists():
    BACKEND_DIR = Path("/app")
sys.path.insert(0, str(BACKEND_DIR))

from app.agents.graph import verify_claim
from app.core.config import get_settings
from app.database import dispose_engine, init_db
from app.llm_gateway.deps import close_gateway
from app.rag.fever_data import load_claims_subset


# ---------------------------------------------------------------------------
# Ragas dataset builder
# ---------------------------------------------------------------------------

def _build_ragas_row(
    claim_text: str,
    assertion_texts: list[str],
    retrieved_contexts: list[str],
    verdict_reasoning: str,
) -> dict:
    """Build one row for the Ragas EvaluationDataset.

    Ragas expects:
      user_input        — the question / assertion being evaluated
      retrieved_contexts — list of retrieved snippet strings
      response          — the generated answer / reasoning
    """
    # Concatenate assertions as the composite "question"
    user_input = claim_text if not assertion_texts else " | ".join(assertion_texts)
    return {
        "user_input": user_input,
        "retrieved_contexts": retrieved_contexts,
        "response": verdict_reasoning or "No reasoning provided.",
    }


# ---------------------------------------------------------------------------
# Main evaluation
# ---------------------------------------------------------------------------

async def collect_pipeline_outputs(
    claims: list[dict],
) -> list[dict]:
    """Run each claim through verify_claim and collect RAG-relevant fields."""
    rows: list[dict] = []
    for idx, claim_rec in enumerate(claims, start=1):
        claim_text: str = claim_rec.get("claim", "")
        if not claim_text:
            continue
        try:
            verdict = await verify_claim(claim_text)
        except Exception as exc:
            print(f"  [WARN] claim {idx} failed: {exc}")
            continue

        # Flatten sub-verdict reasoning across all assertions
        assertion_texts = [sv.reasoning for sv in verdict.sub_verdicts]
        # Use citations as retrieved contexts (source_id + snippet)
        retrieved_contexts = [
            f"[{c.source_id}] {c.snippet}" for c in verdict.citations
        ]
        if not retrieved_contexts:
            # Fall back to sub-verdict reasoning blocks as context proxy
            retrieved_contexts = assertion_texts or ["No context retrieved."]

        # Combined reasoning from all sub-verdicts
        verdict_reasoning = " | ".join(
            sv.reasoning for sv in verdict.sub_verdicts if sv.reasoning
        ) or verdict.label.value

        row = _build_ragas_row(
            claim_text=claim_text,
            assertion_texts=[sv.reasoning for sv in verdict.sub_verdicts],
            retrieved_contexts=retrieved_contexts,
            verdict_reasoning=verdict_reasoning,
        )
        rows.append(row)
        print(
            f"  {idx}/{len(claims)} label={verdict.label.value} "
            f"contexts={len(retrieved_contexts)}"
        )
    return rows


def _run_ragas(rows: list[dict], groq_api_key: str, groq_model: str) -> dict:
    """Build EvaluationDataset and run all four Ragas metrics."""
    try:
        from langchain_groq import ChatGroq
        from ragas import EvaluationDataset, evaluate
        from ragas.llms import LangchainLLMWrapper
        from ragas.metrics import Faithfulness, LLMContextRecall
        from ragas.metrics.collections import AnswerRelevancy, ContextPrecision
    except ImportError as exc:
        raise SystemExit(
            f"Ragas/langchain-groq not installed. "
            f"Run: pip install 'ragas>=0.2,<0.3' langchain-groq>=0.2.0\n{exc}"
        ) from exc

    llm = ChatGroq(model=groq_model, api_key=groq_api_key)
    evaluator_llm = LangchainLLMWrapper(llm)

    dataset = EvaluationDataset.from_list(rows)
    metrics = [
        LLMContextRecall(llm=evaluator_llm),
        ContextPrecision(llm=evaluator_llm),
        Faithfulness(llm=evaluator_llm),
        AnswerRelevancy(llm=evaluator_llm),
    ]

    print("\nRunning Ragas evaluation (this makes LLM judge calls) ...")
    results = evaluate(dataset=dataset, metrics=metrics)
    return dict(results.scores.mean())  # type: ignore[attr-defined]


def _print_results(scores: dict, subset_size: int) -> None:
    print("\n=== Ragas RAG Quality Metrics ===")
    print(f"Claims evaluated: {subset_size}")
    width = max(len(k) for k in scores) + 2
    for metric, score in sorted(scores.items()):
        bar = "█" * int(score * 20)
        print(f"  {metric:<{width}} {score:.3f}  {bar}")
    print()


async def evaluate_ragas(
    subset_size: int,
    data_dir: Path,
    output: Path | None,
    groq_model: str,
) -> None:
    settings = get_settings()
    groq_api_key = settings.groq_api_key or os.environ.get("GROQ_API_KEY", "")
    if not groq_api_key:
        raise SystemExit(
            "GROQ_API_KEY is required for Ragas judge LLM. "
            "Set it in .env or as an environment variable."
        )

    await init_db()
    claims = load_claims_subset(subset_size, data_dir)
    print(f"Loaded {len(claims)} claims. Running pipeline ...")

    try:
        rows = await collect_pipeline_outputs(claims)
    finally:
        await close_gateway()
        await dispose_engine()

    if not rows:
        print("No rows collected — nothing to evaluate.")
        return

    scores = _run_ragas(rows, groq_api_key=groq_api_key, groq_model=groq_model)
    _print_results(scores, subset_size=len(rows))

    if output:
        output.parent.mkdir(parents=True, exist_ok=True)
        payload = {"subset_size": len(rows), "scores": scores}
        output.write_text(json.dumps(payload, indent=2))
        print(f"Results written to {output}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate RAG quality with Ragas metrics on a FEVER subset."
    )
    parser.add_argument(
        "--subset-size",
        type=int,
        default=None,
        help="Number of FEVER claims to evaluate (default: settings.fever_subset_size).",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=None,
        help="Path to the FEVER data directory.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional path to write JSON results (e.g. results/ragas.json).",
    )
    parser.add_argument(
        "--groq-model",
        type=str,
        default="llama-3.3-70b-versatile",
        help="Groq model to use as the Ragas judge LLM.",
    )
    args = parser.parse_args()

    settings = get_settings()
    subset_size = args.subset_size or min(50, settings.fever_subset_size)
    data_dir = args.data_dir or (
        Path("/data/fever") if Path("/data").exists() else ROOT / "data" / "fever"
    )
    asyncio.run(evaluate_ragas(subset_size, data_dir, args.output, args.groq_model))


if __name__ == "__main__":
    main()
