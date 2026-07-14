"""Evaluate retrieval recall@k against FEVER gold evidence.

Usage (after ingest, Docker stack running):
  .\\venv\\Scripts\\python scripts\\eval_retrieval.py --k 10
"""

from __future__ import annotations

import argparse
import asyncio
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BACKEND_DIR = ROOT / "backend"
if not (BACKEND_DIR / "app").exists():
    BACKEND_DIR = Path("/app")
sys.path.insert(0, str(BACKEND_DIR))

from sqlalchemy import select

from app.core.config import get_settings
from app.database import get_sessionmaker, init_db
from app.llm_gateway.deps import get_gateway
from app.postgres_models.corpus_chunk import CorpusChunk
from app.rag.fever_data import gold_evidence_keys, load_claims_subset
from app.rag.retrieve import retrieve


async def evaluate(subset_size: int, data_dir: Path, k: int, use_rewrite: bool) -> None:
    settings = get_settings()
    await init_db()
    sessionmaker = get_sessionmaker()
    gateway = get_gateway() if use_rewrite else None

    claims = load_claims_subset(subset_size, data_dir)
    eval_claims = [claim for claim in claims if gold_evidence_keys(claim)]

    async with sessionmaker() as session:
        rows = (await session.execute(select(CorpusChunk))).scalars().all()
        text_to_key = {(row.source_id, row.text): (row.source_id, row.chunk_index) for row in rows}

        hits = 0
        total = len(eval_claims)
        if total == 0:
            print("No claims with gold evidence found.")
            return

        for index, claim in enumerate(eval_claims, start=1):
            gold_keys = set(gold_evidence_keys(claim))
            effective_settings = settings.model_copy(
                update={"rag_use_query_rewrite": use_rewrite}
            )
            evidence = await retrieve(
                assertion_text=claim["claim"],
                session=session,
                settings=effective_settings,
                gateway=gateway,
            )
            retrieved_keys: set[tuple[str, int]] = set()
            for item in evidence[:k]:
                key = text_to_key.get((item.source_id, item.snippet))
                if key:
                    retrieved_keys.add(key)
            if gold_keys & retrieved_keys:
                hits += 1
            if index % 25 == 0:
                print(f"Evaluated {index}/{total} claims ...")

    recall = hits / total
    print(f"Claims with gold evidence: {total}")
    print(f"Recall@{k}: {recall:.3f} ({hits}/{total})")
    print(f"Chunk size: {settings.rag_chunk_size}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate FEVER retrieval recall@k")
    parser.add_argument("--subset-size", type=int, default=None)
    parser.add_argument("--data-dir", type=Path, default=None)
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--rewrite", action="store_true")
    args = parser.parse_args()

    settings = get_settings()
    subset_size = args.subset_size or settings.fever_subset_size
    data_dir = args.data_dir or (Path("/data/fever") if Path("/data").exists() else ROOT / "data" / "fever")
    asyncio.run(evaluate(subset_size, data_dir, args.k, args.rewrite))


if __name__ == "__main__":
    main()
