"""Ingest FEVER Wikipedia chunks into Postgres + Qdrant.

Usage (from repo root, Docker stack running):
  set POSTGRES_HOST=localhost
  set QDRANT_HOST=localhost
  .\\venv\\Scripts\\python scripts\\ingest_fever.py

Or inside backend container:
  docker exec claimverifier-backend-1 python /app/../scripts/ingest_fever.py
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

from sqlalchemy import func, select

from app.core.config import get_settings
from app.database import get_sessionmaker, init_db
from app.postgres_models.corpus_chunk import CorpusChunk
from app.rag.chunking import chunk_sentences, parse_wiki_lines
from app.rag.dense import ensure_collection, list_indexed_chunk_ids, upsert_vectors
from app.rag.deps import get_qdrant_client
from app.rag.embeddings import embed_documents
from app.rag.fever_data import (
    collect_wiki_ids,
    ensure_wiki_pages,
    iter_wiki_pages,
    load_claims_subset,
)
from app.rag.retrieve import clear_corpus_cache


async def ingest(
    subset_size: int,
    data_dir: Path,
    embed_batch: int,
    skip_qdrant: bool,
    reembed: bool,
    collection: str | None,
    embedding_backend: str | None,
    local_embedding_model: str | None,
    qdrant_vector_size: int | None,
) -> None:
    settings = get_settings()
    if embedding_backend:
        settings.rag_embedding_backend = embedding_backend
    if collection:
        settings.qdrant_collection = collection
    elif settings.rag_embedding_backend == "local":
        settings.qdrant_collection = settings.qdrant_collection_local
    if local_embedding_model:
        settings.rag_local_embedding_model = local_embedding_model
    if qdrant_vector_size is not None:
        settings.qdrant_vector_size = qdrant_vector_size
    elif settings.rag_embedding_backend == "local":
        settings.qdrant_vector_size = settings.qdrant_vector_size_local

    await init_db()

    claims = load_claims_subset(subset_size, data_dir)
    wiki_ids = collect_wiki_ids(claims)
    print(f"Claims loaded: {len(claims)} | Wiki pages needed: {len(wiki_ids)}")

    wiki_dir = ensure_wiki_pages(data_dir)
    sessionmaker = get_sessionmaker()

    async with sessionmaker() as session:
        existing = await session.scalar(select(func.count()).select_from(CorpusChunk))
        if existing and existing > 0:
            print(f"Corpus already has {existing} chunks. Skipping Postgres insert.")
        else:
            rows: list[CorpusChunk] = []
            for page in iter_wiki_pages(wiki_dir, wiki_ids):
                sentences = parse_wiki_lines(page.get("lines", ""))
                chunks = chunk_sentences(sentences, settings.rag_chunk_size)
                for chunk_index, text in chunks:
                    rows.append(
                        CorpusChunk(
                            source_id=page["id"],
                            title=page["id"].replace("_", " "),
                            text=text,
                            chunk_index=chunk_index,
                        )
                    )
            session.add_all(rows)
            await session.commit()
            print(f"Inserted {len(rows)} chunks into Postgres.")

    clear_corpus_cache()

    if skip_qdrant:
        print("Skipping Qdrant embedding.")
        return

    qdrant = get_qdrant_client()
    await ensure_collection(qdrant, settings)

    async with sessionmaker() as session:
        result = await session.execute(select(CorpusChunk).order_by(CorpusChunk.id))
        chunks = result.scalars().all()

    indexed_ids: set[int] = set()
    if not reembed:
        indexed_ids = await list_indexed_chunk_ids(qdrant, settings)
    pending = [chunk for chunk in chunks if chunk.id not in indexed_ids]
    print(
        f"Qdrant has {len(indexed_ids)} chunks. "
        f"Embedding {len(pending)} remaining of {len(chunks)} total."
    )
    if not pending:
        count = await qdrant.count(collection_name=settings.qdrant_collection, exact=True)
        print(f"Nothing to embed. Qdrant points: {count.count}")
        return

    for start in range(0, len(pending), embed_batch):
        batch = pending[start : start + embed_batch]
        vectors = await embed_documents(
            [chunk.text for chunk in batch],
            settings,
            use_local=settings.rag_embedding_backend == "local",
            local_model=settings.rag_local_embedding_model,
        )
        payloads = [
            {
                "source_id": chunk.source_id,
                "chunk_index": chunk.chunk_index,
                "title": chunk.title,
            }
            for chunk in batch
        ]
        await upsert_vectors(
            qdrant,
            settings,
            [chunk.id for chunk in batch],
            vectors,
            payloads,
        )
        done = len(indexed_ids) + min(start + len(batch), len(pending))
        print(f"Embedded {done}/{len(chunks)} chunks")

    count = await qdrant.count(collection_name=settings.qdrant_collection, exact=True)
    print(f"Qdrant points: {count.count}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest FEVER corpus subset")
    parser.add_argument("--subset-size", type=int, default=None)
    parser.add_argument("--data-dir", type=Path, default=None)
    parser.add_argument("--embed-batch", type=int, default=100)
    parser.add_argument("--skip-qdrant", action="store_true")
    parser.add_argument("--reembed", action="store_true", help="Re-embed all chunks even if already in Qdrant")
    parser.add_argument(
        "--collection",
        type=str,
        default=None,
        help="Target Qdrant collection name (overrides default).",
    )
    parser.add_argument(
        "--embedding-backend",
        choices=["remote", "local"],
        default=None,
        help="Choose embedding backend for this ingest run.",
    )
    parser.add_argument(
        "--local-embedding-model",
        type=str,
        default=None,
        help="Local sentence-transformers model name to use when embedding locally.",
    )
    parser.add_argument(
        "--qdrant-vector-size",
        type=int,
        default=None,
        help="Vector dimensionality for the target Qdrant collection.",
    )
    args = parser.parse_args()

    settings = get_settings()
    subset_size = args.subset_size or settings.fever_subset_size
    data_dir = args.data_dir or (Path("/data/fever") if Path("/data").exists() else ROOT / "data" / "fever")
    asyncio.run(
        ingest(
            subset_size,
            data_dir,
            args.embed_batch,
            args.skip_qdrant,
            args.reembed,
            args.collection,
            args.embedding_backend,
            args.local_embedding_model,
            args.qdrant_vector_size,
        )
    )


if __name__ == "__main__":
    main()
