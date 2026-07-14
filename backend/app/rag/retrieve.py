from __future__ import annotations

import asyncio
from uuid import UUID, uuid4

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.api_types.claim import Evidence
from app.core.config import Settings
from app.llm_gateway.client import Gateway
from app.postgres_models.corpus_chunk import CorpusChunk
from app.rag.dense import search_dense
from app.rag.deps import get_qdrant_client
from app.rag.embeddings import embed_query
from app.rag.fusion import reciprocal_rank_fusion
from app.rag.rerank import rerank
from app.rag.rewrite import rewrite_query
from app.rag.sparse import BM25Retriever, ChunkRecord

_corpus_cache: list[ChunkRecord] | None = None


async def load_chunk_records(session: AsyncSession) -> list[ChunkRecord]:
    global _corpus_cache
    if _corpus_cache is not None:
        return _corpus_cache
    result = await session.execute(select(CorpusChunk).order_by(CorpusChunk.id))
    rows = result.scalars().all()
    _corpus_cache = [
        ChunkRecord(
            chunk_id=row.id,
            source_id=row.source_id,
            title=row.title,
            text=row.text,
        )
        for row in rows
    ]
    return _corpus_cache


def clear_corpus_cache() -> None:
    global _corpus_cache
    _corpus_cache = None


async def retrieve(
    assertion_text: str,
    session: AsyncSession,
    settings: Settings,
    gateway: Gateway | None = None,
    assertion_id: UUID | None = None,
    query: str | None = None,
    use_query_rewrite: bool = True,
) -> list[Evidence]:
    assertion_id = assertion_id or uuid4()
    chunks = await load_chunk_records(session)
    if not chunks:
        return []

    chunks_by_id = {chunk.chunk_id: chunk for chunk in chunks}
    query = query or assertion_text
    if use_query_rewrite and settings.rag_use_query_rewrite and gateway is not None:
        query = await rewrite_query(query, gateway)

    bm25 = BM25Retriever(chunks)
    sparse_hits = bm25.search(query, settings.rag_top_k_sparse)

    query_vector = await embed_query(query, settings)
    qdrant = get_qdrant_client()
    dense_hits = await search_dense(
        qdrant,
        settings,
        query_vector,
        settings.rag_top_k_dense,
    )

    fused = reciprocal_rank_fusion(
        [dense_hits, sparse_hits],
        settings.rag_top_k_fusion,
    )
    candidate_ids = [chunk_id for chunk_id, _ in fused]

    loop = asyncio.get_running_loop()
    reranked = await loop.run_in_executor(
        None,
        lambda: rerank(
            query,
            chunks_by_id,
            candidate_ids,
            settings.rag_reranker_model,
            settings.rag_top_k_rerank,
        ),
    )

    evidence: list[Evidence] = []
    for chunk_id, score in reranked:
        chunk = chunks_by_id[chunk_id]
        evidence.append(
            Evidence(
                assertion_id=assertion_id,
                source_id=chunk.source_id,
                snippet=chunk.text,
                score=score,
            )
        )
    return evidence
