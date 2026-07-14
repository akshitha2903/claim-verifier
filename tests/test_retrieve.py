from unittest.mock import AsyncMock, MagicMock, patch
from uuid import uuid4

import pytest
from app.api_types.claim import Assertion, Evidence
from app.core.config import Settings
from app.agents.retriever import retrieve_for_assertions
from app.rag.retrieve import clear_corpus_cache, retrieve


@pytest.fixture(autouse=True)
def _clear_cache() -> None:
    clear_corpus_cache()
    yield
    clear_corpus_cache()


@pytest.mark.asyncio
async def test_retrieve_returns_evidence_with_mocked_search() -> None:
    settings = Settings(
        google_api_key="test",
        rag_use_query_rewrite=False,
        rag_top_k_sparse=2,
        rag_top_k_dense=2,
        rag_top_k_fusion=2,
        rag_top_k_rerank=1,
    )

    session = AsyncMock()
    mock_result = MagicMock()
    mock_row = MagicMock()
    mock_row.id = 1
    mock_row.source_id = "Obama"
    mock_row.title = "Barack Obama"
    mock_row.text = "Barack Obama was born in Hawaii."
    mock_result.scalars.return_value.all.return_value = [mock_row]
    session.execute = AsyncMock(return_value=mock_result)

    with (
        patch("app.rag.retrieve.embed_query", AsyncMock(return_value=[0.1, 0.2, 0.3])),
        patch("app.rag.retrieve.search_dense", AsyncMock(return_value=[(1, 0.9)])),
        patch(
            "app.rag.retrieve.rerank",
            return_value=[(1, 0.95)],
        ),
    ):
        evidence = await retrieve(
            assertion_text="Obama born Hawaii",
            session=session,
            settings=settings,
            assertion_id=uuid4(),
        )

    assert len(evidence) == 1
    assert evidence[0].source_id == "Obama"
    assert "Hawaii" in evidence[0].snippet


@pytest.mark.asyncio
async def test_retrieve_for_assertions_returns_single_pass_evidence() -> None:
    settings = Settings(
        google_api_key="test",
        rag_use_query_rewrite=True,
        rag_top_k_sparse=2,
        rag_top_k_dense=2,
        rag_top_k_fusion=2,
        rag_top_k_rerank=1,
        rag_max_retrieval_attempts=2,
    )

    session = AsyncMock()
    gateway = AsyncMock()
    assertion = Assertion(claim_id=uuid4(), text="Obama was born in Hawaii.")
    hits = [
        Evidence(
            assertion_id=assertion.id,
            source_id="Obama",
            snippet="Barack Obama was born in Hawaii.",
            score=0.95,
        )
    ]

    with patch(
        "app.agents.retriever.retrieve",
        AsyncMock(return_value=hits),
    ) as mock_retrieve:
        evidence = await retrieve_for_assertions([assertion], session, settings, gateway)

    assert len(evidence) == 1
    assert evidence[0].source_id == "Obama"
    assert evidence[0].snippet.startswith("Barack Obama")
    assert mock_retrieve.call_count == 1
