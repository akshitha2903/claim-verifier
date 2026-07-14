from uuid import uuid4

from app.postgres_models.corpus_chunk import CorpusChunk


def test_corpus_chunk_to_evidence() -> None:
    assertion_id = uuid4()
    chunk = CorpusChunk(
        source_id="133765",
        title="Barack Obama",
        text="Barack Obama was born in Honolulu, Hawaii.",
        chunk_index=2,
    )
    evidence = chunk.to_evidence(assertion_id=assertion_id, score=0.87)

    assert evidence.assertion_id == assertion_id
    assert evidence.source_id == "133765"
    assert evidence.snippet == "Barack Obama was born in Honolulu, Hawaii."
    assert evidence.score == 0.87


def test_corpus_chunk_table_name() -> None:
    assert CorpusChunk.__tablename__ == "corpus_chunks"
