from app.rag.sparse import BM25Retriever, ChunkRecord


def test_bm25_search_returns_keyword_match() -> None:
    chunks = [
        ChunkRecord(chunk_id=1, source_id="a", title="A", text="Obama born Hawaii"),
        ChunkRecord(chunk_id=2, source_id="b", title="B", text="Basketball is fun"),
    ]
    retriever = BM25Retriever(chunks)
    hits = retriever.search("Obama Hawaii", top_k=1)
    assert hits[0][0] == 1
