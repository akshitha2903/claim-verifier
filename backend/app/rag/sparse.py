from dataclasses import dataclass

from rank_bm25 import BM25Okapi


@dataclass(frozen=True)
class ChunkRecord:
    chunk_id: int
    source_id: str
    title: str
    text: str


def tokenize(text: str) -> list[str]:
    return text.lower().split()


class BM25Retriever:
    def __init__(self, chunks: list[ChunkRecord]) -> None:
        self._chunks = chunks
        corpus = [tokenize(chunk.text) for chunk in chunks]
        self._bm25 = BM25Okapi(corpus) if corpus else None

    def search(self, query: str, top_k: int) -> list[tuple[int, float]]:
        if not self._chunks or self._bm25 is None:
            return []
        scores = self._bm25.get_scores(tokenize(query))
        ranked = sorted(
            ((self._chunks[i].chunk_id, float(scores[i])) for i in range(len(scores))),
            key=lambda item: item[1],
            reverse=True,
        )
        return ranked[:top_k]
