import threading

from app.rag.sparse import ChunkRecord

_cross_encoder = None
_cross_encoder_lock = threading.Lock()


def _get_cross_encoder(model_name: str):
    """Load (once) and return the shared CrossEncoder model.

    Uses a manual double-checked-lock cache instead of ``lru_cache`` because
    ``rerank`` is called from multiple LangGraph branches concurrently via
    ``run_in_executor`` (one thread per assertion). ``lru_cache`` alone is not
    thread-safe for first-population: two threads can race into the factory
    at once, and a thread can observe the model mid-construction (PyTorch
    'meta tensor' state) before it has been fully moved onto a real device,
    causing ``NotImplementedError: Cannot copy out of meta tensor``. The lock
    below ensures only one thread ever constructs the model, and every other
    thread simply waits for and reuses the finished instance.
    """
    global _cross_encoder
    if _cross_encoder is None:
        with _cross_encoder_lock:
            if _cross_encoder is None:
                from sentence_transformers import CrossEncoder

                _cross_encoder = CrossEncoder(model_name)
    return _cross_encoder


def rerank(
    query: str,
    chunks_by_id: dict[int, ChunkRecord],
    candidate_ids: list[int],
    model_name: str,
    top_k: int,
) -> list[tuple[int, float]]:
    valid_ids = [chunk_id for chunk_id in candidate_ids if chunk_id in chunks_by_id]
    if not valid_ids:
        return []
    pairs = [(query, chunks_by_id[chunk_id].text) for chunk_id in valid_ids]
    model = _get_cross_encoder(model_name)
    scores = model.predict(pairs)
    ranked = sorted(
        zip(valid_ids, scores, strict=True),
        key=lambda item: float(item[1]),
        reverse=True,
    )
    return [(int(chunk_id), float(score)) for chunk_id, score in ranked[:top_k]]
