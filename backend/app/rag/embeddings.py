import asyncio
import re

import httpx

from app.core.config import Settings
from app.llm_gateway.embedding import embed_batch, embed_text

_RETRY_AFTER_RE = re.compile(r"retry in (\d+(?:\.\d+)?)s", re.I)
_LOCAL_ENCODERS: dict[str, object] = {}


def _get_local_encoder(model_name: str) -> object:
    if model_name not in _LOCAL_ENCODERS:
        from sentence_transformers import SentenceTransformer
        _LOCAL_ENCODERS[model_name] = SentenceTransformer(model_name)
    return _LOCAL_ENCODERS[model_name]


async def _embed_text_local(text: str, model_name: str) -> list[float]:
    model = _get_local_encoder(model_name)
    vector = await asyncio.to_thread(
        model.encode,
        text,
        show_progress_bar=False,
        convert_to_numpy=True,
        normalize_embeddings=True,
    )
    return vector.tolist()


async def _embed_batch_local(texts: list[str], model_name: str) -> list[list[float]]:
    model = _get_local_encoder(model_name)
    vectors = await asyncio.to_thread(
        model.encode,
        texts,
        show_progress_bar=False,
        convert_to_numpy=True,
        normalize_embeddings=True,
    )
    return [vector.tolist() for vector in vectors]

GEMINI_BATCH_SIZE = 100  # Gemini batchEmbedContents limit


async def embed_query(
    text: str,
    settings: Settings,
    max_retries: int = 8,
) -> list[float]:
    if settings.rag_embedding_backend == "local":
        return await _embed_text_local(text, settings.rag_local_embedding_model)

    last_error: httpx.HTTPStatusError | None = None
    for attempt in range(max_retries):
        try:
            return await embed_text(
                api_key=settings.google_api_key,
                base_url=settings.gemini_base_url,
                model=settings.rag_embedding_model,
                text=text,
                request_timeout=settings.gateway_timeout_seconds,
            )
        except httpx.HTTPStatusError as exc:
            if exc.response.status_code != 429:
                raise
            last_error = exc
            match = _RETRY_AFTER_RE.search(str(exc))
            delay = float(match.group(1)) + 1.0 if match else min(30.0 * (2**attempt), 300.0)
            print(f"Embedding rate limited, waiting {delay:.1f}s (attempt {attempt + 1}/{max_retries})...")
            await asyncio.sleep(delay)
    assert last_error is not None
    raise last_error


async def _embed_batch_with_retry(
    texts: list[str],
    settings: Settings,
    max_retries: int = 8,
) -> list[list[float]]:
    """Embed a batch of texts with retry on 429."""
    last_error: httpx.HTTPStatusError | None = None
    for attempt in range(max_retries):
        try:
            return await embed_batch(
                api_key=settings.google_api_key,
                base_url=settings.gemini_base_url,
                model=settings.rag_embedding_model,
                texts=texts,
                request_timeout=settings.gateway_timeout_seconds,
            )
        except httpx.HTTPStatusError as exc:
            if exc.response.status_code != 429:
                raise
            last_error = exc
            match = _RETRY_AFTER_RE.search(str(exc))
            delay = float(match.group(1)) + 1.0 if match else min(30.0 * (2**attempt), 300.0)
            print(f"Batch embedding rate limited, waiting {delay:.1f}s (attempt {attempt + 1}/{max_retries})...")
            await asyncio.sleep(delay)
    assert last_error is not None
    raise last_error


async def embed_documents(
    texts: list[str],
    settings: Settings,
    use_local: bool = False,
    local_model: str | None = None,
) -> list[list[float]]:
    """Embed all texts using the chosen backend.

    Remote Gemini uses batch calls and a free-tier delay.
    Local models use sentence-transformers for direct embedding.
    """
    if use_local or settings.rag_embedding_backend == "local":
        model_name = local_model or settings.rag_local_embedding_model
        return await _embed_batch_local(texts, model_name)

    vectors: list[list[float]] = []
    total_batches = (len(texts) + GEMINI_BATCH_SIZE - 1) // GEMINI_BATCH_SIZE
    for batch_num, start in enumerate(range(0, len(texts), GEMINI_BATCH_SIZE), start=1):
        batch = texts[start : start + GEMINI_BATCH_SIZE]
        batch_vectors = await _embed_batch_with_retry(batch, settings)
        vectors.extend(batch_vectors)
        if batch_num < total_batches:
            await asyncio.sleep(12)  # 5 RPM free-tier safe: 60s / 5 = 12s per call
    return vectors
