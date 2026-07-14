import json
import logging
import math

import httpx

logger = logging.getLogger(__name__)


async def embed_text(
    api_key: str,
    base_url: str,
    model: str,
    text: str,
    request_timeout: float,
) -> list[float]:
    model_path = model if model.startswith("models/") else f"models/{model}"
    url = f"{base_url.rstrip('/')}/{model_path}:embedContent"
    payload = {
        "model": model_path,
        "content": {"parts": [{"text": text}]},
    }
    async with httpx.AsyncClient(timeout=request_timeout) as client:
        response = await client.post(url, params={"key": api_key}, json=payload)
        if response.status_code >= 400:
            detail = response.text
            try:
                detail = response.json().get("error", {}).get("message", detail)
            except Exception:
                pass
            raise httpx.HTTPStatusError(
                f"Embedding failed ({response.status_code}): {detail}",
                request=response.request,
                response=response,
            )
        data = response.json()
    return data["embedding"]["values"]


async def embed_batch(
    api_key: str,
    base_url: str,
    model: str,
    texts: list[str],
    request_timeout: float,
) -> list[list[float]]:
    """Embed up to 100 texts in a single Gemini batchEmbedContents call."""
    model_path = model if model.startswith("models/") else f"models/{model}"
    url = f"{base_url.rstrip('/')}/{model_path}:batchEmbedContents"
    payload = {
        "requests": [
            {"model": model_path, "content": {"parts": [{"text": t}]}, "outputDimensionality": None}
            if False else
            {"model": model_path, "content": {"parts": [{"text": t}]}}
            for t in texts
        ]
    }
    async with httpx.AsyncClient(timeout=request_timeout) as client:
        response = await client.post(url, params={"key": api_key}, json=payload)
        if response.status_code >= 400:
            detail = response.text
            try:
                detail = response.json().get("error", {}).get("message", detail)
            except Exception:
                pass
            raise httpx.HTTPStatusError(
                f"Batch embedding failed ({response.status_code}): {detail}",
                request=response.request,
                response=response,
            )
        data = response.json()
    return [item["values"] for item in data["embeddings"]]


def cosine_similarity(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(x * x for x in b))
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return dot / (norm_a * norm_b)


def messages_to_text(messages: list[dict], task_type: str | None = None) -> str:
    payload: dict = {"messages": messages}
    if task_type is not None:
        payload["task_type"] = task_type
    return json.dumps(payload, sort_keys=True)
