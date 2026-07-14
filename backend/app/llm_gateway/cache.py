import hashlib
import json
import logging

from redis.asyncio import Redis

from app.llm_gateway.embedding import cosine_similarity, embed_text, messages_to_text
from app.llm_gateway.schemas import GatewayResponse, Message, TaskType

logger = logging.getLogger(__name__)

CACHE_LIST_KEY = "gateway:semantic_cache"
CACHE_MAX_ENTRIES = 500
EXACT_PREFIX = "gateway:exact:"


class SemanticCache:
    def __init__(
        self,
        redis: Redis,
        google_api_key: str,
        gemini_base_url: str,
        embedding_model: str,
        threshold: float,
        request_timeout: float,
    ) -> None:
        self._redis = redis
        self._google_api_key = google_api_key
        self._gemini_base_url = gemini_base_url
        self._embedding_model = embedding_model
        self._threshold = threshold
        self._request_timeout = request_timeout

    def _cache_key_text(self, messages: list[Message], task_type: TaskType) -> str:
        return messages_to_text(
            [{"role": m.role, "content": m.content} for m in messages],
            task_type=task_type.value,
        )

    def _exact_key(self, key_text: str) -> str:
        digest = hashlib.sha256(key_text.encode()).hexdigest()
        return f"{EXACT_PREFIX}{digest}"

    def _semantic_enabled(self) -> bool:
        return bool(self._google_api_key)

    async def lookup(
        self, messages: list[Message], task_type: TaskType
    ) -> GatewayResponse | None:
        key_text = self._cache_key_text(messages, task_type)

        exact_raw = await self._redis.get(self._exact_key(key_text))
        if exact_raw:
            logger.info("Exact cache HIT for task_type=%s", task_type.value)
            response = GatewayResponse.model_validate(json.loads(exact_raw))
            response.cache_hit = True
            return response

        if not self._semantic_enabled():
            logger.debug("Semantic cache disabled (no Google API key); exact cache only")
            return None

        try:
            query_embedding = await embed_text(
                self._google_api_key,
                self._gemini_base_url,
                self._embedding_model,
                key_text,
                self._request_timeout,
            )
        except Exception:
            logger.warning("Embedding lookup failed; skipping semantic cache")
            return None

        raw_entries = await self._redis.lrange(CACHE_LIST_KEY, 0, CACHE_MAX_ENTRIES - 1)
        best_score = 0.0
        best_payload: dict | None = None

        for raw in raw_entries:
            entry = json.loads(raw)
            if entry.get("task_type") != task_type.value:
                continue
            score = cosine_similarity(query_embedding, entry["embedding"])
            if score > best_score:
                best_score = score
                best_payload = entry["response"]

        if best_payload and best_score >= self._threshold:
            logger.info(
                "Semantic cache HIT (task_type=%s, similarity=%.3f)",
                task_type.value,
                best_score,
            )
            response = GatewayResponse.model_validate(best_payload)
            response.cache_hit = True
            return response

        logger.info(
            "Cache MISS (task_type=%s, best_similarity=%.3f)",
            task_type.value,
            best_score,
        )
        return None

    async def store(
        self, messages: list[Message], task_type: TaskType, response: GatewayResponse
    ) -> None:
        key_text = self._cache_key_text(messages, task_type)
        payload = response.model_copy(update={"cache_hit": False, "failover_used": False})
        payload_json = payload.model_dump(mode="json")

        await self._redis.set(self._exact_key(key_text), json.dumps(payload_json))

        if not self._semantic_enabled():
            return

        try:
            embedding = await embed_text(
                self._google_api_key,
                self._gemini_base_url,
                self._embedding_model,
                key_text,
                self._request_timeout,
            )
        except Exception:
            logger.warning("Embedding store failed; exact cache saved, semantic skipped")
            return

        entry = {
            "task_type": task_type.value,
            "embedding": embedding,
            "response": payload_json,
        }
        await self._redis.lpush(CACHE_LIST_KEY, json.dumps(entry))
        await self._redis.ltrim(CACHE_LIST_KEY, 0, CACHE_MAX_ENTRIES - 1)
