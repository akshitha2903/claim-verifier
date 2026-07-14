import logging

import httpx

from app.llm_gateway.providers.base import ProviderAdapter, ProviderResult
from app.llm_gateway.schemas import Message

logger = logging.getLogger(__name__)


class GeminiProvider(ProviderAdapter):
    name = "gemini"

    def __init__(self, api_key: str, base_url: str, timeout: float) -> None:
        self._api_key = api_key
        self._base_url = base_url.rstrip("/")
        self._timeout = timeout

    async def complete(self, messages: list[Message], model: str) -> ProviderResult:
        system_parts: list[str] = []
        contents: list[dict] = []
        for msg in messages:
            if msg.role == "system":
                system_parts.append(msg.content)
            else:
                role = "user" if msg.role == "user" else "model"
                contents.append({"role": role, "parts": [{"text": msg.content}]})

        if not contents:
            contents = [{"role": "user", "parts": [{"text": " "}]}]

        payload: dict = {"contents": contents}
        if system_parts:
            payload["systemInstruction"] = {"parts": [{"text": "\n".join(system_parts)}]}

        url = f"{self._base_url}/models/{model}:generateContent"
        async with httpx.AsyncClient(timeout=self._timeout) as client:
            response = await client.post(
                url,
                params={"key": self._api_key},
                json=payload,
            )
            if response.status_code >= 400:
                logger.error("Gemini API error %s: %s", response.status_code, response.text)
                raise httpx.HTTPStatusError(
                    f"Gemini request failed: {response.status_code}",
                    request=response.request,
                    response=response,
                )
            data = response.json()

        candidates = data.get("candidates", [])
        if not candidates:
            raise ValueError("Gemini returned no candidates")

        parts = candidates[0].get("content", {}).get("parts", [])
        text = parts[0].get("text", "") if parts else ""

        usage = data.get("usageMetadata", {})
        return ProviderResult(
            content=text,
            input_tokens=usage.get("promptTokenCount", 0),
            output_tokens=usage.get("candidatesTokenCount", 0),
        )
