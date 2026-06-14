import logging

import httpx

from app.gateway.providers.base import ProviderAdapter, ProviderResult
from app.gateway.schemas import Message

logger = logging.getLogger(__name__)


class GroqProvider(ProviderAdapter):
    name = "groq"

    def __init__(
        self,
        api_key: str,
        base_url: str,
        timeout: float,
        max_completion_tokens: int,
        reasoning_effort: str,
        temperature: float,
        top_p: float,
    ) -> None:
        self._api_key = api_key
        self._base_url = base_url.rstrip("/")
        self._timeout = timeout
        self._max_completion_tokens = max_completion_tokens
        self._reasoning_effort = reasoning_effort
        self._temperature = temperature
        self._top_p = top_p

    async def complete(self, messages: list[Message], model: str) -> ProviderResult:
        payload = {
            "model": model,
            "messages": [{"role": m.role, "content": m.content} for m in messages],
            "temperature": self._temperature,
            "top_p": self._top_p,
            "max_completion_tokens": self._max_completion_tokens,
            "reasoning_effort": self._reasoning_effort,
        }
        async with httpx.AsyncClient(timeout=self._timeout) as client:
            response = await client.post(
                f"{self._base_url}/chat/completions",
                headers={
                    "Authorization": f"Bearer {self._api_key}",
                    "Content-Type": "application/json",
                },
                json=payload,
            )
            if response.status_code >= 400:
                detail = response.text
                try:
                    detail = response.json().get("error", {}).get("message", detail)
                except Exception:
                    pass
                logger.error("Groq API error %s: %s", response.status_code, detail)
                raise httpx.HTTPStatusError(
                    f"Groq request failed ({response.status_code}): {detail}",
                    request=response.request,
                    response=response,
                )
            data = response.json()
        choice = data["choices"][0]["message"]["content"]
        usage = data.get("usage", {})
        return ProviderResult(
            content=choice,
            input_tokens=usage.get("prompt_tokens", 0),
            output_tokens=usage.get("completion_tokens", 0),
        )
