import logging

import httpx

from app.llm_gateway.providers.base import ProviderAdapter, ProviderResult
from app.llm_gateway.schemas import Message, TaskType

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

    async def complete(self, messages: list[Message], model: str, task_type: TaskType | None = None) -> ProviderResult:
        _JSON_TASKS = {TaskType.DECOMPOSE, TaskType.VERIFY, TaskType.ADJUDICATE, TaskType.GATE}
        payload = {
            "model": model,
            "messages": [{"role": m.role, "content": m.content} for m in messages],
            "temperature": self._temperature,
            "top_p": self._top_p,
            "max_completion_tokens": self._max_completion_tokens,
        }
        if task_type in _JSON_TASKS:
            payload["response_format"] = {"type": "json_object"}
        # Some Groq models reject reasoning_effort even though the field is accepted
        # by the API schema. Only send it for models that are known to support it.
        if self._reasoning_effort and model.lower().startswith("openai/gpt-oss"):
            payload["reasoning_effort"] = self._reasoning_effort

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
                    body = response.json()
                    if isinstance(body, dict):
                        error = body.get("error")
                        if isinstance(error, dict):
                            detail = error.get("message", detail)
                        elif isinstance(error, str):
                            detail = error
                except Exception:
                    pass
                logger.error("Groq API error %s: %s", response.status_code, detail)
                raise httpx.HTTPStatusError(
                    f"Groq request failed ({response.status_code}): {detail}",
                    request=response.request,
                    response=response,
                )
            try:
                data = response.json()
            except Exception as exc:
                raise ValueError(f"Groq returned invalid JSON: {response.text}") from exc

            if not isinstance(data, dict):
                raise ValueError(f"Groq returned an unexpected payload: {response.text}")

        choice = data.get("choices", [])
        if not choice:
            raise ValueError(f"Groq returned no choices: {response.text}")

        message = choice[0].get("message", {}) if isinstance(choice[0], dict) else {}
        content = message.get("content", "") if isinstance(message, dict) else ""
        usage = data.get("usage") or {}
        return ProviderResult(
            content=content,
            input_tokens=usage.get("prompt_tokens", 0) if isinstance(usage, dict) else 0,
            output_tokens=usage.get("completion_tokens", 0) if isinstance(usage, dict) else 0,
        )
