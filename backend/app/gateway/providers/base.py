from abc import ABC, abstractmethod

from app.gateway.schemas import Message


class ProviderResult:
    def __init__(
        self,
        content: str,
        input_tokens: int,
        output_tokens: int,
    ) -> None:
        self.content = content
        self.input_tokens = input_tokens
        self.output_tokens = output_tokens


class ProviderAdapter(ABC):
    name: str

    @abstractmethod
    async def complete(self, messages: list[Message], model: str) -> ProviderResult:
        ...
