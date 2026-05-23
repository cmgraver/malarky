from abc import ABC, abstractmethod
from typing import AsyncGenerator

from schemas import BackendStatus, ChatRequest, ChatResponse


class BackendError(Exception):
    def __init__(self, backend: str, status_code: int, detail: str) -> None:
        self.backend = backend
        self.status_code = status_code
        self.detail = detail
        super().__init__(detail)


class BaseAdapter(ABC):
    name: str

    @abstractmethod
    async def chat(self, request: ChatRequest) -> ChatResponse:
        """Send a non-streaming chat request and return a normalized response."""
        ...

    @abstractmethod
    async def stream(self, request: ChatRequest) -> AsyncGenerator[str, None]:
        """Send a streaming chat request, yielding raw OpenAI-format SSE lines."""
        ...

    @abstractmethod
    async def health_check(self) -> BackendStatus:
        """Return the reachability status of this backend."""
        ...
