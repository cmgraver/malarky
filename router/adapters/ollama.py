import time
from typing import AsyncGenerator

import httpx

from adapters.base import BackendError, BaseAdapter
from config import settings
from schemas import BackendStatus, ChatRequest, ChatResponse


class OllamaAdapter(BaseAdapter):
    name = "ollama"

    def __init__(self) -> None:
        self.base_url = settings.ollama_base_url
        self.default_model = settings.ollama_default_model

    def _payload(self, request: ChatRequest, *, stream: bool) -> dict:
        payload: dict = {
            "model": request.model or self.default_model,
            "messages": [m.model_dump() for m in request.messages],
            "stream": stream,
        }
        if request.temperature is not None:
            payload["temperature"] = request.temperature
        if request.max_tokens is not None:
            payload["max_tokens"] = request.max_tokens
        return payload

    async def chat(self, request: ChatRequest) -> ChatResponse:
        async with httpx.AsyncClient() as client:
            try:
                response = await client.post(
                    f"{self.base_url}/v1/chat/completions",
                    json=self._payload(request, stream=False),
                    timeout=120.0,
                )
                response.raise_for_status()
            except httpx.HTTPStatusError as exc:
                raise BackendError("ollama", exc.response.status_code, exc.response.text) from exc
            except httpx.RequestError as exc:
                raise BackendError("ollama", 503, str(exc)) from exc

        return ChatResponse(**response.json())

    async def stream(self, request: ChatRequest) -> AsyncGenerator[str, None]:
        async with httpx.AsyncClient() as client:
            try:
                async with client.stream(
                    "POST",
                    f"{self.base_url}/v1/chat/completions",
                    json=self._payload(request, stream=True),
                    timeout=120.0,
                ) as response:
                    response.raise_for_status()
                    async for line in response.aiter_lines():
                        if line.startswith("data: "):
                            yield line + "\n\n"
            except httpx.HTTPStatusError as exc:
                raise BackendError("ollama", exc.response.status_code, str(exc)) from exc
            except httpx.RequestError as exc:
                raise BackendError("ollama", 503, str(exc)) from exc

    async def health_check(self) -> BackendStatus:
        start = time.monotonic()
        async with httpx.AsyncClient() as client:
            try:
                response = await client.get(f"{self.base_url}/api/tags", timeout=5.0)
                response.raise_for_status()
                return BackendStatus(
                    name="ollama",
                    status="ok",
                    latency_ms=round((time.monotonic() - start) * 1000, 1),
                )
            except Exception as exc:
                return BackendStatus(name="ollama", status="error", detail=str(exc))
