import json
import time
import uuid
from typing import AsyncGenerator

import httpx

from adapters.base import BackendError, BaseAdapter
from config import settings
from schemas import BackendStatus, ChatRequest, ChatResponse, Choice, Message, Usage


class AnthropicAdapter(BaseAdapter):
    name = "anthropic"
    _BASE_URL = "https://api.anthropic.com"
    _API_VERSION = "2023-06-01"

    def __init__(self) -> None:
        self.api_key = settings.anthropic_api_key
        self.default_model = settings.anthropic_default_model

    def _headers(self) -> dict:
        return {
            "x-api-key": self.api_key,
            "anthropic-version": self._API_VERSION,
            "content-type": "application/json",
        }

    def _build_payload(self, request: ChatRequest, *, stream: bool) -> dict:
        system: str | None = None
        messages = []
        for msg in request.messages:
            if msg.role == "system":
                system = msg.content
            else:
                messages.append({"role": msg.role, "content": msg.content})

        payload: dict = {
            "model": request.model or self.default_model,
            "messages": messages,
            "max_tokens": request.max_tokens or 1024,
            "stream": stream,
        }
        if system:
            payload["system"] = system
        if request.temperature is not None:
            payload["temperature"] = request.temperature
        return payload

    def _normalize(self, data: dict) -> ChatResponse:
        content = data["content"][0]["text"] if data.get("content") else ""
        usage = data.get("usage") or {}
        input_tokens = usage.get("input_tokens", 0)
        output_tokens = usage.get("output_tokens", 0)
        return ChatResponse(
            id=data["id"],
            model=data["model"],
            choices=[
                Choice(
                    index=0,
                    message=Message(role="assistant", content=content),
                    finish_reason=data.get("stop_reason"),
                )
            ],
            usage=Usage(
                prompt_tokens=input_tokens,
                completion_tokens=output_tokens,
                total_tokens=input_tokens + output_tokens,
            ),
        )

    async def chat(self, request: ChatRequest) -> ChatResponse:
        async with httpx.AsyncClient() as client:
            try:
                response = await client.post(
                    f"{self._BASE_URL}/v1/messages",
                    headers=self._headers(),
                    json=self._build_payload(request, stream=False),
                    timeout=120.0,
                )
                response.raise_for_status()
            except httpx.HTTPStatusError as exc:
                raise BackendError("anthropic", exc.response.status_code, exc.response.text) from exc
            except httpx.RequestError as exc:
                raise BackendError("anthropic", 503, str(exc)) from exc

        return self._normalize(response.json())

    async def stream(self, request: ChatRequest) -> AsyncGenerator[str, None]:
        response_id = f"chatcmpl-{uuid.uuid4().hex[:8]}"
        payload = self._build_payload(request, stream=True)
        model = payload["model"]

        async with httpx.AsyncClient() as client:
            try:
                async with client.stream(
                    "POST",
                    f"{self._BASE_URL}/v1/messages",
                    headers=self._headers(),
                    json=payload,
                    timeout=120.0,
                ) as response:
                    response.raise_for_status()
                    async for line in response.aiter_lines():
                        if not line.startswith("data: "):
                            continue
                        try:
                            event = json.loads(line[6:])
                        except json.JSONDecodeError:
                            continue

                        if event.get("type") == "content_block_delta":
                            text = event.get("delta", {}).get("text", "")
                            chunk = {
                                "id": response_id,
                                "object": "chat.completion.chunk",
                                "model": model,
                                "choices": [{"index": 0, "delta": {"content": text}, "finish_reason": None}],
                            }
                            yield f"data: {json.dumps(chunk)}\n\n"

                        elif event.get("type") == "message_stop":
                            chunk = {
                                "id": response_id,
                                "object": "chat.completion.chunk",
                                "model": model,
                                "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                            }
                            yield f"data: {json.dumps(chunk)}\n\n"
                            yield "data: [DONE]\n\n"

            except httpx.HTTPStatusError as exc:
                raise BackendError("anthropic", exc.response.status_code, str(exc)) from exc
            except httpx.RequestError as exc:
                raise BackendError("anthropic", 503, str(exc)) from exc

    async def health_check(self) -> BackendStatus:
        if not self.api_key:
            return BackendStatus(name="anthropic", status="error", detail="ANTHROPIC_API_KEY is not set")
        # Verify the key is non-empty and the API is reachable with a minimal request.
        start = time.monotonic()
        async with httpx.AsyncClient() as client:
            try:
                response = await client.post(
                    f"{self._BASE_URL}/v1/messages",
                    headers=self._headers(),
                    json={
                        "model": self.default_model,
                        "messages": [{"role": "user", "content": "hi"}],
                        "max_tokens": 1,
                    },
                    timeout=10.0,
                )
                response.raise_for_status()
                return BackendStatus(
                    name="anthropic",
                    status="ok",
                    latency_ms=round((time.monotonic() - start) * 1000, 1),
                )
            except httpx.HTTPStatusError as exc:
                body = exc.response.text
                return BackendStatus(name="anthropic", status="error", detail=f"HTTP {exc.response.status_code}: {body}")
            except Exception as exc:
                return BackendStatus(name="anthropic", status="error", detail=str(exc))
