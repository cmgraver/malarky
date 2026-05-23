"""
HTTP calls to the STT and router services.
All functions return data + latency so the caller can display breakdowns.
"""
import time
from dataclasses import dataclass
from typing import AsyncIterator, Callable

import httpx


@dataclass
class STTResult:
    text: str
    language: str
    duration_seconds: float
    latency_ms: float


async def transcribe(client: httpx.AsyncClient, stt_url: str, wav_bytes: bytes) -> STTResult:
    """POST WAV bytes to the STT service and return the transcription."""
    start = time.monotonic()
    response = await client.post(
        f"{stt_url}/v1/stt",
        files={"file": ("recording.wav", wav_bytes, "audio/wav")},
    )
    response.raise_for_status()
    latency_ms = (time.monotonic() - start) * 1000
    body = response.json()
    return STTResult(
        text=body["text"],
        language=body["language"],
        duration_seconds=body["duration_seconds"],
        latency_ms=latency_ms,
    )


async def speak_stream(
    client: httpx.AsyncClient,
    router_url: str,
    text: str,
    voice: str | None,
    speed: float | None,
    on_first_chunk: Callable[[float], None] | None = None,
) -> AsyncIterator[bytes]:
    """
    POST text to /v1/chat/speak and return an async iterator of raw int16 PCM chunks.
    If on_first_chunk is provided, it is called with the time-to-first-chunk in ms
    when the first PCM bytes arrive.
    """
    messages = [{"role": "user", "content": text}]
    params = {}
    if voice:
        params["voice"] = voice
    if speed is not None:
        params["speed"] = speed

    req = client.build_request(
        "POST",
        f"{router_url}/v1/chat/speak",
        json={"model": "", "messages": messages},
        params=params,
    )
    response = await client.send(req, stream=True)
    response.raise_for_status()

    start = time.monotonic()

    async def _iter() -> AsyncIterator[bytes]:
        first = True
        try:
            async for chunk in response.aiter_bytes():
                if chunk:
                    if first and on_first_chunk is not None:
                        on_first_chunk((time.monotonic() - start) * 1000)
                        first = False
                    yield chunk
        finally:
            await response.aclose()

    return _iter()
