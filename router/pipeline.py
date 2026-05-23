"""
Post-processing pipeline.

Text path:  post_process_stream / post_process_response — transparent passthrough.
Voice path: speak_pipeline — accumulates LLM SSE stream into sentences, synthesizes
            each sentence via the TTS service, and yields WAV bytes back to the caller.
            This is the core latency optimization: the client hears the first sentence
            while the LLM is still generating subsequent ones.
"""
import io
import json
import logging
import re
import wave
from typing import AsyncGenerator, Optional

import httpx

logger = logging.getLogger(__name__)

_SENTENCE_END = re.compile(r"(?<=[.!?])\s+")


async def post_process_stream(
    chunks: AsyncGenerator[str, None],
) -> AsyncGenerator[str, None]:
    async for chunk in chunks:
        yield chunk


async def post_process_response(response: dict) -> dict:
    return response


async def speak_pipeline(
    chunks: AsyncGenerator[str, None],
    tts_client: httpx.AsyncClient,
    tts_url: str,
    voice: str,
    speed: float,
) -> AsyncGenerator[bytes, None]:
    """
    Consume an LLM SSE stream, synthesize each complete sentence via TTS,
    and yield raw PCM bytes (int16, mono, 24 kHz) as they become available.
    """
    buffer = ""

    async for sse_chunk in chunks:
        for line in sse_chunk.splitlines():
            if not line.startswith("data: "):
                continue
            payload = line[6:].strip()
            if payload == "[DONE]":
                break
            try:
                data = json.loads(payload)
                delta = data["choices"][0]["delta"].get("content") or ""
            except (json.JSONDecodeError, KeyError, IndexError):
                continue
            if not delta:
                continue

            buffer += delta

            # Drain completed sentences from the front of the buffer.
            while True:
                m = _SENTENCE_END.search(buffer)
                if not m:
                    break
                sentence = buffer[: m.start() + 1].strip()
                buffer = buffer[m.end():]
                if sentence:
                    pcm = await _tts_to_pcm(tts_client, tts_url, sentence, voice, speed)
                    if pcm:
                        yield pcm

    # Flush whatever remains after the LLM stream closes.
    tail = buffer.strip()
    if tail:
        pcm = await _tts_to_pcm(tts_client, tts_url, tail, voice, speed)
        if pcm:
            yield pcm


async def _tts_to_pcm(
    client: httpx.AsyncClient,
    tts_url: str,
    text: str,
    voice: str,
    speed: float,
) -> Optional[bytes]:
    """POST text to TTS /v1/tts, decode the returned WAV to raw PCM bytes."""
    try:
        response = await client.post(
            f"{tts_url}/v1/tts",
            json={"text": text, "voice": voice, "speed": speed, "output_format": "wav"},
        )
        response.raise_for_status()
        return _wav_to_pcm(response.content)
    except Exception as exc:
        logger.error("TTS synthesis failed for %r: %s", text[:80], exc)
        return None


def _wav_to_pcm(wav_bytes: bytes) -> bytes:
    """Strip the WAV header and return raw signed-16-bit PCM frames."""
    with wave.open(io.BytesIO(wav_bytes)) as wf:
        return wf.readframes(wf.getnframes())
