import asyncio
import json
import logging
import time
from contextlib import asynccontextmanager
from typing import Optional

import httpx
from fastapi import FastAPI, File, Query, Request, UploadFile
from fastapi.responses import JSONResponse, StreamingResponse

from adapters.base import BackendError
from config import settings
from pipeline import post_process_stream, speak_pipeline
from routing import get_all_adapters, select_backend
from schemas import ChatRequest, Message

logging.basicConfig(level=settings.log_level.upper())
logger = logging.getLogger(__name__)

# Shared httpx clients for router → STT/TTS calls, created once at startup.
_tts_client: Optional[httpx.AsyncClient] = None
_stt_client: Optional[httpx.AsyncClient] = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global _tts_client, _stt_client
    _tts_client = httpx.AsyncClient(timeout=60.0)
    _stt_client = httpx.AsyncClient(timeout=30.0)
    yield
    await _tts_client.aclose()
    await _stt_client.aclose()


app = FastAPI(title="Malarky LLM Router", version="0.1.0", lifespan=lifespan)


@app.exception_handler(BackendError)
async def handle_backend_error(request: Request, exc: BackendError) -> JSONResponse:
    logger.error("backend error [%s] %s", exc.backend, exc.detail)
    return JSONResponse(
        status_code=502,
        content={"error": {"backend": exc.backend, "message": exc.detail, "code": exc.status_code}},
    )


@app.exception_handler(ValueError)
async def handle_value_error(request: Request, exc: ValueError) -> JSONResponse:
    return JSONResponse(status_code=400, content={"error": str(exc)})


@app.get("/health")
async def health() -> dict:
    adapters = get_all_adapters()
    results = await asyncio.gather(*[a.health_check() for a in adapters.values()])
    statuses = [r.model_dump() for r in results]
    overall = "ok" if all(r.status == "ok" for r in results) else "degraded"
    return {"status": overall, "backends": statuses}


@app.post("/v1/chat/completions")
async def chat_completions(body: ChatRequest, request: Request):
    adapter, resolved_model = select_backend(request, body.model)
    body = body.model_copy(update={"model": resolved_model})

    start = time.monotonic()
    logger.info("→ [%s] model=%s stream=%s", adapter.name, resolved_model, body.stream)

    if body.stream:
        async def streamer():
            try:
                async for chunk in post_process_stream(adapter.stream(body)):
                    yield chunk
            except BackendError as exc:
                error = {"error": {"backend": exc.backend, "message": exc.detail}}
                yield f"data: {json.dumps(error)}\n\n"
            finally:
                elapsed = (time.monotonic() - start) * 1000
                logger.info("← [%s] stream done in %.0fms", adapter.name, elapsed)

        return StreamingResponse(streamer(), media_type="text/event-stream")

    response = await adapter.chat(body)
    elapsed = (time.monotonic() - start) * 1000
    tokens = response.usage.total_tokens if response.usage else "n/a"
    logger.info("← [%s] done in %.0fms tokens=%s", adapter.name, elapsed, tokens)
    return response


@app.post("/v1/chat/speak")
async def chat_speak(
    body: ChatRequest,
    request: Request,
    voice: Optional[str] = Query(default=None, description="Kokoro voice ID"),
    speed: Optional[float] = Query(default=None, description="Playback speed multiplier"),
):
    """
    LLM → TTS pipeline. Streams the LLM response through the TTS service and
    returns raw PCM audio (int16, mono, 24 kHz) via chunked transfer encoding.
    The client hears the first sentence while the LLM is still generating the rest.

    Response headers:
      X-Sample-Rate  — sample rate in Hz (always 24000 for Kokoro)
      X-Channels     — channel count (always 1)
      X-Bit-Depth    — bits per sample (always 16)
    """
    adapter, resolved_model = select_backend(request, body.model)

    resolved_voice = voice or settings.default_tts_voice
    resolved_speed = speed if speed is not None else settings.tts_speed

    # Condition the LLM for spoken output.
    conditioned = _inject_voice_prompt(body, settings.voice_system_prompt)
    conditioned = conditioned.model_copy(update={"model": resolved_model, "stream": True})

    start = time.monotonic()
    logger.info(
        "→ [speak] [%s] model=%s voice=%s", adapter.name, resolved_model, resolved_voice
    )

    async def audio_streamer():
        try:
            async for pcm_chunk in speak_pipeline(
                adapter.stream(conditioned),
                _tts_client,
                settings.tts_service_url,
                resolved_voice,
                resolved_speed,
            ):
                yield pcm_chunk
        except BackendError as exc:
            logger.error("speak backend error [%s]: %s", exc.backend, exc.detail)
        finally:
            elapsed = (time.monotonic() - start) * 1000
            logger.info("← [speak] done in %.0fms", elapsed)

    headers = {
        "X-Sample-Rate": "24000",
        "X-Channels": "1",
        "X-Bit-Depth": "16",
    }
    return StreamingResponse(audio_streamer(), media_type="application/octet-stream", headers=headers)


@app.post("/v1/chat/voice")
async def chat_voice(
    request: Request,
    audio: UploadFile = File(...),
    voice: Optional[str] = Query(default=None, description="Kokoro voice ID"),
    speed: Optional[float] = Query(default=None, description="Playback speed multiplier"),
):
    """
    Full voice pipeline in one call: audio in → PCM audio out.

    1. Transcribes audio via the STT service.
    2. Routes the transcription through the LLM backend.
    3. Synthesizes the response via TTS and streams raw PCM back.

    The transcribed text is returned in the X-Transcription response header so the
    caller can display what was heard without parsing the audio stream.

    Response headers:
      X-Transcription — transcribed text from the STT service
      X-Sample-Rate   — 24000
      X-Channels      — 1
      X-Bit-Depth     — 16
    """
    audio_bytes = await audio.read()
    if not audio_bytes:
        return JSONResponse(status_code=400, content={"error": "Empty audio file."})

    # ── STT ───────────────────────────────────────────────────────────────────
    try:
        stt_response = await _stt_client.post(
            f"{settings.stt_service_url}/v1/stt",
            files={"file": ("audio.wav", audio_bytes, audio.content_type or "audio/wav")},
        )
        stt_response.raise_for_status()
    except httpx.RequestError as exc:
        logger.error("STT service unreachable: %s", exc)
        return JSONResponse(status_code=503, content={"error": "STT service unavailable."})
    except httpx.HTTPStatusError as exc:
        logger.error("STT error %s: %s", exc.response.status_code, exc.response.text[:200])
        return JSONResponse(status_code=502, content={"error": "STT transcription failed."})

    transcription = stt_response.json().get("text", "")
    if not transcription:
        return JSONResponse(status_code=422, content={"error": "No speech detected in audio."})

    logger.info("→ [voice] transcribed: %r", transcription[:120])

    # ── LLM + TTS ─────────────────────────────────────────────────────────────
    adapter, resolved_model = select_backend(request, "")
    resolved_voice = voice or settings.default_tts_voice
    resolved_speed = speed if speed is not None else settings.tts_speed

    chat_body = ChatRequest(
        model=resolved_model,
        messages=[Message(role="user", content=transcription)],
        stream=True,
    )
    conditioned = _inject_voice_prompt(chat_body, settings.voice_system_prompt)

    start = time.monotonic()

    async def audio_streamer():
        try:
            async for pcm_chunk in speak_pipeline(
                adapter.stream(conditioned),
                _tts_client,
                settings.tts_service_url,
                resolved_voice,
                resolved_speed,
            ):
                yield pcm_chunk
        except BackendError as exc:
            logger.error("voice backend error [%s]: %s", exc.backend, exc.detail)
        finally:
            elapsed = (time.monotonic() - start) * 1000
            logger.info("← [voice] done in %.0fms", elapsed)

    headers = {
        "X-Transcription": transcription,
        "X-Sample-Rate": "24000",
        "X-Channels": "1",
        "X-Bit-Depth": "16",
    }
    return StreamingResponse(audio_streamer(), media_type="application/octet-stream", headers=headers)


def _inject_voice_prompt(body: ChatRequest, prompt: str) -> ChatRequest:
    if not prompt:
        return body
    messages = list(body.messages)
    if messages and messages[0].role == "system":
        messages[0] = messages[0].model_copy(
            update={"content": prompt + "\n\n" + messages[0].content}
        )
    else:
        messages.insert(0, Message(role="system", content=prompt))
    return body.model_copy(update={"messages": messages})
