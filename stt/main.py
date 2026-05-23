import json
import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request, UploadFile, File, HTTPException
from fastapi.responses import StreamingResponse

from config import settings
from schemas import TranscriptionResponse, ModelInfo, HealthResponse
from whisper_engine import AVAILABLE_MODELS, WhisperEngine

logging.basicConfig(level=settings.log_level.upper())
logger = logging.getLogger(__name__)

engine = WhisperEngine(
    model_size=settings.stt_model_size,
    model_dir=settings.stt_model_dir,
    device=settings.stt_device,
    compute_type=settings.stt_compute_type,
)


@asynccontextmanager
async def lifespan(app: FastAPI):
    await engine.ensure_loaded()
    yield


app = FastAPI(title="Malarky STT", version="0.1.0", lifespan=lifespan)


@app.get("/health", response_model=HealthResponse)
async def health() -> HealthResponse:
    return HealthResponse(
        status="ok",
        model_loaded=engine.is_loaded,
        model_size=settings.stt_model_size,
        device=engine.actual_device,
        compute_type=engine.actual_compute_type,
    )


@app.get("/v1/models", response_model=list[ModelInfo])
async def list_models() -> list[ModelInfo]:
    return [ModelInfo(**m) for m in AVAILABLE_MODELS]


@app.post("/v1/stt", response_model=TranscriptionResponse)
async def transcribe(file: UploadFile = File(...)) -> TranscriptionResponse:
    """
    Transcribe an audio file. Accepts WAV or WebM (requires ffmpeg in container).
    Returns the transcribed text, detected language, and audio duration.
    """
    await engine.ensure_loaded()

    content_type = file.content_type or ""
    if not (
        content_type.startswith("audio/")
        or content_type == "application/octet-stream"
        or (file.filename or "").endswith((".wav", ".webm", ".mp3", ".ogg", ".flac"))
    ):
        raise HTTPException(status_code=415, detail=f"Unsupported content type: {content_type!r}. Send audio/wav or audio/webm.")

    audio_bytes = await file.read()
    if not audio_bytes:
        raise HTTPException(status_code=400, detail="Empty audio file.")

    text, language, duration = await engine.transcribe(audio_bytes, settings.stt_language)
    return TranscriptionResponse(text=text, language=language, duration_seconds=duration)


@app.post("/v1/stt/stream")
async def transcribe_stream(request: Request) -> StreamingResponse:
    """
    Accepts a chunked audio stream and returns the transcription as a single
    newline-delimited JSON record when the stream closes.

    Limitation: faster-whisper is a batch transcription engine — it cannot produce
    partial results mid-stream. Audio is buffered in memory and transcribed in full
    once the request body is complete. For push-to-talk workflows, prefer POST /v1/stt
    with the complete recording; this endpoint exists for streaming-upload clients
    that want to pipeline audio transfer with server-side buffering.
    """
    await engine.ensure_loaded()

    chunks = []
    async for chunk in request.stream():
        chunks.append(chunk)
    audio_bytes = b"".join(chunks)

    if not audio_bytes:
        raise HTTPException(status_code=400, detail="Empty audio stream.")

    text, language, duration = await engine.transcribe(audio_bytes, settings.stt_language)
    result = TranscriptionResponse(text=text, language=language, duration_seconds=duration)

    async def emit():
        yield result.model_dump_json() + "\n"

    return StreamingResponse(emit(), media_type="application/x-ndjson")
