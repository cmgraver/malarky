import asyncio
import logging
import re
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from fastapi.responses import Response, StreamingResponse

from config import settings
from kokoro_engine import VOICES, VOICE_IDS, KokoroEngine
from schemas import TTSRequest, VoiceInfo

logging.basicConfig(level=settings.log_level.upper())
logger = logging.getLogger(__name__)

engine = KokoroEngine(
    model_dir=settings.tts_model_dir,
    onnx_filename=settings.tts_onnx_filename,
    voices_filename=settings.tts_voices_filename,
)

_SENTENCE_END = re.compile(r"(?<=[.!?])\s+")


@asynccontextmanager
async def lifespan(app: FastAPI):
    await engine.ensure_loaded()
    yield


app = FastAPI(title="Malarky TTS", version="0.1.0", lifespan=lifespan)


@app.get("/health")
async def health() -> dict:
    return {
        "status": "ok",
        "model_loaded": engine.is_loaded,
        "model_dir": settings.tts_model_dir,
        "default_voice": settings.default_tts_voice,
        "sample_rate": engine.sample_rate,
    }


@app.get("/v1/voices", response_model=list[VoiceInfo])
async def list_voices() -> list[VoiceInfo]:
    return [VoiceInfo(**v) for v in VOICES]


@app.post("/v1/tts")
async def tts(req: TTSRequest) -> Response:
    await engine.ensure_loaded()
    voice = req.voice or settings.default_tts_voice
    speed = req.speed if req.speed is not None else settings.tts_speed

    if voice not in VOICE_IDS:
        raise HTTPException(400, f"Unknown voice '{voice}'. Available: {sorted(VOICE_IDS)}")

    loop = asyncio.get_running_loop()
    samples, sample_rate = await loop.run_in_executor(
        None, engine.synthesize, req.text, voice, speed
    )
    return Response(content=engine.to_wav_bytes(samples, sample_rate), media_type="audio/wav")


@app.post("/v1/tts/stream")
async def tts_stream(req: TTSRequest) -> StreamingResponse:
    """Synthesize text sentence-by-sentence, streaming raw PCM as chunks arrive."""
    await engine.ensure_loaded()
    voice = req.voice or settings.default_tts_voice
    speed = req.speed if req.speed is not None else settings.tts_speed

    if voice not in VOICE_IDS:
        raise HTTPException(400, f"Unknown voice '{voice}'. Available: {sorted(VOICE_IDS)}")

    sentences = [s.strip() for s in _SENTENCE_END.split(req.text.strip()) if s.strip()]
    if not sentences:
        sentences = [req.text.strip()]

    async def generate():
        loop = asyncio.get_running_loop()
        for sentence in sentences:
            samples, _ = await loop.run_in_executor(
                None, engine.synthesize, sentence, voice, speed
            )
            yield engine.to_pcm_bytes(samples)

    headers = {
        "X-Sample-Rate": str(engine.sample_rate),
        "X-Channels": "1",
        "X-Bit-Depth": "16",
    }
    return StreamingResponse(generate(), media_type="application/octet-stream", headers=headers)
