import asyncio
import io
import logging
import time

logger = logging.getLogger(__name__)

AVAILABLE_MODELS = [
    {"name": "tiny", "size_mb": 39, "description": "Fastest, lowest accuracy"},
    {"name": "base", "size_mb": 74, "description": "Fast, decent accuracy"},
    {"name": "small", "size_mb": 244, "description": "Balanced speed and accuracy (recommended)"},
    {"name": "medium", "size_mb": 769, "description": "Higher accuracy, slower"},
    {"name": "large-v3", "size_mb": 1550, "description": "Best accuracy, slowest"},
]


class WhisperEngine:
    def __init__(self, model_size: str, model_dir: str, device: str = "auto", compute_type: str = "default"):
        self.model_size = model_size
        self.model_dir = model_dir
        self._requested_device = device
        self._requested_compute = compute_type
        self._model = None
        self._actual_device = "not loaded"
        self._actual_compute = "not loaded"
        self._lock = asyncio.Lock()

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    @property
    def actual_device(self) -> str:
        return self._actual_device

    @property
    def actual_compute_type(self) -> str:
        return self._actual_compute

    async def ensure_loaded(self) -> None:
        if self._model is not None:
            return
        async with self._lock:
            if self._model is not None:
                return
            loop = asyncio.get_running_loop()
            await loop.run_in_executor(None, self._load)

    def _load(self) -> None:
        from faster_whisper import WhisperModel

        logger.info("Loading faster-whisper '%s' (requested device=%s)", self.model_size, self._requested_device)
        start = time.monotonic()

        if self._requested_device in ("auto", "cuda"):
            try:
                compute = "float16" if self._requested_compute == "default" else self._requested_compute
                self._model = WhisperModel(
                    self.model_size,
                    device="cuda",
                    compute_type=compute,
                    download_root=self.model_dir,
                )
                self._actual_device = "cuda"
                self._actual_compute = compute
                logger.info("Loaded on CUDA (%.1fs)", time.monotonic() - start)
                return
            except Exception as exc:
                if self._requested_device == "cuda":
                    raise
                logger.info("CUDA unavailable (%s), falling back to CPU", exc)

        compute = "int8" if self._requested_compute == "default" else self._requested_compute
        self._model = WhisperModel(
            self.model_size,
            device="cpu",
            compute_type=compute,
            download_root=self.model_dir,
        )
        self._actual_device = "cpu"
        self._actual_compute = compute
        logger.info("Loaded on CPU (%.1fs)", time.monotonic() - start)

    async def transcribe(self, audio_bytes: bytes, language: str) -> tuple[str, str, float]:
        """Transcribe audio bytes. Returns (text, detected_language, duration_seconds)."""
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(None, self._transcribe_sync, audio_bytes, language)

    def _transcribe_sync(self, audio_bytes: bytes, language: str) -> tuple[str, str, float]:
        audio_file = io.BytesIO(audio_bytes)
        segments, info = self._model.transcribe(
            audio_file,
            language=language if language != "auto" else None,
            beam_size=5,
            vad_filter=True,  # silently drop non-speech segments; reduces hallucinations on silence
        )
        text = " ".join(seg.text.strip() for seg in segments).strip()
        return text, info.language, info.duration
