import asyncio
import io
import logging
import urllib.request
from pathlib import Path
from typing import Optional

import numpy as np
import soundfile as sf

logger = logging.getLogger(__name__)

# fmt: off
VOICES = [
    {"id": "af_heart",   "name": "Heart",    "language": "en-us"},
    {"id": "af_bella",   "name": "Bella",    "language": "en-us"},
    {"id": "af_sarah",   "name": "Sarah",    "language": "en-us"},
    {"id": "af_nicole",  "name": "Nicole",   "language": "en-us"},
    {"id": "am_adam",    "name": "Adam",     "language": "en-us"},
    {"id": "am_michael", "name": "Michael",  "language": "en-us"},
    {"id": "bf_emma",    "name": "Emma",     "language": "en-gb"},
    {"id": "bf_isabella","name": "Isabella", "language": "en-gb"},
    {"id": "bm_george",  "name": "George",   "language": "en-gb"},
    {"id": "bm_lewis",   "name": "Lewis",    "language": "en-gb"},
]
# fmt: on

VOICE_IDS: set[str] = {v["id"] for v in VOICES}
_RELEASE_BASE = (
    "https://github.com/thewh1teagle/kokoro-onnx"
    "/releases/download/model-files-v1.0"
)


class KokoroEngine:
    def __init__(self, model_dir: str, onnx_filename: str, voices_filename: str) -> None:
        self.model_dir = Path(model_dir)
        self.onnx_filename = onnx_filename
        self.voices_filename = voices_filename
        self._kokoro = None
        self._sample_rate: int = 24000
        self._lock = asyncio.Lock()

    async def ensure_loaded(self) -> None:
        if self._kokoro is not None:
            return
        async with self._lock:
            if self._kokoro is None:
                loop = asyncio.get_running_loop()
                await loop.run_in_executor(None, self._load)

    def _load(self) -> None:
        self._download_if_missing()
        onnx_path = str(self.model_dir / self.onnx_filename)
        voices_path = str(self.model_dir / self.voices_filename)

        import onnxruntime as ort
        available = ort.get_available_providers()
        active = "GPU (CUDA)" if "CUDAExecutionProvider" in available else "CPU"
        logger.info("ONNX providers available: %s → using %s", available, active)

        logger.info("Loading Kokoro from %s", self.model_dir)
        from kokoro_onnx import Kokoro
        self._kokoro = Kokoro(onnx_path, voices_path)
        logger.info("Kokoro loaded (sample rate: %d Hz)", self._sample_rate)

    def _download_if_missing(self) -> None:
        onnx_path = self.model_dir / self.onnx_filename
        voices_path = self.model_dir / self.voices_filename
        if onnx_path.exists() and voices_path.exists():
            return

        self.model_dir.mkdir(parents=True, exist_ok=True)
        for filename, dest in (
            (self.onnx_filename, onnx_path),
            (self.voices_filename, voices_path),
        ):
            if dest.exists():
                continue
            url = f"{_RELEASE_BASE}/{filename}"
            logger.info("Downloading %s from %s ...", filename, url)
            self._fetch(url, dest)
        logger.info("Kokoro model files ready in %s", self.model_dir)

    @staticmethod
    def _fetch(url: str, dest: Path) -> None:
        """Download url → dest, logging progress every 10%%."""
        tmp = dest.with_suffix(".tmp")
        last_pct = -1

        def _hook(count: int, block: int, total: int) -> None:
            nonlocal last_pct
            if total <= 0:
                return
            pct = min(count * block * 100 // total, 100)
            if pct >= last_pct + 10:
                last_pct = pct
                logger.info("  %s … %d%%", dest.name, pct)

        try:
            urllib.request.urlretrieve(url, str(tmp), reporthook=_hook)
            tmp.rename(dest)
        except Exception:
            tmp.unlink(missing_ok=True)
            raise

    def synthesize(self, text: str, voice: str, speed: float = 1.0) -> tuple[np.ndarray, int]:
        lang = "en-gb" if voice.startswith(("bf_", "bm_")) else "en-us"
        samples, sample_rate = self._kokoro.create(
            text=text, voice=voice, speed=speed, lang=lang
        )
        self._sample_rate = int(sample_rate)
        return samples, self._sample_rate

    def to_wav_bytes(self, samples: np.ndarray, sample_rate: int) -> bytes:
        buf = io.BytesIO()
        sf.write(buf, samples, sample_rate, format="WAV", subtype="PCM_16")
        return buf.getvalue()

    def to_pcm_bytes(self, samples: np.ndarray) -> bytes:
        return (samples * 32767).clip(-32768, 32767).astype(np.int16).tobytes()

    @property
    def sample_rate(self) -> int:
        return self._sample_rate

    @property
    def is_loaded(self) -> bool:
        return self._kokoro is not None
