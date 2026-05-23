"""
Audio capture and playback primitives.

AudioRecorder and AudioPlayer are pure I/O — they know nothing about triggers,
HTTP, or the voice pipeline. This separation makes it straightforward to swap
the trigger mechanism (hotkey → wake word in Phase 5) without touching audio code.
"""
import asyncio
import io
import logging
import queue
import wave
from typing import AsyncIterator

import numpy as np
import sounddevice as sd

logger = logging.getLogger(__name__)

RECORD_SAMPLERATE = 16_000  # Whisper's native rate — avoids resampling in the STT service
PLAY_SAMPLERATE = 24_000    # Kokoro TTS output rate
CHANNELS = 1
DTYPE = "int16"
BLOCKSIZE = 1024            # frames per callback; ~64 ms at 16 kHz


class AudioRecorder:
    """Records from the default microphone into an in-memory WAV file."""

    def __init__(self, samplerate: int = RECORD_SAMPLERATE) -> None:
        self.samplerate = samplerate
        self._queue: queue.Queue[np.ndarray] = queue.Queue()
        self._stream: sd.InputStream | None = None

    def start(self) -> None:
        self._queue = queue.Queue()

        def _callback(indata: np.ndarray, frames: int, time, status) -> None:
            if status:
                logger.debug("sounddevice status: %s", status)
            self._queue.put(indata.copy())

        self._stream = sd.InputStream(
            samplerate=self.samplerate,
            channels=CHANNELS,
            dtype=DTYPE,
            blocksize=BLOCKSIZE,
            callback=_callback,
        )
        self._stream.start()

    def stop(self) -> bytes:
        """Stop recording and return the captured audio as WAV bytes."""
        if self._stream is None:
            return b""
        self._stream.stop()
        self._stream.close()
        self._stream = None

        chunks = []
        while not self._queue.empty():
            chunks.append(self._queue.get_nowait())

        if not chunks:
            return b""

        audio = np.concatenate(chunks, axis=0)
        return _numpy_to_wav(audio, self.samplerate)


class AudioPlayer:
    """Plays a streaming PCM response through the default output device."""

    def __init__(self, samplerate: int = PLAY_SAMPLERATE) -> None:
        self.samplerate = samplerate

    async def play_stream(self, pcm_iter: AsyncIterator[bytes]) -> None:
        """
        Read raw int16 PCM chunks from an async iterator and play them as they arrive.
        Starts the output stream before the first chunk so there's no buffering delay.
        HTTP chunk boundaries don't align to 2-byte sample boundaries, so we carry
        any leftover odd byte forward and prepend it to the next chunk.
        """
        stream = sd.OutputStream(samplerate=self.samplerate, channels=CHANNELS, dtype=DTYPE)
        stream.start()
        remainder = b""
        try:
            async for chunk in pcm_iter:
                if not chunk:
                    continue
                data = remainder + chunk
                remainder = b""
                if len(data) % 2:
                    remainder = data[-1:]
                    data = data[:-1]
                if data:
                    frames = np.frombuffer(data, dtype=np.int16)
                    await asyncio.get_running_loop().run_in_executor(None, stream.write, frames)
        finally:
            stream.stop()
            stream.close()


def _numpy_to_wav(data: np.ndarray, samplerate: int) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(CHANNELS)
        wf.setsampwidth(2)  # int16 = 2 bytes per sample
        wf.setframerate(samplerate)
        wf.writeframes(data.tobytes())
    return buf.getvalue()
