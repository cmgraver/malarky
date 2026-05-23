"""
Standalone STT test: record 5 seconds from the microphone, transcribe it, print the result.

Requires the client dependencies:
    pip install sounddevice numpy httpx

Usage:
    python test_stt.py [--url http://localhost:8001] [--duration 5]
"""
import argparse
import asyncio
import io
import time
import wave

import httpx
import numpy as np
import sounddevice as sd

SAMPLE_RATE = 16_000
CHANNELS = 1
DTYPE = "int16"


def record(duration_s: int) -> bytes:
    print(f"Recording for {duration_s}s… speak now.")
    samples = sd.rec(int(duration_s * SAMPLE_RATE), samplerate=SAMPLE_RATE, channels=CHANNELS, dtype=DTYPE)
    sd.wait()
    print("Done recording.")

    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(CHANNELS)
        wf.setsampwidth(2)
        wf.setframerate(SAMPLE_RATE)
        wf.writeframes(samples.tobytes())
    return buf.getvalue()


async def main(url: str, duration: int) -> None:
    wav_bytes = record(duration)

    print(f"\nSending {len(wav_bytes):,} bytes to {url}/v1/stt …")
    start = time.monotonic()

    async with httpx.AsyncClient(timeout=30.0) as client:
        response = await client.post(
            f"{url}/v1/stt",
            files={"file": ("test.wav", wav_bytes, "audio/wav")},
        )
        response.raise_for_status()

    latency_ms = (time.monotonic() - start) * 1000
    body = response.json()

    print(f"\nTranscription : {body['text']!r}")
    print(f"Language      : {body['language']}")
    print(f"Audio duration: {body['duration_seconds']:.2f}s")
    print(f"STT latency   : {latency_ms:.0f}ms")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://localhost:8001")
    parser.add_argument("--duration", type=int, default=5)
    args = parser.parse_args()
    asyncio.run(main(args.url, args.duration))
