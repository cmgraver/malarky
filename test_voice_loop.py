"""
End-to-end voice loop test: record → STT → LLM → TTS → playback.
Prints per-stage latency so you can identify bottlenecks.

Requires the client dependencies:
    pip install sounddevice numpy httpx

Usage:
    python test_voice_loop.py [--stt-url URL] [--router-url URL] [--duration 5]
"""
import argparse
import asyncio
import io
import sys
import time
import wave

import httpx
import numpy as np
import sounddevice as sd

SAMPLE_RATE = 16_000
PLAY_RATE = 24_000
CHANNELS = 1
DTYPE = "int16"


def record(duration_s: int) -> bytes:
    print(f"Recording for {duration_s}s… speak now.")
    samples = sd.rec(int(duration_s * SAMPLE_RATE), samplerate=SAMPLE_RATE, channels=CHANNELS, dtype=DTYPE)
    sd.wait()
    print("Done recording.\n")

    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(CHANNELS)
        wf.setsampwidth(2)
        wf.setframerate(SAMPLE_RATE)
        wf.writeframes(samples.tobytes())
    return buf.getvalue()


async def main(stt_url: str, router_url: str, duration: int) -> None:
    wav_bytes = record(duration)

    async with httpx.AsyncClient(timeout=httpx.Timeout(connect=5.0, read=120.0, write=10.0, pool=5.0)) as client:

        # ── STT ───────────────────────────────────────────────────────────────
        print(f"STT: sending {len(wav_bytes):,} bytes to {stt_url}/v1/stt …")
        t0 = time.monotonic()
        stt_resp = await client.post(
            f"{stt_url}/v1/stt",
            files={"file": ("test.wav", wav_bytes, "audio/wav")},
        )
        stt_resp.raise_for_status()
        stt_ms = (time.monotonic() - t0) * 1000
        body = stt_resp.json()
        text = body["text"]

        print(f"  Transcription : {text!r}")
        print(f"  Language      : {body['language']}")
        print(f"  Audio duration: {body['duration_seconds']:.2f}s")
        print(f"  STT latency   : {stt_ms:.0f}ms\n")

        if not text:
            print("Nothing transcribed — exiting.")
            sys.exit(0)

        # ── LLM + TTS ─────────────────────────────────────────────────────────
        print(f"Router: sending transcription to {router_url}/v1/chat/speak …")
        t1 = time.monotonic()
        first_chunk_ms = 0.0

        req = client.build_request(
            "POST",
            f"{router_url}/v1/chat/speak",
            json={"model": "", "messages": [{"role": "user", "content": text}]},
        )
        response = await client.send(req, stream=True)
        response.raise_for_status()

        # ── Playback ──────────────────────────────────────────────────────────
        print("Playing response…")
        stream = sd.OutputStream(samplerate=PLAY_RATE, channels=CHANNELS, dtype=DTYPE)
        stream.start()
        first = True
        total_pcm_bytes = 0

        async for chunk in response.aiter_bytes():
            if chunk:
                if first:
                    first_chunk_ms = (time.monotonic() - t1) * 1000
                    first = False
                total_pcm_bytes += len(chunk)
                frames = np.frombuffer(chunk, dtype=np.int16)
                stream.write(frames)

        stream.stop()
        stream.close()
        total_ms = (time.monotonic() - t0) * 1000

        print(f"\n── Latency breakdown ──────────────────────────")
        print(f"  STT                : {stt_ms:.0f}ms")
        print(f"  First audio chunk  : {first_chunk_ms:.0f}ms  (time from STT done to first PCM)")
        print(f"  Total end-to-end   : {total_ms:.0f}ms")
        print(f"  Audio data played  : {total_pcm_bytes:,} bytes ({total_pcm_bytes / (PLAY_RATE * 2):.1f}s of audio)")
        print(f"───────────────────────────────────────────────")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--stt-url", default="http://localhost:8001")
    parser.add_argument("--router-url", default="http://localhost:8000")
    parser.add_argument("--duration", type=int, default=5)
    args = parser.parse_args()
    asyncio.run(main(args.stt_url, args.router_url, args.duration))
