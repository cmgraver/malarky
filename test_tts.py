#!/usr/bin/env python3
"""
Malarky Phase 3 — TTS test script.

Tests the TTS service directly and the full LLM → TTS pipeline.
Reports time-to-first-audio and total latency for each test.

Prerequisites (run on the host, not inside Docker):
    pip install sounddevice httpx numpy soundfile

Usage:
    python test_tts.py              # run all tests
    python test_tts.py voices       # voice comparison only
    python test_tts.py pipeline     # full LLM→TTS pipeline only
"""
import io
import sys
import time

import httpx
import numpy as np
import sounddevice as sd
import soundfile as sf

TTS_URL = "http://localhost:8080"
ROUTER_URL = "http://localhost:8000"

SAMPLE_TEXT = "Hello, I am your home assistant. How can I help you today?"
VOICE_SAMPLE = "The quick brown fox jumps over the lazy dog."
PIPELINE_PROMPT = "In two or three sentences, what is the speed of light and why does it matter?"

ALL_VOICES = [
    "af_heart", "af_bella", "af_sarah", "af_nicole",
    "am_adam", "am_michael",
    "bf_emma", "bf_isabella",
    "bm_george", "bm_lewis",
]


# ── helpers ──────────────────────────────────────────────────────────────────

def _section(title: str) -> None:
    print(f"\n{'─' * 60}")
    print(f"  {title}")
    print('─' * 60)


def _play_wav(wav_bytes: bytes) -> None:
    data, sr = sf.read(io.BytesIO(wav_bytes), dtype="float32")
    sd.play(data, sr)
    sd.wait()


def _play_pcm_stream(response: httpx.Response) -> tuple[float, float]:
    """Stream raw PCM from the response, play via sounddevice. Returns (ttfa_ms, total_ms)."""
    sr = int(response.headers.get("X-Sample-Rate", "24000"))
    t0 = time.perf_counter()
    ttfa_ms: float | None = None
    remainder = b""  # carry stray odd byte across HTTP chunk boundaries

    with sd.OutputStream(samplerate=sr, channels=1, dtype="int16") as stream:
        for chunk in response.iter_bytes():
            if not chunk:
                continue
            if ttfa_ms is None:
                ttfa_ms = (time.perf_counter() - t0) * 1000
            data = remainder + chunk
            # Trim to an int16-aligned length; save any stray byte for next chunk
            aligned = len(data) & ~1
            remainder = data[aligned:]
            audio = np.frombuffer(data[:aligned], dtype=np.int16)
            if len(audio):
                stream.write(audio)

    total_ms = (time.perf_counter() - t0) * 1000
    return ttfa_ms or total_ms, total_ms


# ── individual tests ──────────────────────────────────────────────────────────

def test_health() -> bool:
    _section("TTS service health")
    try:
        r = httpx.get(f"{TTS_URL}/health", timeout=5.0)
        r.raise_for_status()
        data = r.json()
        print(f"  status       : {data['status']}")
        print(f"  model_loaded : {data['model_loaded']}")
        print(f"  sample_rate  : {data['sample_rate']} Hz")
        print(f"  default_voice: {data['default_voice']}")
        return data["status"] == "ok" and data["model_loaded"]
    except Exception as exc:
        print(f"  FAILED: {exc}")
        return False


def test_list_voices() -> list[str]:
    _section("Available voices (GET /v1/voices)")
    r = httpx.get(f"{TTS_URL}/v1/voices", timeout=5.0)
    r.raise_for_status()
    voices = r.json()
    for v in voices:
        print(f"  {v['id']:<16} {v['name']:<12} ({v['language']})")
    return [v["id"] for v in voices]


def test_tts_single(text: str = SAMPLE_TEXT, voice: str = "af_heart") -> float:
    _section(f"POST /v1/tts — voice={voice}")
    print(f"  text: {text!r}")
    t0 = time.perf_counter()
    r = httpx.post(
        f"{TTS_URL}/v1/tts",
        json={"text": text, "voice": voice, "speed": 1.0},
        timeout=30.0,
    )
    r.raise_for_status()
    elapsed_ms = (time.perf_counter() - t0) * 1000
    size_kb = len(r.content) / 1024
    print(f"  synthesis : {elapsed_ms:.0f} ms  ({size_kb:.1f} KB WAV)")
    print("  playing…")
    _play_wav(r.content)
    return elapsed_ms


def test_tts_stream(text: str = SAMPLE_TEXT, voice: str = "af_heart") -> tuple[float, float]:
    _section(f"POST /v1/tts/stream — voice={voice}")
    print(f"  text: {text!r}")
    print("  playing…")
    with httpx.Client(timeout=30.0) as client:
        with client.stream(
            "POST",
            f"{TTS_URL}/v1/tts/stream",
            json={"text": text, "voice": voice, "speed": 1.0},
        ) as response:
            response.raise_for_status()
            ttfa, total = _play_pcm_stream(response)
    print(f"  TTFA: {ttfa:.0f} ms  |  total: {total:.0f} ms")
    return ttfa, total


def test_voice_comparison(phrase: str = VOICE_SAMPLE) -> None:
    _section("Voice comparison")
    print(f"  phrase: {phrase!r}\n")
    for voice in ALL_VOICES:
        t0 = time.perf_counter()
        r = httpx.post(
            f"{TTS_URL}/v1/tts",
            json={"text": phrase, "voice": voice, "speed": 1.0},
            timeout=30.0,
        )
        r.raise_for_status()
        synth_ms = (time.perf_counter() - t0) * 1000
        print(f"  [{voice:<16}]  synth: {synth_ms:>5.0f} ms  — playing…", end="", flush=True)
        _play_wav(r.content)
        print(" done")
        time.sleep(0.3)  # brief pause between voices


def test_full_pipeline(prompt: str = PIPELINE_PROMPT) -> tuple[float, float]:
    _section("POST /v1/chat/speak — full LLM → TTS pipeline")
    print(f"  prompt: {prompt!r}")
    print("  streaming audio…")
    with httpx.Client(timeout=120.0) as client:
        with client.stream(
            "POST",
            f"{ROUTER_URL}/v1/chat/speak",
            json={
                "model": "llama3",
                "messages": [{"role": "user", "content": prompt}],
            },
        ) as response:
            response.raise_for_status()
            ttfa, total = _play_pcm_stream(response)
    print(f"  TTFA: {ttfa:.0f} ms  |  total: {total:.0f} ms")
    return ttfa, total


# ── entrypoint ────────────────────────────────────────────────────────────────

def main() -> None:
    mode = sys.argv[1] if len(sys.argv) > 1 else "all"

    if mode == "voices":
        test_voice_comparison()
        return

    if mode == "pipeline":
        test_full_pipeline()
        return

    # Full suite
    print("\n=== Malarky Phase 3 — TTS Test Suite ===")

    if not test_health():
        print("\n  TTS service is not ready. Start it with: docker compose up tts")
        sys.exit(1)

    test_list_voices()
    test_tts_single()
    test_tts_stream(
        text=(
            "Sentence one is here. "
            "Sentence two follows right after. "
            "And here is the third sentence to demonstrate per-sentence streaming."
        )
    )

    print("\n  [voice comparison — press Ctrl-C to skip]")
    try:
        test_voice_comparison()
    except KeyboardInterrupt:
        print("\n  skipped.")

    print("\n  [full pipeline — requires router + Ollama running]")
    try:
        test_full_pipeline()
    except Exception as exc:
        print(f"  pipeline test failed (router/LLM may not be running): {exc}")

    print("\n=== done ===\n")


if __name__ == "__main__":
    main()
