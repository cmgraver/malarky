"""
Malarky voice client — push-to-talk mode.

Hold the trigger key (default: F1) to record, release to transcribe and hear the response.

Usage:
    python client.py [--stt-url URL] [--router-url URL] [--voice VOICE] [--speed SPEED] [--key KEY]

Environment variables (override with CLI flags):
    MALARKY_STT_URL     STT service base URL     (default: http://localhost:8001)
    MALARKY_ROUTER_URL  Router base URL           (default: http://localhost:8000)
    MALARKY_VOICE       Kokoro voice ID           (default: router default)
    MALARKY_SPEED       Playback speed            (default: 1.0)
    MALARKY_KEY         Hotkey name               (default: f1)
"""
from __future__ import annotations

import argparse
import asyncio
import logging
import os
import sys
import time
from abc import ABC, abstractmethod

import httpx

from audio import AudioPlayer, AudioRecorder
from services import STTResult, speak_stream, transcribe

logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
logger = logging.getLogger(__name__)


# ── Trigger abstraction ────────────────────────────────────────────────────────
# Swap HotkeyTrigger for WakeWordTrigger in Phase 5 without changing the loop.

class Trigger(ABC):
    @abstractmethod
    async def wait_for_activate(self) -> None: ...

    @abstractmethod
    async def wait_for_deactivate(self) -> None: ...

    @abstractmethod
    def close(self) -> None: ...


class HotkeyTrigger(Trigger):
    """Hold-to-talk trigger backed by pynput."""

    def __init__(self, key_name: str = "f1") -> None:
        from pynput import keyboard

        self._loop = asyncio.get_event_loop()
        self._pressed = asyncio.Event()
        self._released = asyncio.Event()
        self._released.set()  # start in released state

        def _to_name(k) -> str:
            try:
                return k.name  # Key.f1 → "f1"
            except AttributeError:
                return str(k.char)

        target = key_name.lower()

        def on_press(k):
            if _to_name(k) == target and not self._pressed.is_set():
                self._loop.call_soon_threadsafe(self._released.clear)
                self._loop.call_soon_threadsafe(self._pressed.set)

        def on_release(k):
            if _to_name(k) == target and self._pressed.is_set():
                self._loop.call_soon_threadsafe(self._pressed.clear)
                self._loop.call_soon_threadsafe(self._released.set)

        self._listener = keyboard.Listener(on_press=on_press, on_release=on_release)
        self._listener.start()
        self._key_name = key_name.upper()

    async def wait_for_activate(self) -> None:
        self._pressed.clear()
        await self._pressed.wait()

    async def wait_for_deactivate(self) -> None:
        await self._released.wait()

    def close(self) -> None:
        self._listener.stop()

    @property
    def key_label(self) -> str:
        return self._key_name


# ── Voice loop ─────────────────────────────────────────────────────────────────

async def run(
    stt_url: str,
    router_url: str,
    voice: str | None,
    speed: float | None,
    key: str,
) -> None:
    trigger = HotkeyTrigger(key)
    recorder = AudioRecorder()
    player = AudioPlayer()

    # Single shared client with generous timeouts for LLM calls
    async with httpx.AsyncClient(timeout=httpx.Timeout(connect=5.0, read=120.0, write=10.0, pool=5.0)) as client:
        print(f"\nMalarky voice client ready. Hold [{trigger.key_label}] to speak. Ctrl+C to quit.\n")

        while True:
            try:
                await trigger.wait_for_activate()
                _print_status("Listening…")
                t_record_start = time.monotonic()
                recorder.start()

                await trigger.wait_for_deactivate()
                wav_bytes = recorder.stop()
                record_ms = (time.monotonic() - t_record_start) * 1000

                if len(wav_bytes) < 200:
                    _print_status("(too short, ignored)")
                    continue

                # ── STT ──────────────────────────────────────────────────────
                try:
                    stt: STTResult = await transcribe(client, stt_url, wav_bytes)
                except httpx.HTTPStatusError as exc:
                    _print_error(f"STT error {exc.response.status_code}: {exc.response.text[:200]}")
                    continue
                except httpx.RequestError as exc:
                    _print_error(f"STT service unreachable: {exc}")
                    continue

                if not stt.text:
                    _print_status("(nothing heard)")
                    continue

                print(f"\r\033[K  You: {stt.text}")

                # ── LLM + TTS ─────────────────────────────────────────────────
                _print_status("Thinking…")
                ttfc_ms = 0.0

                def _on_first_chunk(ms: float) -> None:
                    nonlocal ttfc_ms
                    ttfc_ms = ms
                    _print_status("Speaking…")

                try:
                    pcm_iter = await speak_stream(
                        client, router_url, stt.text, voice, speed, on_first_chunk=_on_first_chunk
                    )
                except httpx.HTTPStatusError as exc:
                    _print_error(f"Router error {exc.response.status_code}: {exc.response.text[:200]}")
                    continue
                except httpx.RequestError as exc:
                    _print_error(f"Router unreachable: {exc}")
                    continue

                await player.play_stream(pcm_iter)

                total_ms = (time.monotonic() - t_record_start) * 1000
                _print_latency(record_ms, stt.latency_ms, ttfc_ms, total_ms)

            except asyncio.CancelledError:
                break
            except KeyboardInterrupt:
                break
            except Exception as exc:
                _print_error(f"Unexpected error: {exc}")
                logger.exception("Unexpected error in voice loop")

    trigger.close()
    print("\nBye.")


# ── Terminal helpers ───────────────────────────────────────────────────────────

def _print_status(msg: str) -> None:
    print(f"\r\033[K  {msg}", end="", flush=True)


def _print_error(msg: str) -> None:
    print(f"\r\033[K  \033[91m✗ {msg}\033[0m")


def _print_latency(record_ms: float, stt_ms: float, ttfc_ms: float, total_ms: float) -> None:
    print(
        f"\n  \033[90m"
        f"record {record_ms:.0f}ms  "
        f"STT {stt_ms:.0f}ms  "
        f"first-audio {ttfc_ms:.0f}ms  "
        f"total {total_ms:.0f}ms"
        f"\033[0m\n"
    )


# ── Entry point ────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(description="Malarky push-to-talk voice client")
    parser.add_argument("--stt-url", default=os.getenv("MALARKY_STT_URL", "http://localhost:8001"))
    parser.add_argument("--router-url", default=os.getenv("MALARKY_ROUTER_URL", "http://localhost:8000"))
    parser.add_argument("--voice", default=os.getenv("MALARKY_VOICE") or None)
    parser.add_argument("--speed", type=float, default=float(os.getenv("MALARKY_SPEED", "0")) or None)
    parser.add_argument("--key", default=os.getenv("MALARKY_KEY", "f1"))
    args = parser.parse_args()

    try:
        asyncio.run(run(
            stt_url=args.stt_url,
            router_url=args.router_url,
            voice=args.voice,
            speed=args.speed,
            key=args.key,
        ))
    except KeyboardInterrupt:
        sys.exit(0)


if __name__ == "__main__":
    main()
