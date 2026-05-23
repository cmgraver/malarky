#!/usr/bin/env python3
"""
Manual sanity check for the Malarky LLM router.

Usage:
    python test_router.py

Override the router URL:
    ROUTER_URL=http://localhost:8000 python test_router.py
"""
import json
import os
import sys
import time

import httpx

ROUTER_URL = os.getenv("ROUTER_URL", "http://localhost:8000").rstrip("/")
ANTHROPIC_MODEL = os.getenv("ANTHROPIC_MODEL", "claude-haiku-4-5-20251001")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "llama3")


def _status(label: str, ok: bool, detail: str = "") -> None:
    tag = "\033[32mOK  \033[0m" if ok else "\033[31mFAIL\033[0m"
    line = f"[{tag}] {label}"
    if detail:
        line += f"\n       {detail}"
    print(line)


def test_health() -> bool:
    r = httpx.get(f"{ROUTER_URL}/health", timeout=10)
    ok = r.is_success
    _status("GET /health", ok, json.dumps(r.json(), indent=6) if ok else r.text)
    return ok


def test_chat(label: str, model: str, backend_header: str | None = None) -> bool:
    headers = {"X-Backend": backend_header} if backend_header else {}
    start = time.monotonic()
    try:
        r = httpx.post(
            f"{ROUTER_URL}/v1/chat/completions",
            json={"model": model, "messages": [{"role": "user", "content": "Say hello in exactly one word."}]},
            headers=headers,
            timeout=60,
        )
        elapsed = (time.monotonic() - start) * 1000
        ok = r.is_success
        detail = ""
        if ok:
            content = r.json()["choices"][0]["message"]["content"]
            detail = f"{elapsed:.0f}ms  → {content!r}"
        else:
            detail = r.text
        _status(label, ok, detail)
        return ok
    except httpx.RequestError as exc:
        _status(label, False, str(exc))
        return False


def test_stream(label: str, model: str, backend_header: str | None = None) -> bool:
    headers = {"X-Backend": backend_header} if backend_header else {}
    chunk_count = 0
    start = time.monotonic()
    try:
        with httpx.stream(
            "POST",
            f"{ROUTER_URL}/v1/chat/completions",
            json={"model": model, "messages": [{"role": "user", "content": "Count to three."}], "stream": True},
            headers=headers,
            timeout=60,
        ) as r:
            if not r.is_success:
                _status(label, False, f"HTTP {r.status_code}")
                return False
            for line in r.iter_lines():
                if line.startswith("data: ") and line != "data: [DONE]":
                    chunk_count += 1
        elapsed = (time.monotonic() - start) * 1000
        _status(label, True, f"{elapsed:.0f}ms  {chunk_count} chunks")
        return True
    except httpx.RequestError as exc:
        _status(label, False, str(exc))
        return False


def main() -> None:
    print(f"\nMalarky router @ {ROUTER_URL}\n{'─' * 50}")
    results = []

    results.append(test_health())
    print()

    results.append(test_chat("chat  — default backend", model=OLLAMA_MODEL))
    results.append(test_chat("chat  — X-Backend: ollama", model=OLLAMA_MODEL, backend_header="ollama"))
    results.append(test_chat("chat  — X-Backend: anthropic", model=ANTHROPIC_MODEL, backend_header="anthropic"))
    results.append(test_chat("chat  — prefix routing (anthropic/...)", model=f"anthropic/{ANTHROPIC_MODEL}"))
    print()

    results.append(test_stream("stream — default backend", model=OLLAMA_MODEL))
    results.append(test_stream("stream — X-Backend: anthropic", model=ANTHROPIC_MODEL, backend_header="anthropic"))
    print()

    passed = sum(results)
    total = len(results)
    status = "\033[32mpassed\033[0m" if passed == total else "\033[31mfailed\033[0m"
    print(f"{passed}/{total} {status}")
    sys.exit(0 if passed == total else 1)


if __name__ == "__main__":
    main()
