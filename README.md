# Malarky

A local-first home AI voice assistant, built as a monorepo.

## Architecture

```
HOST MACHINE                                DOCKER NETWORK
┌──────────────────────────┐               ┌───────────────────────────────────────────────┐
│  /client  (native)       │               │                                               │
│                          │               │  ┌─────────────────────────────────────────┐  │
│  hold F1  → microphone   │  WAV          │  │  Malarky LLM Router  (FastAPI, :8000)   │  │
│  sounddevice → WAV bytes │─────────────▶│  │                                         │  │
│                          │              │  │  /v1/chat/completions  →  text (SSE)    │  │
│  release  → STT → LLM    │  PCM stream  │  │  /v1/chat/speak        →  PCM audio    │  │
│  → TTS → speaker plays   │◀─────────────│  │  /v1/chat/voice        →  audio in/out │  │
└──────────────────────────┘               │  │                                         │  │
                                           │  │  adapters/ollama.py  ──▶ Ollama (host) │  │
  curl / test scripts                      │  │  adapters/anthropic.py ▶ Anthropic API │  │
  ┌──────────────┐                         │  └──────────────┬────────────────────────┘  │
  │  any HTTP    │─────────────────────────▶                 │                            │
  │  client      │                         │                 │  per-sentence WAV          │
  └──────────────┘                         │                 ▼                            │
                                           │  ┌─────────────────────────────────────────┐  │
                                           │  │  Malarky STT  (faster-whisper, :8001)   │  │
                                           │  │  /v1/stt  →  transcribed text           │  │
                                           │  └─────────────────────────────────────────┘  │
                                           │                                               │
                                           │  ┌─────────────────────────────────────────┐  │
                                           │  │  Malarky TTS  (Kokoro ONNX, :8080)      │  │
                                           │  │  /v1/tts  →  WAV / PCM audio           │  │
                                           │  └─────────────────────────────────────────┘  │
                                           └───────────────────────────────────────────────┘
```

### Voice pipeline — how streaming works

`/v1/chat/speak` uses sentence-level streaming to minimize time-to-first-audio:

```
t=0.0  LLM starts streaming tokens
t=0.8  "Sure, Paris is the capital of France."  ← sentence boundary detected
t=0.8  → POST /v1/tts (async, ~50 ms on GPU)
t=0.9  → WAV chunk returned → decoded to PCM → yielded to client
t=0.9  Client starts playing  ← time-to-first-audio ≈ 0.9 s
t=1.2  LLM streams next sentence tokens…
        (pipeline continues while client plays first sentence)
```

Compare to naive (wait for full LLM response, then TTS): TTFA ≈ 2–4 s.

**Phase roadmap**
| Phase | Status | What |
|-------|--------|------|
| 1 | Done | Ollama running natively |
| 2 | Done | FastAPI LLM router |
| 3 | Done | Kokoro TTS service |
| 4 | Done | STT (faster-whisper) + push-to-talk client |
| 5 | Planned | Wake word (openWakeWord) — hands-free mode |
| 6 | Planned | Persistent memory |

---

## Quick start — full voice loop

```bash
# 1. Start all Docker services (router + STT + TTS)
docker compose up --build -d

# 2. Set up the native client (runs on host for microphone access)
cd client
python -m venv .venv && .venv\Scripts\activate   # Windows
# source .venv/bin/activate                       # macOS/Linux
pip install -r requirements.txt

# 3. Speak!
python client.py
```

Hold **F1** → speak → release → hear the response. The terminal shows what was heard and per-stage latency.

---

## Prerequisites

- **Docker Desktop** (Windows/Mac) or Docker + docker-compose (Linux)  
- **Ollama** running natively on your host machine  
- **NVIDIA GPU (optional):** see [GPU setup](#gpu-setup-wsl2--nvidia) below  
- **Anthropic API key** (optional — only needed for the Anthropic backend)

---

## GPU setup (WSL2 + NVIDIA)

The TTS container uses `onnxruntime-gpu`. With the NVIDIA Container Toolkit
installed, inference runs on the GPU (~50 ms/sentence). Without it, ONNX
Runtime falls back to CPU (~250 ms/sentence) automatically — still fast enough
for a voice assistant, just skip the steps below.

```bash
# In your WSL2 distro:
curl -fsSL https://nvidia.github.io/libnvidia-container/gpgkey \
  | sudo gpg --dearmor -o /usr/share/keyrings/nvidia-container-toolkit-keyring.gpg

curl -s -L https://nvidia.github.io/libnvidia-container/stable/deb/nvidia-container-toolkit.list \
  | sed 's#deb https://#deb [signed-by=/usr/share/keyrings/nvidia-container-toolkit-keyring.gpg] https://#g' \
  | sudo tee /etc/apt/sources.list.d/nvidia-container-toolkit.list

sudo apt-get update && sudo apt-get install -y nvidia-container-toolkit
sudo nvidia-ctk runtime configure --runtime=docker
sudo systemctl restart docker
```

Verify: `docker run --rm --gpus all nvidia/cuda:12.0-base-ubuntu22.04 nvidia-smi`

---

## Configuration

Copy the example file and fill in your values:

```bash
cp .env.example .env
```

### All variables

| Variable | Default | Description |
|---|---|---|
| `DEFAULT_BACKEND` | `ollama` | LLM backend when no header/prefix given. `ollama` or `anthropic`. |
| `ROUTER_PORT` | `8000` | Host port for the router. |
| `LOG_LEVEL` | `INFO` | Log level for all services. |
| `OLLAMA_BASE_URL` | `http://host.docker.internal:11434` | Ollama API base URL. |
| `OLLAMA_DEFAULT_MODEL` | `llama3` | Default Ollama model. |
| `ANTHROPIC_API_KEY` | _(empty)_ | Anthropic API key. Anthropic backend disabled if unset. |
| `ANTHROPIC_DEFAULT_MODEL` | `claude-sonnet-4-6` | Default Anthropic model. |
| `STT_PORT` | `8001` | Host port for the STT service. |
| `STT_SERVICE_URL` | `http://stt:8001` | Internal URL the router uses to reach the STT service. |
| `STT_MODEL_SIZE` | `small` | Whisper model: `tiny` / `base` / `small` / `medium` / `large-v3`. |
| `STT_LANGUAGE` | `en` | Transcription language. `auto` for detection (slower). |
| `STT_MODEL_DIR` | `/models/whisper` | Where Whisper weights are stored (inside container). |
| `STT_DEVICE` | `auto` | `auto` (CUDA → CPU fallback) / `cpu` / `cuda`. |
| `STT_COMPUTE_TYPE` | `default` | `default` (float16 on CUDA, int8 on CPU) / `float16` / `int8`. |
| `TTS_PORT` | `8080` | Host port for the TTS service. |
| `TTS_SERVICE_URL` | `http://tts:8080` | Internal URL the router uses to reach the TTS service. |
| `DEFAULT_TTS_VOICE` | `af_heart` | Default Kokoro voice. |
| `TTS_SPEED` | `1.0` | Playback speed multiplier. |
| `TTS_MODEL_DIR` | `/models/kokoro` | Where Kokoro model weights are stored (inside container). |
| `VOICE_SYSTEM_PROMPT` | _(see .env.example)_ | System prompt injected on `/v1/chat/speak` requests to condition the LLM for spoken output. |

---

## Deployment

```bash
# Build and start all three services (router + STT + TTS)
docker compose up --build

# Background mode
docker compose up --build -d
docker compose logs -f          # stream logs from all services
docker compose logs -f stt      # STT service only (watch Whisper download on first run)
docker compose logs -f tts      # TTS service only (watch Kokoro download on first run)
```

**First run:** the STT container downloads Whisper `small` model weights (~244 MB) into
`./models/whisper/`, and the TTS container downloads ~350 MB of Kokoro weights into
`./models/kokoro/`. Both directories are Docker volumes — subsequent starts are instant.
The healthcheck `start_period` is 120 s for both to account for initial downloads.

---

## Testing

### Health checks

```bash
curl http://localhost:8000/health   # router
curl http://localhost:8001/health   # STT service (shows model, device, compute type)
curl http://localhost:8080/health   # TTS service
```

### STT — standalone (curl)

```bash
# Transcribe a WAV file
curl http://localhost:8001/v1/stt \
  -F "file=@path/to/audio.wav;type=audio/wav"

# Response:
# {"text": "what time is it", "language": "en", "duration_seconds": 2.4}

# List available Whisper model sizes
curl http://localhost:8001/v1/models | python -m json.tool
```

### Voice loop — test scripts (requires microphone)

```bash
# Install host dependencies (also needed for the client)
pip install sounddevice numpy httpx

# Test STT in isolation: records 5s, transcribes, prints result + latency
python test_stt.py

# Full end-to-end: record → STT → LLM → TTS → playback + latency breakdown
python test_voice_loop.py
```

### Push-to-talk client

```bash
cd client
python -m venv .venv && .venv\Scripts\activate
pip install -r requirements.txt
python client.py          # hold F1 to speak
```

See [client/README.md](client/README.md) for options, device troubleshooting, and hotkey config.

### Full voice pipeline via router (single HTTP call)

```bash
# POST audio to /v1/chat/voice — transcription + LLM + TTS in one round-trip
curl http://localhost:8000/v1/chat/voice \
  -F "audio=@path/to/audio.wav;type=audio/wav" \
  --output response.pcm \
  -D -   # print response headers (X-Transcription shows what was heard)
```

### TTS — standalone (curl)

**Synthesize text → save to file:**
```bash
curl http://localhost:8080/v1/tts \
  -H "Content-Type: application/json" \
  -d '{"text": "Hello, I am your home assistant.", "voice": "af_heart"}' \
  --output hello.wav

# Play it (requires ffplay, mpv, or similar)
ffplay -nodisp -autoexit hello.wav
```

**List available voices:**
```bash
curl http://localhost:8080/v1/voices | python -m json.tool
```

**Stream synthesis (per-sentence PCM):**
```bash
curl http://localhost:8080/v1/tts/stream \
  -H "Content-Type: application/json" \
  -d '{"text": "First sentence. Second sentence. Third sentence.", "voice": "bm_george"}' \
  --output stream.pcm

# Inspect headers for sample rate:
curl -I -X POST http://localhost:8080/v1/tts/stream \
  -H "Content-Type: application/json" \
  -d '{"text": "test", "voice": "af_heart"}'
```

### Full LLM → TTS pipeline (curl)

```bash
# Returns raw PCM audio — save and play
curl http://localhost:8000/v1/chat/speak \
  -H "Content-Type: application/json" \
  -d '{"model": "llama3", "messages": [{"role": "user", "content": "What time is it?"}]}' \
  --output response.pcm

# Override voice or speed per-request
curl "http://localhost:8000/v1/chat/speak?voice=bm_george&speed=1.1" \
  -H "Content-Type: application/json" \
  -d '{"model": "llama3", "messages": [{"role": "user", "content": "Tell me a joke."}]}' \
  --output joke.pcm
```

### Test script (with audio playback)

The test script runs on the host (not in Docker) and plays audio through your
speakers. It tests TTS directly, voice comparison, streaming, and the full
LLM → TTS pipeline with latency reporting.

```bash
# Install dependencies
pip install sounddevice httpx numpy soundfile

# Full test suite
python test_tts.py

# Voice comparison only — lets you audition all voices
python test_tts.py voices

# Full pipeline only (requires router + Ollama running)
python test_tts.py pipeline
```

### Text-only chat (unchanged from Phase 2)

```bash
curl http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model": "llama3", "messages": [{"role": "user", "content": "Hello"}]}'
```

---

## Available voices

| ID | Name | Accent | Gender |
|---|---|---|---|
| `af_heart` | Heart | American | F |
| `af_bella` | Bella | American | F |
| `af_sarah` | Sarah | American | F |
| `af_nicole` | Nicole | American | F |
| `am_adam` | Adam | American | M |
| `am_michael` | Michael | American | M |
| `bf_emma` | Emma | British | F |
| `bf_isabella` | Isabella | British | F |
| `bm_george` | George | British | M |
| `bm_lewis` | Lewis | British | M |

Run `python test_tts.py voices` to hear all of them back-to-back.

---

## Latency expectations

Target: **< 4 s** from push-to-talk release to first audio output.

Rough estimates on a Ryzen 7 5800X + RTX 4070 Ti:

| Stage | GPU | CPU | Notes |
|---|---|---|---|
| STT (`small`, 5 s clip) | ~100 ms | ~400 ms | Scales with clip length |
| LLM first sentence | ~400–800 ms | same | Dominant cost — depends on model |
| TTS per sentence (~10 words) | ~50 ms | ~250 ms | Pipelined with LLM streaming |
| **Total to first audio** | **~600–1000 ms** | **~800–1500 ms** | |

### Whisper model size tradeoffs

| Size | Download | GPU speed | CPU speed | Accuracy |
|---|---|---|---|---|
| `tiny` | 39 MB | very fast | ~32× RT | lower |
| `base` | 74 MB | fast | ~16× RT | decent |
| `small` | 244 MB | fast | ~6× RT | good ← **default** |
| `medium` | 769 MB | moderate | ~2× RT | better |
| `large-v3` | 1.5 GB | slower | ~1× RT | best |

`small` is the sweet spot. Only upgrade to `medium` if you find it mishearing words frequently.

### Tuning tips

- **Faster LLM:** use a smaller Ollama model (`llama3.2:3b` instead of `llama3`).
- **Shorter responses:** tighten `VOICE_SYSTEM_PROMPT` — the response length cap directly reduces TTS work.
- **Faster TTS:** increase `TTS_SPEED` to `1.1`. Barely perceptible but reduces playback time.
- **Profile bottlenecks:** `python test_voice_loop.py` prints per-stage latency. If STT dominates, try `tiny`. If LLM dominates, switch models.
- **GPU check:** `nvidia-smi dmon` while running the client shows GPU utilization for both STT and TTS containers.

---

## Adding a new backend

1. **Create `router/adapters/yourbackend.py`** implementing the three methods from
   `BaseAdapter`:

   ```python
   from adapters.base import BackendError, BaseAdapter
   from schemas import BackendStatus, ChatRequest, ChatResponse

   class YourBackendAdapter(BaseAdapter):
       name = "yourbackend"

       async def chat(self, request: ChatRequest) -> ChatResponse: ...
       async def stream(self, request: ChatRequest): ...  # async generator, SSE lines
       async def health_check(self) -> BackendStatus: ...
   ```

2. **Register it in `router/routing.py`**.

3. **Add config vars** to `.env.example` and `router/config.py`.

That's it. Both `/v1/chat/completions` and `/v1/chat/speak` work with any registered backend.
