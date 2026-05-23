# Malarky Voice Client

Push-to-talk voice client for Malarky. Runs natively on the host (not in Docker) so it has direct microphone and speaker access.

## Setup

```bash
cd client
python -m venv .venv

# Windows
.venv\Scripts\activate

# macOS / Linux
source .venv/bin/activate

pip install -r requirements.txt
```

### Linux extra step

sounddevice requires PortAudio:

```bash
sudo apt-get install libportaudio2
```

## Run

Make sure `docker-compose up` is running first, then:

```bash
python client.py
```

Hold **F1** to speak. Release to transcribe and hear the response.

### Options

| Flag | Env var | Default | Description |
|---|---|---|---|
| `--stt-url` | `MALARKY_STT_URL` | `http://localhost:8001` | STT service URL |
| `--router-url` | `MALARKY_ROUTER_URL` | `http://localhost:8000` | Router URL |
| `--voice` | `MALARKY_VOICE` | router default | Kokoro voice ID |
| `--speed` | `MALARKY_SPEED` | `1.0` | Playback speed |
| `--key` | `MALARKY_KEY` | `f1` | Push-to-talk hotkey |

### Change the hotkey

```bash
python client.py --key f2
# or
MALARKY_KEY=f9 python client.py
```

Valid key names: `f1`–`f12`, `space`, `ctrl`, `alt`, `cmd`. See [pynput key reference](https://pynput.readthedocs.io/en/latest/keyboard.html#pynput.keyboard.Key).

### Use a different voice

```bash
# List available voices
curl http://localhost:8080/v1/voices

python client.py --voice bm_george --speed 1.05
```

## Troubleshooting

**No audio devices found**
Check that your system audio is not in exclusive mode. On Windows, run the client as the same user that owns the audio session.

**"OSError: [Errno -9996] Invalid input device"**
Your default microphone may not support 16 kHz. List devices and pick one:
```python
import sounddevice; print(sounddevice.query_devices())
```
Then set the device index in `audio.py` → `AudioRecorder.__init__` → add `device=N` to `sd.InputStream(...)`.

**pynput permission error on macOS**
Grant Accessibility permission: System Preferences → Security & Privacy → Accessibility → add Terminal (or your IDE).

**"Connection refused" on STT or router**
Services may still be starting. Check with:
```bash
docker-compose ps
curl http://localhost:8001/health
curl http://localhost:8000/health
```
