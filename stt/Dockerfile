FROM python:3.11-slim

# ffmpeg is required by faster-whisper to decode non-WAV audio formats (WebM, MP3, etc.)
RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# CTranslate2 (faster-whisper's backend) does not bundle CUDA libraries the way
# onnxruntime-gpu does. The nvidia-cublas-cu12 and nvidia-cudnn-cu12 packages
# install the shared libs into site-packages; this ENV line makes the dynamic
# linker find them at runtime. Without this, CUDA is detected but libcublas.so.12
# is not found, causing a RuntimeError on first transcription.
ENV LD_LIBRARY_PATH="/usr/local/lib/python3.11/site-packages/nvidia/cublas/lib:/usr/local/lib/python3.11/site-packages/nvidia/cudnn/lib:${LD_LIBRARY_PATH}"

COPY . .

EXPOSE 8001

# Model weights are downloaded to STT_MODEL_DIR on first run.
# Mount a volume there so the download persists across container restarts.
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8001"]
