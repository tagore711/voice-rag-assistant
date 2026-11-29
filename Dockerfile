FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HF_HUB_DISABLE_TELEMETRY=1

RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates \
    curl \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Hugging Face Spaces runs containers as non-root UID 1000
RUN useradd -m -u 1000 user

WORKDIR /home/user/app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

RUN mkdir -p models/whisper sample_data logs && \
    chown -R user:user /home/user/app

USER user
ENV HOME=/home/user \
    PATH=/home/user/.local/bin:$PATH

# Download Piper voices (English + Hindi + Telugu) into models/
RUN python -m piper.download_voices --download-dir models en_US-lessac-medium && \
    curl -fL -o models/hi_IN-priyamvada-medium.onnx \
      "https://huggingface.co/rhasspy/piper-voices/resolve/main/hi/hi_IN/priyamvada/medium/hi_IN-priyamvada-medium.onnx" && \
    curl -fL -o models/hi_IN-priyamvada-medium.onnx.json \
      "https://huggingface.co/rhasspy/piper-voices/resolve/main/hi/hi_IN/priyamvada/medium/hi_IN-priyamvada-medium.onnx.json" && \
    curl -fL -o models/te_IN-maya-medium.onnx \
      "https://huggingface.co/rhasspy/piper-voices/resolve/main/te/te_IN/maya/medium/te_IN-maya-medium.onnx" && \
    curl -fL -o models/te_IN-maya-medium.onnx.json \
      "https://huggingface.co/rhasspy/piper-voices/resolve/main/te/te_IN/maya/medium/te_IN-maya-medium.onnx.json"

# Pre-cache local Whisper models used by default for Language ID (base) and live English previews (base.en)
RUN python -c "from faster_whisper import WhisperModel; WhisperModel('base', device='cpu', compute_type='int8', download_root='models/whisper'); WhisperModel('base.en', device='cpu', compute_type='int8', download_root='models/whisper')"

COPY --chown=user:user . .

EXPOSE 7860

CMD ["sh", "-c", "python server.py --host 0.0.0.0 --port ${PORT:-7860}"]
