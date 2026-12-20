# EditGlow hosted image. Build:  docker compose -f deploy/docker-compose.yml up -d --build
FROM python:3.13-slim
RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg tesseract-ocr curl bzip2 ca-certificates \
    && rm -rf /var/lib/apt/lists/*
RUN groupadd --gid 10001 editglow && useradd --uid 10001 --gid 10001 --create-home editglow \
    && mkdir -p /data && chown 10001:10001 /data
WORKDIR /app
COPY requirements-render.txt requirements-vision.txt ./
RUN pip install --no-cache-dir -r requirements-render.txt
# Hands, gestures and cut-out (MediaPipe). If this step cannot install, the editor still builds and runs: those
# features switch themselves off and the Create page hides cut-out effects.
RUN (pip install --no-cache-dir -r requirements-vision.txt && pip install --no-cache-dir --no-deps mediapipe==0.10.32 \
     && python -c "from mediapipe.tasks.python import vision; print('vision tools installed')") \
    || echo "WARNING: vision tools not installed: hand tracking, gesture sync and cut-out effects will be off"

# Speech models. English is always included (about 0.6 GB). Arabic/French adds about 1.7 GB.
ARG WITH_MULTILINGUAL=1
RUN mkdir -p models && cd models \
    && curl -fsSL https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-nemo-parakeet-tdt-0.6b-v2-int8.tar.bz2 | tar xj \
    && if [ "$WITH_MULTILINGUAL" = "1" ]; then \
         curl -fsSL https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-whisper-large-v3.tar.bz2 | tar xj \
         && rm -f sherpa-onnx-whisper-large-v3/large-v3-encoder.onnx sherpa-onnx-whisper-large-v3/large-v3-decoder.onnx \
                  sherpa-onnx-whisper-large-v3/*.weights ; \
       fi \
    && rm -rf */test_wavs

COPY reelforge reelforge
COPY scripts scripts
COPY mobile-downloads mobile-downloads
COPY filming-assistant/backend/app filming-assistant/backend/app
COPY filming-assistant/frontend filming-assistant/frontend
COPY deploy/start_render.py deploy/runtime-defaults.json deploy/
RUN python -c "from reelforge.readiness import check_text_support; check_text_support()"
# The entrypoint fixes a new disk mount and drops to UID/GID 10001 before serving.
USER root
ENV REELFORGE_DATA=/data SESSIONS_DIR=/data/guided-sessions HF_HOME=/data/model-cache REELFORGE_FILMING_ROOT=/app/filming-assistant PYTHONUNBUFFERED=1
VOLUME /data
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s CMD curl -fsS http://127.0.0.1:8000/healthz || exit 1
CMD ["python", "deploy/start_render.py"]
