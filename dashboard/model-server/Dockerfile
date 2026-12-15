# CPU-compatible Dockerfile for FastAPI Model Inference Server
# IMPORTANT: Build with repository root as Docker build context:
#   docker build -f dashboard/model-server/Dockerfile -t nlp-noise-model-server .

FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    APP_ENV=production \
    HOST=0.0.0.0 \
    PORT=8000 \
    MODEL_DEVICE=cpu \
    MAX_CACHED_TRANSFORMERS=1 \
    MAX_CONCURRENT_INFERENCES=1 \
    HF_CACHE_DIR=/app/dashboard/model-server/model-cache

WORKDIR /app

# Install system build/runtime essentials cleanly
RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Install CPU-only PyTorch first to avoid multi-GB CUDA wheel bloat, then server deps
COPY dashboard/model-server/requirements.txt /app/dashboard/model-server/requirements.txt
RUN pip install --upgrade pip && \
    pip install --index-url https://download.pytorch.org/whl/cpu "torch>=2.4.0,<3.0.0" && \
    pip install -r /app/dashboard/model-server/requirements.txt

# Copy only required research modules, configs, results, and model-server code
# (Explicitly excludes data/raw, data/processed/test.csv, .env, and local caches)
COPY src /app/src
COPY configs /app/configs
COPY results/validation /app/results/validation
COPY results/robustness /app/results/robustness
COPY reports /app/reports
COPY dashboard/model-server /app/dashboard/model-server

RUN mkdir -p /app/dashboard/model-server/model-cache && \
    adduser --disabled-password --gecos "" appuser && \
    chown -R appuser:appuser /app/dashboard/model-server/model-cache

USER appuser
WORKDIR /app/dashboard/model-server

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=10s --start-period=15s --retries=3 \
    CMD curl -fsS http://127.0.0.1:${PORT:-8000}/health || exit 1

# Single worker default: prevents duplicating transformer RAM across multiple Python processes
CMD ["sh", "-c", "uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8000} --workers 1"]
