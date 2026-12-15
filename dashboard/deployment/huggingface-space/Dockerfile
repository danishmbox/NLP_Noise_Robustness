# Hugging Face Docker Space Template for FastAPI Model Inference Server
# Hugging Face Spaces expose port 7860 by default.
# Build context must include repository root (src/, configs/, results/, reports/, dashboard/model-server/).

FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    APP_ENV=production \
    HOST=0.0.0.0 \
    PORT=7860 \
    MODEL_DEVICE=cpu \
    MAX_CACHED_TRANSFORMERS=1 \
    MAX_CONCURRENT_INFERENCES=1 \
    HF_CACHE_DIR=/home/user/model-cache

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
    && rm -rf /var/lib/apt/lists/*

COPY dashboard/model-server/requirements.txt /app/dashboard/model-server/requirements.txt
RUN pip install --upgrade pip && \
    pip install --index-url https://download.pytorch.org/whl/cpu "torch>=2.4.0,<3.0.0" && \
    pip install -r /app/dashboard/model-server/requirements.txt

COPY src /app/src
COPY configs /app/configs
COPY results/validation /app/results/validation
COPY results/robustness /app/results/robustness
COPY reports /app/reports
COPY dashboard/model-server /app/dashboard/model-server

# Hugging Face Spaces run containers as UID 1000
RUN useradd -m -u 1000 user && \
    mkdir -p /home/user/model-cache && \
    chown -R user:user /app /home/user/model-cache

USER user
WORKDIR /app/dashboard/model-server

EXPOSE 7860

HEALTHCHECK --interval=30s --timeout=10s --start-period=20s --retries=3 \
    CMD curl -fsS http://127.0.0.1:7860/health || exit 1

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "7860", "--workers", "1"]
