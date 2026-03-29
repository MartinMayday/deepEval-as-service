# DeepEval Service — containerized LLM evaluation with provider freedom.
# Builds DeepEval 3.8+ with FastAPI wrapper, provider router,
# and config-driven judge model switching.

FROM python:3.12-slim

WORKDIR /app

# Install system deps for healthcheck + deepeval extras
RUN apt-get update && \
    apt-get install -y --no-install-recommends curl && \
    rm -rf /var/lib/apt/lists/*

# Install Python deps — deepeval[all] brings in every metric dependency
RUN pip install --no-cache-dir \
    'deepeval>=3.8,<4.0' \
    fastapi \
    uvicorn[standard] \
    httpx \
    pyyaml \
    litellm

# Copy service code
COPY deepeval_service.py .
COPY provider_router.py .
COPY models/ ./models/

# Config is mounted via volume (read-only), but ensure dir exists
RUN mkdir -p /app/config /data/evals /data/tests

# DeepEval cache dir — keeps .deepeval out of mounted volumes
ENV DEEPEVAL_CACHE_DIR=/data/.deepeval

EXPOSE 8900

HEALTHCHECK --interval=30s --timeout=10s --retries=3 \
    CMD curl -f http://localhost:8900/health || exit 1

CMD ["uvicorn", "deepeval_service:app", "--host", "0.0.0.0", "--port", "8900"]
