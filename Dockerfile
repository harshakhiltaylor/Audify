# ── Stage 1: build the React frontend ─────────────────────────────────────────
FROM node:24-slim AS frontend
WORKDIR /frontend
COPY frontend/package.json frontend/package-lock.json ./
RUN npm ci --no-audit --no-fund
COPY frontend/ ./
RUN npm run build

# ── Stage 2: install Python dependencies (pesq needs a C compiler) ────────────
FROM python:3.11-slim AS python-deps
RUN apt-get update && apt-get install -y --no-install-recommends build-essential \
 && rm -rf /var/lib/apt/lists/*
COPY backend/requirements.txt .
RUN pip install --no-cache-dir --prefix=/install -r requirements.txt

# ── Stage 3: runtime ──────────────────────────────────────────────────────────
FROM python:3.11-slim
ENV PYTHONUNBUFFERED=1 \
    TF_CPP_MIN_LOG_LEVEL=2 \
    MPLCONFIGDIR=/srv/cache/matplotlib \
    NUMBA_CACHE_DIR=/srv/cache/numba \
    NUMBA_CPU_NAME=generic \
    NUMBA_CPU_FEATURES="" \
    FRONTEND_DIR=/srv/frontend
RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg \
 && rm -rf /var/lib/apt/lists/*
COPY --from=python-deps /install /usr/local
WORKDIR /srv/backend
COPY backend/saved_models ./saved_models
COPY backend/app ./app
# Ship compiled audio code in the image, so a cold start does not compile it.
# The generic CPU target above keeps the cache valid on any host.
RUN python -m app.warmup
COPY --from=frontend /frontend/build /srv/frontend
EXPOSE 80
CMD ["sh", "-c", "exec uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-80}"]
