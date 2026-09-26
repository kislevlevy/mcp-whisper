# syntax=docker/dockerfile:1

# ---------- build: deps + Whisper models baked in ----------
FROM python:3.13-slim AS builder

COPY --from=ghcr.io/astral-sh/uv:0.12 /uv /bin/uv

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never

WORKDIR /app

# Dependencies first so edits to src/ don't re-resolve the environment
COPY pyproject.toml uv.lock README.md ./
RUN uv sync --frozen --no-dev --no-install-project

COPY src ./src
RUN uv sync --frozen --no-dev

# Download default Whisper model into the image. The runtime container then needs no
# model download on startup, and the first query runs immediately.
ENV MODEL_CACHE_DIR=/models
RUN /app/.venv/bin/mcp-whisper warmup

# ---------- runtime ----------
FROM python:3.13-slim

# ffmpeg is required by yt-dlp for audio extraction and conversion to MP3.
RUN apt-get update \
    && apt-get install -y --no-install-recommends ffmpeg \
    && rm -rf /var/lib/apt/lists/* \
    && groupadd -r app && useradd -r -g app -d /app app

COPY --from=builder /app/.venv /app/.venv
COPY --from=builder /models /models
COPY src /app/src

ENV PATH=/app/.venv/bin:$PATH \
    PYTHONUNBUFFERED=1 \
    MODEL_CACHE_DIR=/models \
    DOWNLOAD_DIR=/tmp/yt_audio \
    HOST=0.0.0.0 \
    PORT=8000

# /models and /tmp/yt_audio must be writable by the runtime app user
RUN mkdir -p /tmp/yt_audio /models && chown -R app:app /tmp/yt_audio /app /models

USER app
WORKDIR /app
EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=10s --start-period=15s --retries=3 \
    CMD ["python", "-c", "import urllib.request as u,sys; sys.exit(0 if u.urlopen('http://127.0.0.1:8000/health',timeout=8).status==200 else 1)"]

ENTRYPOINT ["mcp-whisper"]
CMD ["serve"]
