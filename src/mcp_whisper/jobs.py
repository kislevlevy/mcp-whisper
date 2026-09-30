"""Process-local transcription queue, independent of MCP request lifetimes."""

from __future__ import annotations

import logging
import re
import time
from dataclasses import dataclass, replace
from queue import Queue
from threading import Lock, Thread
from urllib.parse import parse_qs, urlparse
from uuid import uuid4

from .config import settings
from .downloader import cleanup_audio, detect_video_language, download_audio, normalize_url
from .transcriber import TranscriptResult, transcribe

logger = logging.getLogger(__name__)


def canonical_video_url(url: str) -> str:
    """Identify a single YouTube video without making a network request."""
    parsed = urlparse(normalize_url(url))
    host = (parsed.hostname or "").lower()
    parts = parsed.path.strip("/").split("/")
    video_id = ""
    if parsed.scheme not in ("http", "https"):
        raise ValueError("Provide an http(s) YouTube video URL.")
    if host in ("youtu.be", "www.youtu.be"):
        video_id = parts[0]
    elif host in ("youtube.com", "www.youtube.com", "m.youtube.com", "music.youtube.com"):
        if parsed.path == "/watch":
            video_id = parse_qs(parsed.query).get("v", [""])[0]
        elif len(parts) == 2 and parts[0] in ("shorts", "embed", "live"):
            video_id = parts[1]
    if not re.fullmatch(r"[A-Za-z0-9_-]{11}", video_id):
        raise ValueError("Provide a YouTube URL for one video, not a playlist or channel.")
    return f"https://www.youtube.com/watch?v={video_id}"


def normalize_language(language: str | None) -> str:
    language = (language or "auto").strip().lower() or "auto"
    return "he" if language in ("hebrew", "iw") else language


@dataclass
class Job:
    job_id: str
    key: tuple
    url: str
    language: str
    status: str = "queued"
    phase: str = "queued"
    progress: float | None = None
    result: TranscriptResult | None = None
    language_source: str = "whisper_detected"
    error: str | None = None
    finished_at: float | None = None


class JobManager:
    """One daemon worker, bounded queue, and a bounded 24-hour result cache.

    Only terminal jobs are evicted. All state is protected by one lock; no
    network, inference, or formatting work happens while holding it.
    """

    def __init__(self, max_active: int = 8, max_cached: int = 64, cache_ttl: float = 86400):
        self.max_active = max_active
        self.max_cached = max_cached
        self.cache_ttl = cache_ttl
        self._lock = Lock()
        self._jobs: dict[str, Job] = {}
        self._keys: dict[tuple, str] = {}
        self._queue: Queue[Job | None] = Queue()
        self._worker: Thread | None = None
        self._closed = False

    def _prune(self) -> None:
        terminal = sorted(
            (job for job in self._jobs.values() if job.finished_at is not None),
            key=lambda job: job.finished_at,
        )
        now = time.monotonic()
        for index, job in enumerate(terminal):
            if now - job.finished_at >= self.cache_ttl or index < len(terminal) - self.max_cached:
                self._jobs.pop(job.job_id)
                if self._keys.get(job.key) == job.job_id:
                    self._keys.pop(job.key)

    def start(self, url: str, language: str = "auto", retry_failed: bool = False) -> Job:
        url = canonical_video_url(url)
        language = normalize_language(language)
        # Include both models for auto language detection and MLX's CPU fallback.
        key = (url, language, settings.engine, settings.fw_default_model,
               settings.fw_hebrew_model, settings.mlx_default_model,
               settings.mlx_hebrew_model, settings.device, settings.compute_type,
               settings.beam_size)
        with self._lock:
            if self._closed:
                raise RuntimeError("Transcription worker is shutting down.")
            self._prune()
            existing = self._jobs.get(self._keys.get(key))
            if existing and not (retry_failed and existing.status == "failed"):
                return replace(existing)
            active = sum(job.status in ("queued", "running") for job in self._jobs.values())
            if active >= self.max_active:
                raise ValueError("Transcription queue is full. Poll existing jobs and try again later.")
            if self._worker is None:
                self._worker = Thread(target=self._run, name="transcription-worker", daemon=True)
                self._worker.start()
            job = Job(uuid4().hex, key, url, language)
            self._jobs[job.job_id] = job
            self._keys[key] = job.job_id
            self._queue.put_nowait(job)
            return replace(job)

    def get(self, job_id: str) -> Job:
        with self._lock:
            self._prune()
            if job_id not in self._jobs:
                raise ValueError("Unknown or expired job_id. Start the transcription again.")
            return replace(self._jobs[job_id])

    def close(self) -> None:
        """Stop accepting jobs; the daemon never delays process termination."""
        with self._lock:
            self._closed = True
            self._queue.put_nowait(None)

    def _update(self, job: Job, **changes) -> None:
        with self._lock:
            for name, value in changes.items():
                setattr(job, name, value)

    def _run(self) -> None:
        while (job := self._queue.get()) is not None:
            audio_path = None
            try:
                self._update(job, status="running", phase="detecting_language")
                language = None if job.language == "auto" else job.language
                source = "user_specified"
                if language is None:
                    try:
                        language = detect_video_language(job.url)
                    except Exception:
                        logger.warning("Metadata detection failed; using Whisper detection", exc_info=True)
                    language = normalize_language(language) if language else None
                    source = "youtube_metadata" if language else "whisper_detected"
                self._update(job, phase="downloading", language_source=source)
                audio_path = download_audio(job.url)
                self._update(job, phase="transcribing")
                result = transcribe(
                    audio_path, language,
                    progress_callback=lambda percent: self._update(job, progress=percent),
                )
                self._update(job, result=result, status="completed", phase="completed",
                             progress=100.0, finished_at=time.monotonic())
            except Exception as exc:
                logger.exception("Transcription job %s failed", job.job_id)
                self._update(job, status="failed", phase="failed", error=str(exc),
                             finished_at=time.monotonic())
            finally:
                if audio_path is not None:
                    cleanup_audio(audio_path)
                with self._lock:
                    self._prune()
                self._queue.task_done()


jobs = JobManager()
