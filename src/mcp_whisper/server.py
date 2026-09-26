"""MCP server: YouTube video transcription tool, Streamable HTTP, stateless."""

from __future__ import annotations

import logging

import anyio.to_thread
from mcp.server import MCPServer
from pydantic import BaseModel, Field

from .config import settings
from .downloader import cleanup_audio, detect_video_language, download_audio
from .transcriber import transcribe, TranscriptSegment

logger = logging.getLogger(__name__)

HEALTH_PATH = "/health"


# ---------------------------------------------------------------- result models


class SegmentInfo(BaseModel):
    start: float = Field(description="Segment start time in seconds.")
    end: float = Field(description="Segment end time in seconds.")
    text: str = Field(description="Transcribed sentence text.")


class TranscriptionResult(BaseModel):
    text: str = Field(
        description="Full transcript formatted with one sentence per line to prevent long run-on lines."
    )
    timestamped_text: str = Field(
        description="Transcript formatted with [HH:MM:SS -> HH:MM:SS] timestamps for each sentence."
    )
    segments: list[SegmentInfo] = Field(
        description="List of timestamped sentence segments."
    )
    language: str | None = Field(
        default=None, description="Language used/detected for transcription."
    )
    language_source: str = Field(
        description="Source of language identification: 'youtube_metadata', 'user_specified', or 'whisper_detected'."
    )
    engine_used: str = Field(
        description="Engine used: 'mlx-whisper (Apple Silicon Metal GPU)' or 'faster-whisper (CTranslate2)'."
    )
    model_used: str = Field(
        description="Whisper model identifier used for transcription."
    )
    duration: float | None = Field(
        default=None, description="Audio duration in seconds."
    )


# ---------------------------------------------------------------- server

mcp = MCPServer(
    "whisper",
    title="YouTube Video Transcriber",
    version="0.1.0",
    instructions=(
        "Transcribe YouTube videos to text using Whisper. Call transcribe_video "
        "with a YouTube URL and optionally a language. If language is 'auto', "
        "the tool checks YouTube metadata first. Uses Whisper Large V3 Turbo for "
        "all languages, and ivrit-ai Large V3 Turbo for Hebrew. Fast GPU acceleration "
        "on Apple Silicon via MLX, and cross-platform CPU/GPU inference via faster-whisper."
    ),
)


@mcp.tool()
async def transcribe_video(
    url: str,
    language: str = "auto",
) -> TranscriptionResult:
    """Download and transcribe a YouTube video, returning a sentence-chunked transcript.

    Args:
        url: YouTube video URL (e.g. https://www.youtube.com/watch?v=...).
        language: Language of the video:
            - "auto": Checks YouTube metadata first (original audio track, default track,
                      or ASR auto-captions). If detected, uses that language; otherwise
                      falls back to Whisper auto-detection with the default model.
            - "he" or "hebrew": Hebrew. Uses ivrit-ai Whisper Large V3 Turbo model.
            - Any ISO 639-1 code (e.g. "en", "es", "fr", "ja", "de"): Uses default
                      Whisper Large V3 Turbo model with the specified language.

    Returns:
        TranscriptionResult containing chunked sentences, timestamps, language info,
        and the engine/model used.
    """
    lang_clean = (language or "auto").strip().lower()
    target_language: str | None = None
    language_source = "user_specified"

    if lang_clean in ("auto", ""):
        # Check YouTube metadata first
        detected = await anyio.to_thread.run_sync(lambda: detect_video_language(url))
        if detected:
            target_language = detected.strip().lower()
            language_source = "youtube_metadata"
            logger.info("Language detected from YouTube metadata: %s", target_language)
        else:
            target_language = None  # let Whisper auto-detect
            language_source = "whisper_detected"
            logger.info("Language not in metadata, will use Whisper auto-detection")
    else:
        target_language = lang_clean
        language_source = "user_specified"

    # Download YouTube audio
    audio_path = await anyio.to_thread.run_sync(lambda: download_audio(url))

    try:
        # Transcribe audio with chunked sentences and appropriate model
        result = await anyio.to_thread.run_sync(
            lambda: transcribe(audio_path, target_language)
        )

        return TranscriptionResult(
            text=result.text,
            timestamped_text=result.timestamped_text,
            segments=[
                SegmentInfo(start=seg.start, end=seg.end, text=seg.text)
                for seg in result.segments
            ],
            language=result.language or target_language,
            language_source=language_source,
            engine_used=result.engine_used,
            model_used=result.model_used,
            duration=result.duration,
        )
    finally:
        # Clean up temporary audio file
        cleanup_audio(audio_path)


@mcp.custom_route(HEALTH_PATH, methods=["GET"])
async def health(_request):  # noqa: ANN001 - starlette Request
    from starlette.responses import JSONResponse

    return JSONResponse(
        {
            "status": "ok",
            "engine": settings.resolved_engine,
        },
        status_code=200,
    )
