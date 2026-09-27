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
    selected_option: str = Field(
        description="The return option selected: '1' (single line), '2' (timestamped sentence lines), '3' (json segments), or 'all'."
    )
    option_1_single_line: str | None = Field(
        default=None,
        description="Option 1: No segments, just one continuous line of text.",
    )
    option_2_sentences: str | None = Field(
        default=None,
        description="Option 2: Just text where each sentence is in a new line formatted like [timestamp] text",
    )
    option_3_segments: list[SegmentInfo] | None = Field(
        default=None,
        description="Option 3: Segments in JSON format (timestamped list with start, end, and text).",
    )
    text: str | None = Field(
        default=None,
        description="Convenience field containing the primary transcript text for the selected option.",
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
        "with a YouTube URL, optionally a language, and return_option ('1', '2', '3', or 'all'). "
        "Option 1: no segments just one line of text. "
        "Option 2: each sentence on a new line prefixed with [HH:MM:SS] (e.g. [timestamp] text). "
        "Option 3: segments in JSON format. "
        "If language is 'auto', checks YouTube metadata first. Uses Whisper Large V3 Turbo "
        "for all languages, and ivrit-ai Large V3 Turbo for Hebrew. Fast GPU acceleration "
        "on Apple Silicon via MLX, and cross-platform CPU/GPU inference via faster-whisper."
    ),
)


@mcp.tool()
async def transcribe_video(
    url: str,
    language: str = "auto",
    return_option: str = "2",
) -> TranscriptionResult:
    """Download and transcribe a YouTube video with 3 transcript return options.

    Args:
        url: YouTube video URL (e.g. https://www.youtube.com/watch?v=...).
        language: Language of the video:
            - "auto": Checks YouTube metadata first (original audio track, default track,
                      or ASR auto-captions). If detected, uses that language; otherwise
                      falls back to Whisper auto-detection with the default model.
            - "he" or "hebrew": Hebrew. Uses ivrit-ai Whisper Large V3 Turbo model.
            - Any ISO 639-1 code (e.g. "en", "es", "fr", "ja", "de"): Uses default
                      Whisper Large V3 Turbo model with the specified language.
        return_option: Transcript return format:
            - "2" (or "sentences") (DEFAULT): Option 2 - text where each sentence is in a new line
                                    like [timestamp] text
            - "1" (or "single_line"): Option 1 - no segments, just one line of text.
            - "3" (or "segments"): Option 3 - segments in JSON format ([{"start", "end", "text"}]).
            - "all": Returns all 3 format options populated in the response.

    Returns:
        TranscriptionResult containing the requested format options, language info,
        and engine/model used.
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

        opt = str(return_option).strip().lower()
        include_1 = opt in ("1", "single_line", "single", "one_line", "all")
        include_2 = opt in ("2", "sentences", "sentence_lines", "lines", "all")
        include_3 = opt in ("3", "segments", "json", "all")

        op1 = result.single_line_text if include_1 else None
        op2 = result.sentence_lines_text if include_2 else None
        op3 = (
            [
                SegmentInfo(start=seg.start, end=seg.end, text=seg.text)
                for seg in result.segments
            ]
            if include_3
            else None
        )

        # Primary text field according to selected option
        primary_text = op1 if opt in ("1", "single_line", "single", "one_line") else op2

        return TranscriptionResult(
            selected_option=return_option,
            option_1_single_line=op1,
            option_2_sentences=op2,
            option_3_segments=op3,
            text=primary_text,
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
