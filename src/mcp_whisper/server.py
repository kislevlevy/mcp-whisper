"""MCP server: YouTube video transcription tool, Streamable HTTP, stateless."""

from __future__ import annotations

from typing import Literal

from mcp.server import MCPServer
from pydantic import BaseModel, Field

from .config import settings
from .jobs import Job, jobs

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
        "Transcribe YouTube videos using background jobs. Call start_transcription once, "
        "then get_transcription with its job_id and the desired return_option. "
        "When queued or running, wait poll_after_seconds before checking again; "
        "do not start another job. Completed responses contain result; failed responses "
        "contain error. Retry a failed job only with retry_failed=true. "
        "transcribe_video is a compatibility alias that also returns a job response. "
        "Return options: '1' single line, '2' timestamped sentence lines (default), "
        "'3' JSON segments, 'all' all formats. Auto language checks YouTube metadata "
        "before Whisper detection. Hebrew uses ivrit-ai. Jobs expire on server restart "
        "or cache eviction."
    ),
)


class TranscriptionJob(BaseModel):
    job_id: str
    status: Literal["queued", "running", "completed", "failed"]
    phase: str = Field(description="Current stage: queued, detecting_language, downloading, transcribing, completed, or failed.")
    progress: float | None = Field(default=None, description="Approximate audio percentage processed, 0–100; null when unavailable (including MLX).")
    poll_after_seconds: int | None = None
    selected_option: str
    result: TranscriptionResult | None = None
    error: str | None = None


def _option(value: str) -> str:
    aliases = {
        "1": "1", "single_line": "1", "single": "1", "one_line": "1",
        "2": "2", "sentences": "2", "sentence_lines": "2", "lines": "2",
        "3": "3", "segments": "3", "json": "3", "all": "all",
    }
    try:
        return aliases[str(value).strip().lower()]
    except KeyError:
        raise ValueError("return_option must be '1', '2', '3', or 'all'.") from None


def _response(job: Job, option: str) -> TranscriptionJob:
    result = None
    if job.result is not None:
        transcript = job.result
        op1 = transcript.single_line_text if option in ("1", "all") else None
        op2 = transcript.sentence_lines_text if option in ("2", "all") else None
        result = TranscriptionResult(
            selected_option=option,
            option_1_single_line=op1,
            option_2_sentences=op2,
            option_3_segments=[SegmentInfo(start=s.start, end=s.end, text=s.text)
                               for s in transcript.segments] if option in ("3", "all") else None,
            text=op1 if option == "1" else op2,
            language=transcript.language,
            language_source=job.language_source,
            engine_used=transcript.engine_used,
            model_used=transcript.model_used,
            duration=transcript.duration,
        )
    return TranscriptionJob(
        job_id=job.job_id, status=job.status, phase=job.phase, progress=job.progress,
        poll_after_seconds=15 if job.status in ("queued", "running") else None,
        selected_option=option, result=result, error=job.error,
    )


@mcp.tool()
async def start_transcription(
    url: str,
    language: str = "auto",
    return_option: str = "2",
    retry_failed: bool = False,
) -> TranscriptionJob:
    """Queue a YouTube transcription and immediately return its job_id and status.

    Repeated requests for the same video/language/model reuse the job or cached
    result, regardless of output format. Only one video is processed at a time.
    Poll get_transcription(job_id, return_option) after poll_after_seconds until
    completed or failed. Pass the same return_option to polling calls.

    language: 'auto' (metadata then Whisper), 'he'/'hebrew', or an ISO language code.
    return_option: '1' single line, '2' timestamped sentences, '3' segments, or 'all'.
    retry_failed: explicitly create a new attempt if the previous attempt failed.
    """
    option = _option(return_option)
    return _response(jobs.start(url, language, retry_failed), option)


@mcp.tool()
async def get_transcription(job_id: str, return_option: str = "2") -> TranscriptionJob:
    """Return job status immediately, or the finished transcript in result.

    For queued/running jobs, wait poll_after_seconds before polling again.
    progress is approximate and may be null; phase always identifies the stage.
    Failed jobs include error. Unknown/expired IDs require starting again.
    return_option: '1' single line, '2' timestamped sentences, '3' segments, or 'all'.
    Results are cached for up to 24 hours (64 finished jobs) in this server process.
    """
    option = _option(return_option)
    return _response(jobs.get(job_id), option)


@mcp.tool()
async def transcribe_video(
    url: str, language: str = "auto", return_option: str = "2",
) -> TranscriptionJob:
    """Compatibility alias for start_transcription; returns a job immediately.

    This no longer waits for a full transcript. Poll get_transcription with the
    returned job_id and desired return_option after poll_after_seconds.
    """
    return await start_transcription(url, language, return_option)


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
