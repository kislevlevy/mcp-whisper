"""Whisper transcription engine supporting faster-whisper and mlx-whisper.

On Apple Silicon (macOS arm64), mlx-whisper utilizes the Metal GPU for fast,
hardware-accelerated inference.
On Linux, AMD/Intel CPUs, and Docker, faster-whisper (CTranslate2) runs with
int8 quantization for high-performance cross-platform inference.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from .config import settings

logger = logging.getLogger(__name__)

# Module-level model cache for faster-whisper to avoid reloading models.
_fw_models: dict[str, Any] = {}


@dataclass
class TranscriptSegment:
    """A single sentence/segment with timing information."""

    start: float
    end: float
    text: str

    @property
    def timestamp(self) -> str:
        """Formatted timestamp [HH:MM:SS -> HH:MM:SS]."""
        s_h, s_m, s_s = int(self.start // 3600), int((self.start % 3600) // 60), self.start % 60
        e_h, e_m, e_s = int(self.end // 3600), int((self.end % 3600) // 60), self.end % 60
        return f"[{s_h:02d}:{s_m:02d}:{s_s:05.2f} -> {e_h:02d}:{e_m:02d}:{e_s:05.2f}]"

    @property
    def simple_timestamp(self) -> str:
        """Formatted start timestamp [HH:MM:SS] for Option 2."""
        h = int(self.start // 3600)
        m = int((self.start % 3600) // 60)
        s = int(self.start % 60)
        return f"[{h:02d}:{m:02d}:{s:02d}]"


@dataclass
class TranscriptResult:
    """Complete transcription result containing the 3 format options."""

    segments: list[TranscriptSegment] = field(default_factory=list)
    # Option 1: no segments, just one line of text
    single_line_text: str = ""
    # Option 2: just text where each sentence is on a new line: [HH:MM:SS] Huh?
    sentence_lines_text: str = ""
    # Option 3 is segments itself (in json format when serialized)
    text: str = ""
    timestamped_text: str = ""
    language: str | None = None
    language_probability: float | None = None
    duration: float | None = None
    engine_used: str = ""
    model_used: str = ""


def _split_into_sentences(text: str) -> list[str]:
    """Split text into sentences using common punctuation marks."""
    # Split by periods, exclamation, question marks (including Hebrew gershayim/sofpasug if any)
    parts = re.split(r"(?<=[.!?׃])\s+", text.strip())
    return [p.strip() for p in parts if p.strip()]


def _chunk_segments(raw_segments: list[dict[str, Any]]) -> list[TranscriptSegment]:
    """Process raw Whisper segments and ensure clean sentence-level chunks."""
    result: list[TranscriptSegment] = []

    for seg in raw_segments:
        start = float(seg.get("start", 0.0))
        end = float(seg.get("end", 0.0))
        text = str(seg.get("text", "")).strip()

        if not text:
            continue

        # If segment is relatively short or a single sentence, keep it as is
        sentences = _split_into_sentences(text)
        if len(sentences) <= 1 or (end - start) < 4.0:
            result.append(TranscriptSegment(start=start, end=end, text=text))
        else:
            # Distribute time proportionally across sentences
            total_chars = sum(len(s) for s in sentences) or 1
            duration = end - start
            cur_start = start
            for s in sentences:
                s_duration = (len(s) / total_chars) * duration
                cur_end = min(cur_start + s_duration, end)
                result.append(TranscriptSegment(start=cur_start, end=cur_end, text=s))
                cur_start = cur_end

    return result


def _transcribe_faster_whisper(
    audio_path: Path, model_id: str, language: str | None,
    progress_callback: Callable[[float], None] | None = None,
) -> TranscriptResult:
    """Transcribe using faster-whisper (CTranslate2 backend)."""
    from faster_whisper import WhisperModel

    if model_id not in _fw_models:
        logger.info(
            "Loading faster-whisper model '%s' (device=%s, compute_type=%s)",
            model_id,
            settings.device,
            settings.compute_type,
        )
        _fw_models[model_id] = WhisperModel(
            model_id,
            device=settings.device,
            compute_type=settings.compute_type,
            download_root=settings.model_cache_dir,
        )

    model = _fw_models[model_id]

    # Transcribe with VAD filter to cleanly isolate speech segments and eliminate silence
    segments_iter, info = model.transcribe(
        str(audio_path),
        beam_size=settings.beam_size,
        language=language,
        vad_filter=True,
        vad_parameters=dict(min_silence_duration_ms=500),
        word_timestamps=False,
    )

    raw_segments: list[dict[str, Any]] = []
    for seg in segments_iter:
        raw_segments.append({"start": seg.start, "end": seg.end, "text": seg.text})
        if progress_callback and info.duration > 0:
            progress_callback(min(99.0, max(0.0, 100.0 * seg.end / info.duration)))

    segments = _chunk_segments(raw_segments)
    single_line = " ".join(s.text for s in segments)
    sentence_lines = "\n".join(f"{s.simple_timestamp} {s.text}" for s in segments)
    timestamped = "\n".join(f"{s.timestamp} {s.text}" for s in segments)

    return TranscriptResult(
        segments=segments,
        single_line_text=single_line,
        sentence_lines_text=sentence_lines,
        text=sentence_lines,
        timestamped_text=timestamped,
        language=info.language,
        language_probability=info.language_probability,
        duration=info.duration,
        engine_used="faster-whisper (CTranslate2)",
        model_used=model_id,
    )


def _transcribe_mlx_whisper(
    audio_path: Path, model_id: str, language: str | None
) -> TranscriptResult:
    """Transcribe using mlx-whisper (Apple Silicon Metal GPU backend)."""
    import mlx_whisper

    logger.info(
        "Transcribing with mlx-whisper on Apple Silicon GPU '%s', model=%s, language=%s",
        audio_path,
        model_id,
        language or "auto",
    )

    kwargs: dict[str, Any] = {
        "path_or_hf_repo": model_id,
        "word_timestamps": False,
    }
    if language:
        kwargs["language"] = language

    raw_result = mlx_whisper.transcribe(str(audio_path), **kwargs)

    raw_segments = raw_result.get("segments", [])
    segments = _chunk_segments(raw_segments)
    single_line = " ".join(s.text for s in segments)
    sentence_lines = "\n".join(f"{s.simple_timestamp} {s.text}" for s in segments)
    timestamped = "\n".join(f"{s.timestamp} {s.text}" for s in segments)

    detected_lang = raw_result.get("language") or language

    return TranscriptResult(
        segments=segments,
        single_line_text=single_line,
        sentence_lines_text=sentence_lines,
        text=sentence_lines,
        timestamped_text=timestamped,
        language=detected_lang,
        language_probability=None,
        duration=segments[-1].end if segments else None,
        engine_used="mlx-whisper (Apple Silicon Metal GPU)",
        model_used=model_id,
    )


def transcribe(
    audio_path: Path, language: str | None = None,
    progress_callback: Callable[[float], None] | None = None,
) -> TranscriptResult:
    """Transcribe an audio file using the optimal engine for current platform.

    Args:
        audio_path: Path to the audio file (MP3, WAV, etc.)
        language: Language code ('he', 'en', 'es', etc.) or None / 'auto'.

    Returns:
        TranscriptResult containing sentence chunks, timing, and full text.
    """
    engine = settings.resolved_engine
    is_hebrew = language and language.lower().strip() in ("he", "hebrew", "iw")

    logger.info("Selected engine: %s (target language: %s)", engine, language or "auto")

    # If mlx-whisper is selected on Apple Silicon
    if engine == "mlx-whisper":
        try:
            model_id = settings.mlx_hebrew_model if is_hebrew else settings.mlx_default_model
            transcribe_lang = "he" if is_hebrew else (None if language in ("auto", None, "") else language.lower().strip())
            return _transcribe_mlx_whisper(audio_path, model_id, transcribe_lang)
        except Exception as exc:
            logger.warning(
                "mlx-whisper transcription failed (%s). Falling back to faster-whisper.",
                exc,
            )

    # Default / fallback engine: faster-whisper (CTranslate2)
    model_id = settings.fw_hebrew_model if is_hebrew else settings.fw_default_model
    transcribe_lang = "he" if is_hebrew else (None if language in ("auto", None, "") else language.lower().strip())
    return _transcribe_faster_whisper(audio_path, model_id, transcribe_lang, progress_callback)
