"""YouTube audio downloader using yt-dlp."""

from __future__ import annotations

import logging
import re
from pathlib import Path

import yt_dlp

from .config import settings

logger = logging.getLogger(__name__)


def normalize_url(url: str) -> str:
    """Clean and normalize a YouTube URL.

    Strips shell backslash escapes (e.g. \\?, \\=, \\& from zsh/bash auto-escaping),
    surrounding quotes, and whitespace.
    """
    clean = url.strip().strip("'\"")
    clean = clean.replace(r"\?", "?").replace(r"\=", "=").replace(r"\&", "&")
    clean = re.sub(r"\\([?=&/#])", r"\1", clean)
    return clean


def download_audio(url: str) -> Path:
    """Download audio from a YouTube URL as an MP3 file.

    Returns the path to the downloaded MP3 file.
    """
    clean_url = normalize_url(url)
    settings.download_dir.mkdir(parents=True, exist_ok=True)

    output_template = str(settings.download_dir / "%(id)s.%(ext)s")

    ydl_opts: dict = {
        "format": "bestaudio/best",
        "outtmpl": output_template,
        "postprocessors": [
            {
                "key": "FFmpegExtractAudio",
                "preferredcodec": "mp3",
                "preferredquality": "192",
            }
        ],
        "noplaylist": True,
        "socket_timeout": 30,
        "quiet": True,
        "no_warnings": True,
    }

    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        info = ydl.extract_info(clean_url, download=True)
        if not info:
            raise ValueError(f"Could not extract info from URL: {url}")

        # If yt-dlp returned a playlist/tab (e.g. feed/recommended due to invalid URL)
        if info.get("_type") == "playlist" or ("entries" in info and info["entries"]):
            entry = next((e for e in info.get("entries", []) if e), None)
            if entry and "id" in entry:
                video_id = entry["id"]
            else:
                raise ValueError(
                    f"The URL resolved to a playlist or tab with no playable video: {clean_url}"
                )
        else:
            video_id = info.get("id")

        if not video_id or video_id == "recommended":
            raise ValueError(
                f"Invalid video URL or redirected to feed: {clean_url}"
            )

        # Check requested_downloads first (set by yt-dlp postprocessor)
        audio_path = None
        req_downloads = info.get("requested_downloads")
        if req_downloads and isinstance(req_downloads, list):
            fp = req_downloads[0].get("filepath")
            if fp and Path(fp).exists():
                audio_path = Path(fp)

        # Fallback to standard template path
        if audio_path is None or not audio_path.exists():
            audio_path = settings.download_dir / f"{video_id}.mp3"

        if not audio_path.exists():
            raise FileNotFoundError(
                f"Download completed but audio file not found at {audio_path}"
            )

        logger.info("Downloaded audio: %s (%s)", audio_path, info.get("title", ""))
        return audio_path


def detect_video_language(url: str) -> str | None:
    """Try to detect the video language from YouTube metadata.

    Returns a language code (e.g. 'en', 'he', 'ja') or None if undetectable.
    Uses a multi-layered detection strategy:
      1. Original audio track (language_preference=10)
      2. Default audio track (language_preference=5)
      3. Top-level language field from yt-dlp
      4. ASR auto-caption original language (*-orig key)
    """
    clean_url = normalize_url(url)
    ydl_opts: dict = {
        "noplaylist": True,
        "socket_timeout": 30,
        "quiet": True,
        "no_warnings": True,
        "skip_download": True,
    }

    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        info = ydl.extract_info(clean_url, download=False)

        original_audio_lang: str | None = None
        default_audio_lang: str | None = None

        # 1. Inspect audio format streams for explicit language tags.
        for f in info.get("formats", []):
            if f.get("acodec") == "none":
                continue
            lang = f.get("language")
            pref = f.get("language_preference")
            note = (f.get("format_note") or "").lower()

            if pref == 10 or "original" in note:
                original_audio_lang = lang
            elif (pref == 5 or "(default)" in note) and not default_audio_lang:
                default_audio_lang = lang

        if original_audio_lang:
            # Strip regional suffix for Whisper compatibility (e.g. en-US -> en).
            code = original_audio_lang.split("-")[0]
            logger.info("Detected language from original audio track: %s", code)
            return code

        if default_audio_lang:
            code = default_audio_lang.split("-")[0]
            logger.info("Detected language from default audio track: %s", code)
            return code

        # 2. Try the top-level language field set by yt-dlp.
        lang = info.get("language")
        if lang:
            code = lang.split("-")[0]
            logger.info("Detected language from metadata: %s", code)
            return code

        # 3. Fallback: infer from ASR auto-generated captions.
        # yt-dlp marks the original spoken language with a *-orig suffix.
        auto_captions = info.get("automatic_captions", {})
        for lang_code in auto_captions:
            if lang_code.endswith("-orig"):
                code = lang_code.removesuffix("-orig")
                logger.info("Detected language from ASR captions: %s", code)
                return code

        # 4. Last resort: check for any short language code in auto-captions.
        for lang_code in auto_captions:
            if len(lang_code) <= 3 and lang_code != "live_chat":
                logger.info("Detected language from auto-caption key: %s", lang_code)
                return lang_code

    return None


def cleanup_audio(path: Path) -> None:
    """Remove a downloaded audio file."""
    try:
        path.unlink(missing_ok=True)
    except OSError:
        logger.warning("Failed to clean up audio file: %s", path)
