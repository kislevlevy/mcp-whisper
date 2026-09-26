"""Environment-driven settings. Every knob has a working default."""

from __future__ import annotations

import os
import platform
from dataclasses import dataclass, field
from pathlib import Path


def _is_apple_silicon() -> bool:
    """Detect Apple Silicon (arm64 macOS)."""
    return platform.system() == "Darwin" and platform.machine() == "arm64"


def _default_engine() -> str:
    """Pick the fastest available engine for the current platform.

    On Apple Silicon Macs, mlx-whisper uses the Metal GPU for ~3-5x faster
    inference than CPU-only faster-whisper. On Linux / Intel Macs / Docker
    we fall back to faster-whisper (CTranslate2, int8 CPU).
    """
    if not _is_apple_silicon():
        return "faster-whisper"
    try:
        import mlx_whisper  # noqa: F401

        return "mlx-whisper"
    except ImportError:
        return "faster-whisper"


@dataclass(frozen=True)
class Settings:
    # Serving
    host: str = os.environ.get("HOST", "0.0.0.0")
    port: int = int(os.environ.get("PORT", "8000"))
    mcp_path: str = os.environ.get("MCP_PATH", "/mcp")
    log_level: str = os.environ.get("LOG_LEVEL", "INFO").upper()

    # Engine selection: "auto", "mlx-whisper", or "faster-whisper"
    engine: str = os.environ.get("WHISPER_ENGINE", "auto")

    # faster-whisper models (CTranslate2 format)
    fw_default_model: str = os.environ.get("FW_DEFAULT_MODEL", "large-v3-turbo")
    fw_hebrew_model: str = os.environ.get(
        "FW_HEBREW_MODEL", "ivrit-ai/whisper-large-v3-turbo-ct2"
    )

    # mlx-whisper models (MLX format)
    mlx_default_model: str = os.environ.get(
        "MLX_DEFAULT_MODEL", "mlx-community/whisper-large-v3-turbo"
    )
    mlx_hebrew_model: str = os.environ.get(
        "MLX_HEBREW_MODEL", "mlx-community/ivrit-ai-whisper-large-v3-mlx"
    )

    compute_type: str = os.environ.get("COMPUTE_TYPE", "int8")
    device: str = os.environ.get("DEVICE", "cpu")
    beam_size: int = int(os.environ.get("BEAM_SIZE", "5"))

    # Download
    download_dir: Path = field(
        default_factory=lambda: Path(os.environ.get("DOWNLOAD_DIR", "/tmp/yt_audio"))
    )

    # Model cache
    model_cache_dir: str = os.environ.get("MODEL_CACHE_DIR", "/models")

    @property
    def resolved_engine(self) -> str:
        """Return the actual engine name, resolving 'auto'."""
        if self.engine == "auto":
            return _default_engine()
        return self.engine


settings = Settings()
