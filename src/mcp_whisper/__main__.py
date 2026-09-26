"""CLI: mcp-whisper serve | warmup | transcribe"""

from __future__ import annotations

import argparse
import sys

from .config import settings


def _serve() -> None:
    import uvicorn
    from mcp.server.transport_security import TransportSecuritySettings

    from .server import mcp

    app = mcp.streamable_http_app(
        streamable_http_path=settings.mcp_path,
        json_response=True,
        stateless_http=True,
        transport_security=TransportSecuritySettings(
            enable_dns_rebinding_protection=False
        ),
    )

    engine = settings.resolved_engine
    print(
        f"mcp-whisper serving http://{settings.host}:{settings.port}{settings.mcp_path}  "
        f"(engine={engine}, fw_default={settings.fw_default_model}, "
        f"fw_hebrew={settings.fw_hebrew_model}, "
        f"mlx_default={settings.mlx_default_model}, "
        f"mlx_hebrew={settings.mlx_hebrew_model})",
        flush=True,
    )
    uvicorn.run(
        app,
        host=settings.host,
        port=settings.port,
        log_level=settings.log_level.lower(),
    )


def _warmup() -> None:
    """Pre-download faster-whisper default model into model cache directory (used in Docker build)."""
    print(f"Pre-downloading faster-whisper model '{settings.fw_default_model}' to {settings.model_cache_dir}...", flush=True)
    from faster_whisper import WhisperModel

    WhisperModel(
        settings.fw_default_model,
        device="cpu",
        compute_type=settings.compute_type,
        download_root=settings.model_cache_dir,
    )
    print("Warmup complete. Model cached successfully.", flush=True)


def _transcribe_cli(url: str, language: str) -> None:
    """Transcribe a video directly from the command line for testing."""
    import asyncio
    from .server import transcribe_video

    print(f"Transcribing {url} (language={language})...")
    res = asyncio.run(transcribe_video(url=url, language=language))
    print(f"\n--- Engine: {res.engine_used} | Model: {res.model_used} | Lang: {res.language} ({res.language_source}) ---")
    print("\n--- Sentences (Chunked) ---")
    print(res.text)
    print("\n--- Timestamped ---")
    print(res.timestamped_text)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="mcp-whisper",
        description="YouTube video transcription over MCP (Streamable HTTP)",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("serve", help="run the MCP server (Streamable HTTP)")
    sub.add_parser("warmup", help="download models to cache (used at Docker build time)")

    transcribe_cmd = sub.add_parser("transcribe", help="test transcription from CLI")
    transcribe_cmd.add_argument("url", help="YouTube video URL")
    transcribe_cmd.add_argument("--lang", default="auto", help="Language code or 'auto'")

    args = parser.parse_args(argv)

    try:
        if args.command == "serve":
            _serve()
        elif args.command == "warmup":
            _warmup()
        elif args.command == "transcribe":
            _transcribe_cli(args.url, args.lang)
        return 0
    except (ValueError, OSError, RuntimeError, KeyboardInterrupt) as exc:
        print(str(exc), file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
