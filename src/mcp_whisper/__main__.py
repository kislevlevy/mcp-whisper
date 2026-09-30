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


def _transcribe_cli(url: str, language: str, option: str) -> None:
    """Transcribe a video directly from the command line for testing."""
    import asyncio
    import json
    from .server import start_transcription, get_transcription

    print(f"Transcribing {url} (language={language}, option={option})...")

    async def wait_for_result():
        job = await start_transcription(url=url, language=language, return_option=option)
        while job.status in ("queued", "running"):
            await asyncio.sleep(1)
            job = await get_transcription(job.job_id, return_option=option)
        if job.status == "failed":
            raise RuntimeError(job.error)
        return job.result

    res = asyncio.run(wait_for_result())
    print(f"\n--- Engine: {res.engine_used} | Model: {res.model_used} | Lang: {res.language} ({res.language_source}) ---")

    if res.option_1_single_line:
        print("\n=== Option 1: Single Line of Text ===")
        print(res.option_1_single_line)

    if res.option_2_sentences:
        print("\n=== Option 2: Sentences (New line per sentence: [timestamp] text) ===")
        print(res.option_2_sentences)

    if res.option_3_segments:
        print("\n=== Option 3: Segments in JSON Format ===")
        print(json.dumps([s.model_dump() for s in res.option_3_segments], indent=2, ensure_ascii=False))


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
    transcribe_cmd.add_argument(
        "--option",
        default="2",
        choices=["1", "2", "3", "all", "single_line", "sentences", "segments"],
        help="Transcript return option (default: 2): 1 (single line), 2 ([timestamp] text), 3 (json segments), or all",
    )

    args = parser.parse_args(argv)

    try:
        if args.command == "serve":
            _serve()
        elif args.command == "warmup":
            _warmup()
        elif args.command == "transcribe":
            _transcribe_cli(args.url, args.lang, args.option)
        return 0
    except (ValueError, OSError, RuntimeError, KeyboardInterrupt) as exc:
        print(str(exc), file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
