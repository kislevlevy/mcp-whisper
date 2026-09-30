# mcp-whisper

MCP Server for downloading YouTube video audio and transcribing it using Whisper Large V3 Turbo with sentence chunking, native Apple Silicon GPU acceleration, and ivrit-ai Hebrew model support.

Built using the Model Context Protocol (MCP 2.0 / `2026-07-28` protocol) over Streamable HTTP (`/mcp`), matching the architecture of [`mcp-docs`](https://github.com/kislev-opi/docs-mcp).

---

## Features

- **Models**:
  - **All Languages**: Whisper Large V3 Turbo (`large-v3-turbo`).
  - **Hebrew**: [ivrit-ai](https://huggingface.co/ivrit-ai) Whisper Large V3 Turbo fine-tuned for Hebrew speech recognition.
- **Cross-Platform Engine Resolution**:
  - **macOS (Apple Silicon M-Series)**: Automatically resolves to `mlx-whisper` to leverage the **Metal GPU** and unified memory for 3–5× faster transcription.
  - **Linux (AMD64 / ARM64), Intel Macs, & Docker**: Resolves to `faster-whisper` (CTranslate2) with `int8` quantization for cross-platform CPU/GPU performance.
- **Intelligent Sentence Chunking**:
  - Transcripts are split into sentence-level segments with timestamps (`[00:01:23 -> 00:01:28]`).
  - The transcript never resolves into a single long wall-of-text line.
- **YouTube Metadata Auto-Detection**:
  - When `language="auto"`, queries YouTube video metadata (`yt-dlp` format tracks and ASR auto-captions) to detect the original spoken language.
  - If Hebrew is detected, automatically switches to the `ivrit-ai` model.
  - Falls back to Whisper auto-detection if metadata is unavailable.
- **Docker Ready**:
  - Multi-stage Docker build matching `mcp-docs` (`uv:0.12`, `python:3.13-slim`, non-root `app` user, ffmpeg included).
  - Pre-bakes model weights into `/models` during build via `mcp-whisper warmup`.

---

## Tools: `start_transcription` and `get_transcription`

Transcription runs in a background worker. Tool calls return immediately, so a long
video does not have to finish within the tunnel's request deadline.

1. Call `start_transcription(url, language="auto", return_option="2")`.
2. Save the returned `job_id`. While status is `queued` or `running`, wait
   `poll_after_seconds` (15 seconds), then call
   `get_transcription(job_id, return_option="2")`.
3. When status is `completed`, the transcript is in `result`. If status is
   `failed`, inspect `error`; use `start_transcription(..., retry_failed=true)`
   for an intentional retry.

```json
{
  "job_id": "<job id returned by start_transcription>",
  "status": "running",
  "phase": "transcribing",
  "progress": 43.0,
  "poll_after_seconds": 15,
  "selected_option": "2",
  "result": null,
  "error": null
}
```

`progress` is the approximate percentage of audio processed by faster-whisper.
It is `null` during metadata lookup, download, and MLX inference. `phase` identifies
these stages; completion reports 100 percent. It is not a time estimate.

Equivalent YouTube watch, short, live, embed, and share URLs reuse the same job for
the same requested language and model configuration. Output format is independent
of the job: pass the desired `return_option` on each poll. Hebrew aliases are
normalized; `auto` and an explicit language are separate requests.

Only one job downloads/transcribes at a time, with at most eight running/queued
jobs combined. Completed and failed jobs are cached in memory for up to 24 hours,
with the oldest evicted above 64 finished jobs. Server restarts clear all jobs and
results. Run one server process/container; this queue is not shared across replicas.

`transcribe_video` remains as an alias for starting a job. **Its response has
changed:** callers must now poll and read the transcript from `result`.
Refresh your MCP client's tool list after deploying. The `mcp-whisper transcribe`
CLI still waits and prints the finished transcript.

### Start Parameters

| Name | Type | Default | Description |
| :--- | :--- | :--- | :--- |
| `url` | `string` | *(required)* | YouTube video URL (e.g. `https://www.youtube.com/watch?v=...`) |
| `language` | `string` | `"auto"` | `"auto"`, `"he"` / `"hebrew"`, or ISO 639-1 code (`"en"`, `"es"`, `"fr"`, etc.) |
| `return_option` | `string` | `"2"` | `"2"` (sentence lines - **default**), `"1"` (single line), `"3"` (JSON segments), or `"all"` |
| `retry_failed` | `boolean` | `false` | Start a new attempt only if the cached job failed |

### 3 Return Options

1. **Option 2 (`return_option="2"` or `"sentences"`) — DEFAULT**: Text where each sentence is on a new line prefixed with its timestamp: `[timestamp] text)`.
2. **Option 1 (`return_option="1"` or `"single_line"`)**: No segments, just one continuous line of text.
3. **Option 3 (`return_option="3"` or `"segments"`)**: Timestamped segments in JSON format (`[{"start": 0.0, "end": 2.5, "text": "..."}]`).
4. **All (`return_option="all"`)**: All 3 representations populated in the response object.

### Language Handling Logic

```mermaid
flowchart TD
    A["Background job from start_transcription"] --> B{"language == 'auto'?"}
    B -- Yes --> C["Inspect YouTube Metadata (yt-dlp)"]
    C --> D{"Language in metadata?"}
    D -- "Hebrew ('he')" --> E["Use ivrit-ai Whisper Large V3 Turbo (lang='he')"]
    D -- "Other ('en', 'es', ...)" --> F["Use Large V3 Turbo with detected lang"]
    D -- "Undetected" --> G["Use Large V3 Turbo with Whisper auto-detect"]
    B -- "Hebrew ('he' / 'hebrew')" --> E
    B -- "Specific language ('en', 'es', ...)" --> H["Use Large V3 Turbo with specified lang"]
```

### Completed `result` (`return_option="all"`)

```json
{
  "selected_option": "all",
  "option_1_single_line": "Welcome to this tutorial. In this video we are going to explore Whisper models. Let's get started.",
  "option_2_sentences": "[00:00:00] Welcome to this tutorial.\n[00:00:02] In this video we are going to explore Whisper models.\n[00:00:39] Let's get started.",
  "option_3_segments": [
    { "start": 0.0, "end": 2.5, "text": "Welcome to this tutorial." },
    { "start": 2.5, "end": 6.1, "text": "In this video we are going to explore Whisper models." },
    { "start": 39.0, "end": 41.2, "text": "Let's get started." }
  ],
  "text": "[00:00:00] Welcome to this tutorial.\n[00:00:02] In this video we are going to explore Whisper models.\n[00:00:39] Let's get started.",
  "language": "en",
  "language_source": "youtube_metadata",
  "engine_used": "mlx-whisper (Apple Silicon Metal GPU)",
  "model_used": "mlx-community/whisper-large-v3-turbo",
  "duration": 41.2
}
```

---

## Running the Server

### Option 1: Docker Compose (Recommended for Containers)

```bash
docker compose up -d --build
```

To deploy this update, run the build command above from the updated checkout on
the server. Compose recreates the container, stopping the old in-process work.
Stop the old ChatGPT retrying conversation and refresh/reconnect the MCP tools
before starting another transcription.

Check health:
```bash
curl http://localhost:8000/health
# {"status":"ok","engine":"faster-whisper"}
```

### Option 2: Local Run with Apple Silicon GPU Acceleration

On macOS with Apple Silicon:

```bash
# Install with Mac GPU extra
uv sync --extra mac

# Run the server
uv run mcp-whisper serve
```

The server automatically detects Apple Silicon and enables `mlx-whisper` for fast GPU transcription!

---

## Client Configuration

### VS Code

Add to `.vscode/mcp.json`:

```json
{
    "servers": {
        "mcp-whisper": {
            "type": "http",
            "url": "http://localhost:8000/mcp"
        }
    }
}
```

### Claude Desktop

Add to `claude_desktop_config.json`:

```json
{
  "mcpServers": {
    "mcp-whisper": {
      "url": "http://localhost:8000/mcp"
    }
  }
}
```

---

## Environment Variables

| Variable | Default | Description |
| :--- | :--- | :--- |
| `HOST` | `0.0.0.0` | Bind host address |
| `PORT` | `8000` | Bind port |
| `MCP_PATH` | `/mcp` | MCP endpoint path |
| `WHISPER_ENGINE` | `auto` | `auto`, `mlx-whisper`, or `faster-whisper` |
| `FW_DEFAULT_MODEL` | `large-v3-turbo` | Default faster-whisper model |
| `FW_HEBREW_MODEL` | `ivrit-ai/whisper-large-v3-turbo-ct2` | Hebrew faster-whisper model |
| `MLX_DEFAULT_MODEL`| `mlx-community/whisper-large-v3-turbo` | Default MLX model for Apple Silicon |
| `MLX_HEBREW_MODEL` | `mlx-community/ivrit-ai-whisper-large-v3-mlx` | Hebrew MLX model for Apple Silicon |
| `COMPUTE_TYPE` | `int8` | Quantization for faster-whisper |
| `DEVICE` | `cpu` | Device for faster-whisper (`cpu`, `cuda`) |
| `BEAM_SIZE` | `5` | faster-whisper beam size; set to `1` to favor CPU speed over beam-search accuracy |
