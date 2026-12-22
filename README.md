# VoxCPM2 API


<a href="https://shiftbloom.studio"><img src="https://shiftbloom.studio/badge/bloom.svg" alt="shiftbloom studio - every commit helps something bloom."></a>

[![Release](https://img.shields.io/github/v/release/shiftbloom-studio/voxcpm2-api)](https://github.com/shiftbloom-studio/voxcpm2-api/releases)

Production-ready FastAPI and WebSocket service for [VoxCPM2](https://huggingface.co/openbmb/VoxCPM2), grown in the open - deploy it anywhere, fork it, improve it:

- REST synthesis via `/v1/speech`
- OpenAI-compatible synthesis via `/v1/audio/speech`
- streaming synthesis via `/v1/stream`
- optional transcription via `/v1/transcribe`
- Linux CUDA auto-selection for `nano-vllm-voxcpm`
- official `voxcpm` backend support for prompt and reference audio
- macOS Apple Silicon compatibility patches for VoxCPM2 CPU inference
- a matching Tauri desktop client released alongside the API

## Release Artifacts

Every tagged release publishes these artifacts (API wheel, compatibility wheel, macOS API bundle, and the desktop app as ZIP and DMG):

- `voxcpm2_api-<version>-py3-none-any.whl`
  The API package with FastAPI, WebSocket endpoints, Docker support, and the built-in compatibility layer.
- `voxcpm2_compat-<version>-py3-none-any.whl`
  The standalone compatibility wrapper for custom Python integrations that need the macOS and CPU safety patches without the API service.
- `voxcpm2_api_macos-<tag>-<arch>.tar.gz`
  A standalone macOS embedded API bundle for local packaging or custom launchers.
- `VoxCPM2-ui-macos-<tag>-<arch>.zip`
  The macOS `.app` bundle for the Tauri desktop client.
- `VoxCPM2-ui-macos-<tag>-<arch>.dmg`
  The drag-and-drop macOS installer for the desktop client.

## Installation

Python 3.10 or newer is required. Optional extras: `voxcpm` (official backend), `nanovllm` (Linux CUDA), `asr` (`/v1/transcribe` via faster-whisper), `all`, and `dev` (tests and packaging).

### From PyPI

```bash
pip install "voxcpm2-api[voxcpm]"
```

If you only want the compatibility wrapper for your own VoxCPM2 code:

```bash
pip install voxcpm2-compat
```

Wheels and sdists are also attached to every
[GitHub release](https://github.com/shiftbloom-studio/voxcpm2-api/releases).

### From source

```bash
python3 -m venv .venv
. .venv/bin/activate
pip install -e ".[dev,voxcpm]"
cp .env.example .env
voxcpm2-api
```

The helper scripts do the same:

```bash
./scripts/bootstrap.sh
./scripts/run-dev.sh
```

### Docker

The default Docker image now installs the official `voxcpm` backend automatically.

```bash
cp .env.example .env
docker compose up --build
```

Compose publishes the port on `127.0.0.1` only. To reach the API from other machines, change the
port mapping and set `VOXCPM2_API_KEY`.

## Backend Strategy

The service keeps one API surface and swaps runtimes underneath it:

- Linux + NVIDIA CUDA: prefers `nano-vllm-voxcpm` for plain text synthesis
- macOS, Windows, generic Linux, or conditioned requests: uses the official `voxcpm` Python package
- prompt or reference audio requests: always route to the official `voxcpm` backend

### macOS / Apple Silicon

VoxCPM2 is currently safest on macOS when it runs on CPU:

- MPS is disabled because VoxCPM2 uses `bfloat16` and the public runtime is not stable on Apple MPS
- the API patches PyTorch `scaled_dot_product_attention` for the exact CPU decoding path used by VoxCPM2
- OpenMP duplicate-library crashes are suppressed for mixed native dependency stacks

These patches are built into `voxcpm2-api` and published separately as `voxcpm2-compat`.

## Configuration

All runtime configuration is environment-driven.

Important variables:

- `VOXCPM2_MODEL_ID`
- `VOXCPM2_MODEL_PATH`
- `VOXCPM2_MODEL_CACHE_DIR`
- `VOXCPM2_PREFER_BACKEND`
- `VOXCPM2_LOAD_DENOISER`
- `VOXCPM2_OPTIMIZE_MODEL`
- `VOXCPM2_LOCAL_FILES_ONLY`
- `VOXCPM2_STARTUP_LOAD_MODEL`
- `VOXCPM2_HF_ENDPOINT`
- `VOXCPM2_API_HOST` (default `127.0.0.1`)
- `VOXCPM2_API_KEY`
- `VOXCPM2_AUDIO_DIRS`
- `VOXCPM2_CORS_ORIGINS`
- `VOXCPM2_MAX_TEXT_CHARS` (default and maximum `4000`)
- `VOXCPM2_MAX_PROMPT_TEXT_CHARS` (default `4000`)
- `VOXCPM2_MAX_INFERENCE_TIMESTEPS` (default `100`)
- `VOXCPM2_NANOVLLM_DEVICES`

See [`./.env.example`](./.env.example) for the full template.

### Access and security

- The server listens on `127.0.0.1` by default. Set `VOXCPM2_API_HOST=0.0.0.0` only together with
  `VOXCPM2_API_KEY` or a proxy that handles access.
- With `VOXCPM2_API_KEY` set, every `/v1/*` route needs `Authorization: Bearer <key>` or
  `X-API-Key: <key>`. WebSocket clients that cannot send headers may add `?api_key=<key>`.
  `/health`, `/api/status` and `/docs` stay open.
- `prompt_audio_path` and `reference_audio_path` only read files inside the folders listed in
  `VOXCPM2_AUDIO_DIRS`. Without it these fields are refused; send `*_audio_base64` instead.
- Browsers may call the API from pages on `localhost`, `127.0.0.1`, `[::1]` and from the desktop
  app. Add other sites with `VOXCPM2_CORS_ORIGINS` (comma-separated, or `*` for any). The same rule
  is checked on `/v1/stream` WebSocket connections that send an `Origin`.

## API

### Health

```bash
curl http://localhost:8000/health
curl http://localhost:8000/api/status
curl http://localhost:8000/v1/runtime
```

With the server running, open the [interactive OpenAPI docs](http://localhost:8000/docs); no model download is needed.

`GET /v1/runtime` reports `selected_backend` (chosen for a probe request: `voxcpm`, `nanovllm`, or `unavailable`) and `requested_backend` (the configured `VOXCPM2_PREFER_BACKEND` preference).
It also includes the resolved `model_source`, the `hardware` probe, and `backend_status` (a per-backend map of `available` and `reason`).
`/health` and `/api/status` wrap the same snapshot as `{"status": "ok", "runtime": ...}`.

### Synthesis

Return WAV:

```bash
curl -X POST http://localhost:8000/v1/speech \
  -H 'Content-Type: application/json' \
  -d '{"text":"Hello from VoxCPM2","response_format":"wav"}' \
  --output out.wav
```

Return base64:

```bash
curl -X POST http://localhost:8000/v1/speech \
  -H 'Content-Type: application/json' \
  -d '{"text":"Hello from VoxCPM2","response_format":"base64"}'
```

Prompt continuation:

```json
{
  "text": "Continue this in the same voice.",
  "prompt_text": "Earlier context",
  "prompt_audio_base64": "<wav-as-base64>",
  "reference_audio_base64": "<optional-reference-wav>",
  "response_format": "base64"
}
```

### OpenAI-compatible speech

`POST /v1/audio/speech` takes the request of OpenAI's speech API. Point an existing client at this server
by changing the base URL:

```python
from openai import OpenAI

client = OpenAI(base_url="http://localhost:8000/v1", api_key="<VOXCPM2_API_KEY, or any text if unset>")
speech = client.audio.speech.create(
    model="voxcpm2",
    voice="default",
    input="Hello from VoxCPM2",
)
speech.write_to_file("out.mp3")
```

| Field | What happens |
| --- | --- |
| `input` | The text to speak. The limits of `/v1/speech` apply (at most 4000 characters). |
| `response_format` | `mp3` (default), `opus` (in Ogg), `flac`, `wav`, or `pcm` (16-bit mono at 24 kHz). `aac` is refused. |
| `speed` | Only `1.0`. Other values are refused. |
| `stream_format` | Only `audio`. `sse` is refused. The clip is sent once it is complete; use `/v1/stream` for live chunks. |
| `model`, `voice`, `instructions` | Accepted and ignored. A voice name does not select a voice; send reference audio for that. |
| Other fields OpenAI may add | Ignored. |

The VoxCPM2 settings of `/v1/speech` work as extra fields: `language`, `prompt_text`, `prompt_audio_*`,
`reference_audio_*`, `cfg_value`, `inference_timesteps`, `normalize_text`, `denoise_conditioning_audio`
and `retry_badcase`. The key check and the `VOXCPM2_AUDIO_DIRS` rule are the same. To use your own voice:

```python
import base64

voice = base64.b64encode(open("voice.wav", "rb").read()).decode()
speech = client.audio.speech.create(
    model="voxcpm2",
    voice="default",
    input="Hello in my own voice",
    extra_body={"reference_audio_base64": voice},
)
```

Errors use OpenAI's shape, `{"error": {"message", "type", "param", "code"}}`: 400 for an invalid request,
401 for a missing or wrong key, 503 when no backend can run.

### Streaming

Connect to `/v1/stream`, send one JSON request, then read:

- `session.started`
- repeated `audio.chunk`
- `audio.completed`

Example payload:

```json
{
  "text": "Stream this sentence.",
  "chunk_format": "pcm16"
}
```

### Transcription

Needs the `asr` extra (`pip install "voxcpm2-api[asr]"`). `GET /v1/asr/status` reports whether it is available; without it, `/v1/transcribe` answers 503.

```bash
curl -X POST http://localhost:8000/v1/transcribe \
  -H 'Content-Type: application/json' \
  -d '{"audio_base64":"<wav-as-base64>"}'
```

## Desktop Client

The repository also contains a Tauri desktop app in [`./voxcpm2-ui`](./voxcpm2-ui).

On packaged macOS builds:

- the app auto-starts its bundled local API on `http://127.0.0.1:4000`
- the top `Connect` field still lets you switch to any other API, for example a manually started development server on `http://127.0.0.1:8000`
- the desktop bundle does not require a preinstalled Python environment

For local packaging or release verification, build the embedded API bundle first:

```bash
./scripts/build-macos-embedded-api.sh
```

Local development:

```bash
cd voxcpm2-ui/src-tauri
cargo tauri dev
```

## Testing and Release

```bash
. .venv/bin/activate
pytest
ruff check .
./scripts/build-release.sh
```

The default `pytest` run stays **offline**: it does not download the VoxCPM2
model and does not require CUDA or a GPU.

- `tests/test_app.py` - uses a `FakeRuntime`; no model, no network
- `tests/test_openai_speech.py` - the OpenAI-compatible route on the `FakeRuntime`; no model, no network
- `tests/test_audio.py` - pure audio helpers; no model, no network
- `tests/test_hardware.py` - mocks the hardware probe; no model, no network
- `tests/test_cli.py` - CLI startup behaviour; no model, no network
- `tests/test_voxcpm_backend.py` - the `voxcpm` backend against a fake module; no model, no network
- `tests/test_compat.py` - needs `torch` installed (`pytest.importorskip("torch")`)
  but runs on CPU; it is skipped automatically when torch is absent

Tests that exercise the real `voxcpm` backend, model download, or CUDA paths are
**not** part of the default suite. To keep unit tests hermetic, leave these
`.env.example` values at their defaults (unset or `false`):

- `VOXCPM2_STARTUP_LOAD_MODEL=false` - do not load the model at startup
- `VOXCPM2_LOCAL_FILES_ONLY=false` - allow tests to stay on mocked runtimes
- `VOXCPM2_PREFER_BACKEND=auto` - do not force a backend that requires a GPU

CI runs on GitHub Actions for Linux and macOS. Tagged releases automatically publish:

- the API wheel and sdist
- the standalone compatibility wheel and sdist
- the standalone macOS embedded API bundle
- the macOS Tauri desktop `.app` ZIP
- the macOS Tauri desktop `.dmg`

## Grown by shiftbloom studio.

This repo is part of the [shiftbloom studio](https://shiftbloom.studio) garden - an open digital studio in Hamburg building digital public good, commit by commit, in public, with anyone who wants to help. Contributions are welcome; the door is propped open.

- studio - [shiftbloom.studio](https://shiftbloom.studio)
- open books - [opencollective.com/shiftbloom-studio](https://opencollective.com/shiftbloom-studio)

**BLOOM YOUR CODE. BUILD PUBLIC GOOD.**

Every commit helps something bloom.

## License

MIT. See [`./LICENSE`](./LICENSE).
