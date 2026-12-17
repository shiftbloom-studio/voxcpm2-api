# CLAUDE.md

VoxCPM2 API: a FastAPI + WebSocket service around the VoxCPM2 text-to-speech model, plus a
standalone compatibility wrapper package and a Tauri macOS desktop client. MIT, published to PyPI.

## Stack

Python 3.10+ (CI: 3.11, 3.14, 3.15; Docker image uses 3.14), FastAPI, uvicorn, pydantic-settings,
numpy. Optional extras: `voxcpm`, `nanovllm`, `asr` (faster-whisper), `all`, `dev`. Tests: pytest.
Lint: `ruff check .` (line length 100, rules E4/E7/E9/F only). Desktop client: Tauri (Rust).

## Layout

- `src/voxcpm2_api/` `main.py` (app factory and routes), `config.py` (env-driven `Settings`),
  `service.py`, `schemas.py`, `audio.py`, `asr.py`, `hardware.py`, `compat.py` (macOS/CPU
  patches), `cli.py` (`voxcpm2-api` entry point).
- `src/voxcpm2_api/runtime/` backend interface, `factory.py` (backend selection),
  `voxcpm_backend.py`, `nanovllm_backend.py`.
- `packages/voxcpm2-compat/` separately published compat wheel (`voxcpm2-compat`).
- `voxcpm2-ui/` Tauri desktop client. `scripts/` bootstrap, run-dev, release and macOS bundle builds.
- `tests/` offline pytest suite. `Dockerfile`, `docker-compose.yml`.

## Commands

```bash
python3 -m venv .venv && . .venv/bin/activate
pip install -e ".[dev]"      # add voxcpm for real synthesis
cp .env.example .env
pytest                       # offline: no model download, no GPU
ruff check .
voxcpm2-api                  # serves on :8000; /docs is the OpenAPI UI
./scripts/bootstrap.sh && ./scripts/run-dev.sh
./scripts/build-release.sh   # wheels + sdists
docker compose up --build
cd voxcpm2-ui/src-tauri && cargo tauri dev
```

CI (`.github/workflows/ci.yml`) runs ruff, pytest, `python -m build` for both packages and
`twine check`. Tagged releases (`release.yml`) publish the wheels, the macOS API bundle and the
desktop `.app`/`.dmg`.

## Conventions

- Conventional Commits, squash merge, English. Config is environment-driven (`VOXCPM2_*`);
  update `.env.example` and the README when adding a setting.
- Keep the default test run hermetic: no model download, no network, no CUDA.

## Gotchas

- Endpoints: `GET /health`, `/api/status`, `/v1/runtime`, `/v1/asr/status`; `POST /v1/speech`,
  `/v1/transcribe`; WebSocket `/v1/stream`. `/v1/transcribe` answers 503 without the `asr` extra.
- Backend choice: Linux + CUDA prefers `nano-vllm-voxcpm` for plain text; prompt or reference
  audio always uses the official `voxcpm` backend; elsewhere `voxcpm`.
- macOS runs on CPU only (MPS is disabled: bfloat16 instability). `compat.py` patches
  `scaled_dot_product_attention` and suppresses the OpenMP duplicate-library abort.
- `VOXCPM2_STARTUP_LOAD_MODEL=false` is the default, so `/health` works without weights.
- `VOXCPM2_CORS_ORIGINS` defaults to `*`; restrict it in production. API host defaults to `0.0.0.0`.
- The packaged desktop app starts its bundled API on `127.0.0.1:4000`.
- The compat patches exist twice: `src/voxcpm2_api/compat.py` and `packages/voxcpm2-compat`; check both when changing them.
