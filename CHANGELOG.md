# Changelog

## Unreleased

### Added
- `POST /v1/audio/speech` in the shape of the OpenAI API, so OpenAI clients work after changing the
  base URL. Formats: `mp3` (default), `opus`, `flac`, `wav` and `pcm`.

### Changed
- New dependency: `soundfile` (BSD-3-Clause). Its wheels bundle libsndfile and LAME (both LGPL).

## 0.3.3 - 2026-12-17

### Security
- `prompt_audio_path` and `reference_audio_path` only read files inside `VOXCPM2_AUDIO_DIRS`
  (resolved, so `..` and symlinks cannot leave them). Without that setting the fields are refused.
  Before, a request could make the server read any audio file it had access to.
- The server listens on `127.0.0.1` by default instead of `0.0.0.0`. The Docker image still listens
  on all interfaces inside the container; Compose publishes the port on `127.0.0.1` only.
- Optional API key (`VOXCPM2_API_KEY`) for all `/v1/*` routes.
- Browser access is limited to local pages and the desktop app by default instead of every site;
  `VOXCPM2_CORS_ORIGINS` adds others. WebSocket connections are checked against the same list.
- `/v1/stream` applies `VOXCPM2_MAX_TEXT_CHARS` like `/v1/speech` does. Before, a lower limit was
  ignored there and only the built-in maximum of 4000 characters applied.
- `inference_timesteps` and `prompt_text` have limits on `/v1/speech` and `/v1/stream`:
  `VOXCPM2_MAX_INFERENCE_TIMESTEPS` (default 100) and `VOXCPM2_MAX_PROMPT_TEXT_CHARS` (default 4000).
- A client that disconnects during `/v1/stream` no longer leaves a blocked thread and an open
  model generator behind on the `voxcpm` backend.

### Changed
- `VOXCPM2_CORS_ORIGINS` accepts a comma-separated list as well as a JSON list.
- Requires `pydantic-settings>=2.7`.

## 0.3.2 - 2026-12-17

### Changed
- Relicensed under the MIT License.
- Tested on Python 3.15; CI actions and the Tauri lockfile updated to their latest versions.
- Releases start from a workflow button and keep their files on immutable releases.
- The Tauri smoke build runs only on demand.

### Fixed
- The macOS build script fails when the embedded binary is missing.
- Code quality findings from SonarQube resolved in the workflows, the Dockerfile and the UI.

## 0.3.1 - 2026-11-25

- PyPI releases now use trusted publishing (OIDC) with attestations instead of a stored API token.
- `__version__` in both Python packages now matches the published version.
- Package metadata has been reviewed: no personal contact data, and security reports go to `safety@shiftbloom.studio`.
- The Docker image now runs as the non-root user `voxcpm` (uid 10001). Volumes mounted for the model cache must be writable by uid 10001.
- Third-party GitHub Actions are pinned to commit SHAs and kept current by Dependabot.

## 0.3.0 - 2026-09-02

- Added a standalone macOS embedded API bundle (`voxcpm2_api_macos-<tag>-<arch>.tar.gz`) and a drag-and-drop `.dmg` installer for the Tauri desktop client, both published with every tagged release.
- Packaged macOS desktop builds now auto-start a bundled local API on `http://127.0.0.1:4000` and no longer require a preinstalled Python environment; the `Connect` field still allows switching to any other API endpoint.
- Fixed macOS compatibility for the embedded runtime (asyncio event loop selection, inline model load, and updated compatibility patches).
- Moved the test client dev dependency from `httpx` to `httpx2`, resolving the Starlette test client deprecation.
- Hardened GitHub Actions with least-privilege workflow permissions and refreshed action majors (checkout v7, setup-python v7, artifact actions, action-gh-release v3).
- Docker image now builds on `python:3.14-slim`.
- Added CONTRIBUTING.md, Dependabot for pip and cargo, and expanded testing documentation.

## 0.2.0 - 2026-04-11

- Fixed VoxCPM2 generation on macOS and CPU-only hosts by disabling unstable MPS usage and patching the CPU `scaled_dot_product_attention` path used by VoxCPM2 incremental decoding.
- Added a standalone `voxcpm2-compat` Python artifact so the compatibility wrapper can be reused without the full API package.
- Hardened request validation for base64 audio payloads and converted invalid payloads from generic 500s into explicit 422 validation errors.
- Improved packaging metadata, Docker defaults, local bootstrap behavior, CI, and release automation.
- Added versioned release outputs for the API package, compatibility wrapper, and macOS Tauri desktop application.
