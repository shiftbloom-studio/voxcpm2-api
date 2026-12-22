from __future__ import annotations

import tempfile
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

from voxcpm2_api.audio import decode_base64_audio
from voxcpm2_api.schemas import SynthesisRequest

_MAX_AUDIO_BYTES = 50 * 1024 * 1024  # 50 MB decoded limit


@dataclass(slots=True)
class PreparedAudioAssets:
    prompt_audio_path: str | None = None
    reference_audio_path: str | None = None
    temp_paths: list[Path] = field(default_factory=list)

    def cleanup(self) -> None:
        for path in self.temp_paths:
            path.unlink(missing_ok=True)


def prepare_audio_assets(
    request: SynthesisRequest, audio_dirs: Sequence[str] = ()
) -> PreparedAudioAssets:
    assets = PreparedAudioAssets(
        prompt_audio_path=_resolve_allowed_path(request.prompt_audio_path, audio_dirs),
        reference_audio_path=_resolve_allowed_path(request.reference_audio_path, audio_dirs),
    )

    try:
        if request.prompt_audio_base64:
            assets.prompt_audio_path = _write_temp_wav(
                request.prompt_audio_base64, assets.temp_paths
            )
        if request.reference_audio_base64:
            assets.reference_audio_path = _write_temp_wav(
                request.reference_audio_base64, assets.temp_paths
            )
    except BaseException:
        # The caller never gets the assets, so it cannot clean them up.
        assets.cleanup()
        raise
    return assets


def _resolve_allowed_path(raw_path: str | None, audio_dirs: Sequence[str]) -> str | None:
    """Return the real path of a server-side audio file inside one of ``audio_dirs``.

    Paths are resolved (symlinks and ``..`` included) before the check, so a request
    cannot reach files outside the configured folders.
    """
    if not raw_path:
        return None
    if not audio_dirs:
        raise ValueError(
            "Server-side audio paths are disabled; send the audio as base64 "
            "or set VOXCPM2_AUDIO_DIRS"
        )
    try:
        candidate = Path(raw_path).expanduser().resolve(strict=True)
    except (OSError, RuntimeError):
        raise ValueError("Audio path is not an allowed file") from None
    for directory in audio_dirs:
        try:
            root = Path(directory).expanduser().resolve(strict=True)
        except (OSError, RuntimeError):
            continue
        if candidate.is_relative_to(root) and candidate.is_file():
            return str(candidate)
    raise ValueError("Audio path is not an allowed file")


def _write_temp_wav(raw_base64: str, temp_paths: list[Path]) -> str:
    payload = decode_base64_audio(raw_base64)
    if len(payload) > _MAX_AUDIO_BYTES:
        raise ValueError(
            f"Decoded audio exceeds the maximum allowed size of {_MAX_AUDIO_BYTES} bytes"
        )
    temp_file = tempfile.NamedTemporaryFile(delete=False, suffix=".wav")
    # Register the file before writing, so a failed write is cleaned up as well.
    temp_paths.append(Path(temp_file.name))
    with temp_file:
        temp_file.write(payload)
    return temp_file.name
