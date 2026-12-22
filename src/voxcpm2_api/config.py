from __future__ import annotations

from functools import lru_cache
import json
from typing import Annotated, Literal

from pydantic import Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, NoDecode, SettingsConfigDict


# Browser pages served from this machine and the Tauri desktop client.
LOCAL_ORIGIN_REGEX = (
    r"^(https?://(localhost|127\.0\.0\.1|\[::1\])(:\d+)?"
    r"|tauri://localhost|https?://tauri\.localhost)$"
)


def _split_list(value: str) -> list[str]:
    """Accept a JSON list (``["a", "b"]``) or a comma-separated string (``a,b``)."""
    if value.lstrip().startswith("["):
        return [str(item).strip() for item in json.loads(value) if str(item).strip()]
    return [item.strip() for item in value.split(",") if item.strip()]


def _cuda_available() -> bool:
    """Check for CUDA without importing torch at module level."""
    try:
        import torch
        return torch.cuda.is_available()
    except Exception:
        return False


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="VOXCPM2_",
        env_file=".env",
        env_ignore_empty=True,
        extra="ignore",
    )

    api_title: str = "VoxCPM2 Service"
    api_host: str = "127.0.0.1"
    api_port: int = 8000
    api_key: SecretStr | None = None
    cors_origins: Annotated[list[str], NoDecode] = Field(default_factory=list)
    cors_origin_regex: str | None = LOCAL_ORIGIN_REGEX
    audio_dirs: Annotated[list[str], NoDecode] = Field(default_factory=list)

    model_id: str = "openbmb/VoxCPM2"
    model_path: str | None = None
    model_cache_dir: str | None = None
    hf_endpoint: str | None = None
    local_files_only: bool = False
    load_denoiser: bool = False
    optimize_model: bool = Field(default_factory=_cuda_available)
    startup_load_model: bool = False

    prefer_backend: Literal["auto", "voxcpm", "nanovllm"] = "auto"
    allow_voxcpm: bool = True
    allow_nanovllm: bool = True

    default_language: str = "en"
    default_response_format: Literal["wav", "base64"] = "wav"
    default_stream_chunk_format: Literal["pcm16", "wav"] = "pcm16"
    default_normalize_text: bool = False
    default_denoise_conditioning_audio: bool = False
    default_retry_badcase: bool = True
    sample_rate_fallback: int = 48000
    max_text_chars: int = 4000
    max_prompt_text_chars: int = Field(default=4000, ge=1)
    max_inference_timesteps: int = Field(default=100, ge=1)
    max_transcribe_audio_mb: int = Field(default=256, ge=1)

    nanovllm_devices: list[int] = Field(default_factory=lambda: [0])
    nanovllm_max_num_batched_tokens: int = 8192
    nanovllm_max_num_seqs: int = 16
    nanovllm_max_model_len: int = 4096
    nanovllm_gpu_memory_utilization: float = 0.95

    @field_validator("cors_origins", "audio_dirs", mode="before")
    @classmethod
    def parse_str_list(cls, value: str | list[str]) -> list[str]:
        if isinstance(value, list):
            return value
        if not value:
            return []
        return _split_list(value)

    @field_validator("nanovllm_devices", mode="before")
    @classmethod
    def parse_nanovllm_devices(cls, value: str | list[int]) -> list[int]:
        if isinstance(value, list):
            return value
        if not value:
            return [0]
        return [int(item.strip()) for item in value.split(",") if item.strip()]

    @property
    def model_source(self) -> str:
        return self.model_path or self.model_id


@lru_cache
def get_settings() -> Settings:
    return Settings()
