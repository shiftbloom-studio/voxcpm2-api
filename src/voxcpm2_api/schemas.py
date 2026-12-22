from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


MAX_TEXT_CHARS = 4000


class SynthesisOptions(BaseModel):
    """VoxCPM2 settings shared by the native and the OpenAI-compatible request."""

    language: str = "en"
    prompt_text: str | None = None
    prompt_audio_path: str | None = None
    prompt_audio_base64: str | None = None
    reference_audio_path: str | None = None
    reference_audio_base64: str | None = None
    cfg_value: float = Field(default=2.0, ge=0.0)
    inference_timesteps: int = Field(default=10, ge=1)
    normalize_text: bool | None = None
    denoise_conditioning_audio: bool | None = None
    retry_badcase: bool | None = None

    @model_validator(mode="after")
    def validate_audio_sources(self) -> "SynthesisOptions":
        pairs = [
            (self.prompt_audio_path, self.prompt_audio_base64, "prompt audio"),
            (self.reference_audio_path, self.reference_audio_base64, "reference audio"),
        ]
        for path_value, base64_value, label in pairs:
            if path_value and base64_value:
                raise ValueError(f"Provide either {label} path or base64, not both")
        if self.prompt_audio_path and not self.prompt_text:
            raise ValueError("prompt_text is required when prompt audio is provided")
        if self.prompt_audio_base64 and not self.prompt_text:
            raise ValueError("prompt_text is required when prompt audio is provided")
        return self

    @property
    def has_conditioning(self) -> bool:
        return any(
            [
                self.prompt_audio_path,
                self.prompt_audio_base64,
                self.reference_audio_path,
                self.reference_audio_base64,
            ]
        )


class SynthesisRequest(SynthesisOptions):
    model_config = ConfigDict(extra="forbid")

    text: str = Field(min_length=1, max_length=MAX_TEXT_CHARS)
    min_len: int = Field(
        default=2,
        deprecated=True,
        description="Legacy field retained for backwards compatibility. Ignored by VoxCPM2.",
    )
    max_len: int = Field(
        default=4096,
        deprecated=True,
        description="Legacy field retained for backwards compatibility. Ignored by VoxCPM2.",
    )
    response_format: Literal["wav", "base64"] = "wav"


class StreamingSynthesisRequest(SynthesisRequest):
    chunk_format: Literal["pcm16", "wav"] = "pcm16"


class OpenAISpeechRequest(SynthesisOptions):
    """Body of OpenAI's ``POST /v1/audio/speech`` plus the VoxCPM2 settings as extra fields."""

    # New OpenAI fields must not break existing clients, so unknown ones are ignored.
    model_config = ConfigDict(extra="ignore")

    input: str = Field(min_length=1, max_length=MAX_TEXT_CHARS)
    model: str | None = Field(
        default=None, description="Accepted and ignored. The server decides which model runs."
    )
    voice: str | dict[str, Any] | None = Field(
        default=None,
        description="Accepted and ignored. Send reference audio to choose a voice.",
    )
    instructions: str | None = Field(default=None, description="Accepted and ignored.")
    response_format: Literal["mp3", "opus", "flac", "wav", "pcm"] = "mp3"
    speed: float = Field(default=1.0, description="Only 1.0 is supported.")
    stream_format: Literal["audio"] = "audio"

    @field_validator("speed")
    @classmethod
    def validate_speed(cls, value: float) -> float:
        if value != 1.0:
            raise ValueError("Only a speed of 1.0 is supported")
        return value

    def to_synthesis_request(self) -> SynthesisRequest:
        options = self.model_dump(include=set(SynthesisOptions.model_fields), exclude_unset=True)
        return SynthesisRequest(text=self.input, **options)


class RuntimeResponse(BaseModel):
    selected_backend: str
    requested_backend: str
    model_source: str
    hardware: dict[str, object]
    backend_status: dict[str, dict[str, object]]


class SynthesisResponse(BaseModel):
    backend: str
    device: str
    sample_rate: int
    audio_base64: str
    language: str


class TranscribeRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    audio_base64: str = Field(min_length=1)
    language: str | None = None


class TranscribeSegment(BaseModel):
    start: float
    end: float
    text: str


class TranscribeResponse(BaseModel):
    text: str
    language: str
    segments: list[TranscribeSegment]


class ErrorEnvelope(BaseModel):
    error: str
    detail: str | None = None
