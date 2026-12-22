import io
from pathlib import Path

import numpy as np
import pytest
import soundfile
from fastapi.testclient import TestClient

from test_app import FakeRuntime
from voxcpm2_api.audio import encode_speech
from voxcpm2_api.config import Settings
from voxcpm2_api.main import create_app
from voxcpm2_api.runtime.base import SynthesisResult


class ToneRuntime(FakeRuntime):
    """One second of a 440 Hz tone at the sample rate of VoxCPM2."""

    def __init__(self) -> None:
        self.requests = []

    async def synthesize(self, request, assets) -> SynthesisResult:
        self.requests.append(request)
        return SynthesisResult("voxcpm", "cpu", 48000, _tone(48000))


def _tone(sample_rate: int, seconds: float = 1.0) -> np.ndarray:
    time = np.arange(int(sample_rate * seconds)) / sample_rate
    return (0.5 * np.sin(2 * np.pi * 440 * time)).astype(np.float32)


def _peak_hz(samples: np.ndarray, sample_rate: int) -> float:
    return float(np.argmax(np.abs(np.fft.rfft(samples))) * sample_rate / len(samples))


def _post(body: dict, headers: dict[str, str] | None = None, runtime=None, **settings):
    app = create_app(
        settings=Settings(_env_file=None, **settings), orchestrator=runtime or ToneRuntime()
    )
    with TestClient(app) as client:
        return client.post("/v1/audio/speech", json=body, headers=headers or {})


@pytest.mark.parametrize(
    ("response_format", "media_type", "container"),
    [
        (None, "audio/mpeg", "MP3"),
        ("opus", "audio/opus", "OGG"),
        ("flac", "audio/flac", "FLAC"),
        ("wav", "audio/wav", "WAV"),
    ],
)
def test_returns_the_requested_format(response_format, media_type, container) -> None:
    body = {"model": "tts-1", "voice": "alloy", "input": "hello", "future_field": 1}
    if response_format:
        body["response_format"] = response_format
    response = _post(body)

    assert response.status_code == 200
    assert response.headers["content-type"] == media_type
    with soundfile.SoundFile(io.BytesIO(response.content)) as sound_file:
        assert sound_file.format == container
        samples = sound_file.read()
        assert len(samples) / sound_file.samplerate == pytest.approx(1.0, abs=0.1)
        assert _peak_hz(samples, sound_file.samplerate) == pytest.approx(440, abs=3)


def test_pcm_is_resampled_to_24_khz() -> None:
    response = _post({"input": "hello", "response_format": "pcm"})

    samples = np.frombuffer(response.content, dtype="<i2")
    assert response.headers["content-type"] == "audio/pcm"
    assert len(samples) == 24000
    assert _peak_hz(samples, 24000) == 440
    assert np.abs(samples).max() == pytest.approx(0.5 * 32767, rel=0.02)


def test_opus_resamples_rates_the_codec_does_not_know() -> None:
    samples, sample_rate = soundfile.read(io.BytesIO(encode_speech(_tone(44100), 44100, "opus")))
    assert sample_rate == 48000
    assert _peak_hz(samples, sample_rate) == pytest.approx(440, abs=3)


@pytest.mark.parametrize(
    ("body", "param", "code"),
    [
        ({"input": "hi", "response_format": "aac"}, "response_format", "invalid_value"),
        ({"input": "hi", "stream_format": "sse"}, "stream_format", "invalid_value"),
        ({"input": "hi", "speed": 1.5}, "speed", "invalid_value"),
        ({"model": "tts-1"}, "input", "missing_required_parameter"),
        ({"input": "x" * 4001}, "input", "string_above_max_length"),
        ({"input": "x" * 11}, "input", "invalid_value"),
        ({"input": "hi", "inference_timesteps": 101}, "inference_timesteps", "invalid_value"),
    ],
)
def test_invalid_requests_use_the_openai_error_shape(body, param, code) -> None:
    runtime = ToneRuntime()
    response = _post(body, runtime=runtime, max_text_chars=10)

    assert response.status_code == 400
    error = response.json()["error"]
    assert error["type"] == "invalid_request_error"
    assert (error["param"], error["code"]) == (param, code)
    assert error["message"]
    assert runtime.requests == []


def test_key_is_required() -> None:
    body = {"input": "hello"}
    refused = _post(body, headers={"Authorization": "Bearer wrong"}, api_key="secret")
    assert refused.status_code == 401
    assert refused.json()["error"]["code"] == "invalid_api_key"
    assert _post(body, {"Authorization": "Bearer secret"}, api_key="secret").status_code == 200


def test_audio_paths_stay_inside_audio_dirs(tmp_path: Path) -> None:
    allowed = tmp_path / "voices"
    allowed.mkdir()
    inside, outside = allowed / "a.wav", tmp_path / "b.wav"
    inside.write_bytes(b"RIFF")
    outside.write_bytes(b"RIFF")

    def request(path: Path, **settings):
        return _post({"input": "hello", "reference_audio_path": str(path)}, **settings)

    assert request(inside).status_code == 400
    assert request(outside, audio_dirs=[str(allowed)]).status_code == 400
    assert request(inside, audio_dirs=[str(allowed)]).status_code == 200


def test_unavailable_runtime_is_a_server_error() -> None:
    class BrokenRuntime(FakeRuntime):
        async def synthesize(self, request, assets):
            raise RuntimeError("no backend")

    response = _post({"input": "hello"}, runtime=BrokenRuntime())
    assert response.status_code == 503
    assert response.json()["error"] == {
        "message": "no backend",
        "type": "server_error",
        "param": None,
        "code": "runtime_unavailable",
    }
