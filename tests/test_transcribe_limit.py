import asyncio
import base64
import json

from fastapi.testclient import TestClient

from test_app import FakeRuntime
from voxcpm2_api.asr import TranscriptionResult
from voxcpm2_api.config import Settings
from voxcpm2_api.main import create_app

MB = 1024 * 1024


class FakeASR:
    def __init__(self) -> None:
        self.sizes: list[int] = []

    async def transcribe(self, audio_base64: str, language: str | None = None):
        self.sizes.append(len(base64.b64decode(audio_base64)))
        return TranscriptionResult(text="ok", language=language or "en")


def _transcribe(content, **settings):
    asr = FakeASR()
    app = create_app(
        settings=Settings(_env_file=None, max_transcribe_audio_mb=1, **settings),
        orchestrator=FakeRuntime(),
    )
    with TestClient(app) as client:
        app.state.asr = asr
        response = client.post(
            "/v1/transcribe", content=content, headers={"Content-Type": "application/json"}
        )
    return response, asr


def _body(size: int) -> bytes:
    return json.dumps({"audio_base64": base64.b64encode(b"\xff" * size).decode()}).encode()


def test_audio_up_to_the_limit_is_accepted() -> None:
    response, asr = _transcribe(_body(MB))
    assert response.status_code == 200
    assert asr.sizes == [MB]


def test_audio_above_the_limit_is_refused() -> None:
    for size in (MB + 3, 3 * MB):
        response, asr = _transcribe(_body(size))
        assert response.status_code == 413
        assert response.json() == {
            "error": "payload_too_large",
            "detail": "Audio exceeds the limit of 1 MB",
        }
        assert asr.sizes == []


def test_reading_stops_at_the_limit_without_a_content_length() -> None:
    # TestClient hands over the whole body at once, so this talks to the app directly.
    app = create_app(
        settings=Settings(_env_file=None, max_transcribe_audio_mb=1), orchestrator=FakeRuntime()
    )
    reads = 0
    sent = []

    async def receive():
        nonlocal reads
        reads += 1
        return {"type": "http.request", "body": b"x" * (MB // 4), "more_body": reads < 100}

    async def send(message):
        sent.append(message)

    scope = {
        "type": "http",
        "http_version": "1.1",
        "method": "POST",
        "scheme": "http",
        "path": "/v1/transcribe",
        "query_string": b"",
        "headers": [(b"content-type", b"application/json")],
    }
    asyncio.run(app(scope, receive, send))

    assert sent[0]["status"] == 413
    assert reads == 6  # 1 MB of audio is about 1.4 MB of base64


def test_default_limit() -> None:
    assert Settings(_env_file=None).max_transcribe_audio_mb == 256
