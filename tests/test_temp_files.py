import asyncio
import base64
import tempfile
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from test_app import FakeRuntime
from voxcpm2_api.asr import ASRService
from voxcpm2_api.config import Settings
from voxcpm2_api.main import create_app

CLIP = base64.b64encode(b"RIFF" * 100).decode()
BODY = {"text": "hello", "prompt_text": "earlier", "prompt_audio_base64": CLIP}


@pytest.fixture
def temp_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    return tmp_path


class FileCheckingRuntime(FakeRuntime):
    """Fails after checking that the uploaded clip is on disk."""

    def __init__(self) -> None:
        self.calls = 0

    async def synthesize(self, request, assets):
        self._check(assets)
        raise RuntimeError("failed")

    async def stream(self, request, assets):
        self._check(assets)
        async for chunk in super().stream(request, assets):
            yield chunk
        raise RuntimeError("failed")

    def _check(self, assets) -> None:
        self.calls += 1
        assert Path(assets.prompt_audio_path).read_bytes() == b"RIFF" * 100


def test_refused_requests_leave_no_files(temp_dir: Path) -> None:
    body = {**BODY, "reference_audio_base64": "not base64"}
    app = create_app(settings=Settings(_env_file=None), orchestrator=FakeRuntime())
    with TestClient(app) as client:
        assert client.post("/v1/speech", json=body).status_code == 422
        with client.websocket_connect("/v1/stream") as websocket:
            websocket.send_json(body)
            assert websocket.receive_json()["error"] == "validation_error"
    assert list(temp_dir.iterdir()) == []


def test_failed_synthesis_leaves_no_files(temp_dir: Path) -> None:
    runtime = FileCheckingRuntime()
    app = create_app(settings=Settings(_env_file=None), orchestrator=runtime)
    with TestClient(app) as client:
        assert client.post("/v1/speech", json=BODY).status_code == 503
        with client.websocket_connect("/v1/stream") as websocket:
            websocket.send_json(BODY)
            types = [websocket.receive_json()["type"] for _ in range(3)]
    assert types == ["session.started", "audio.chunk", "error"]
    assert runtime.calls == 2
    assert list(temp_dir.iterdir()) == []


def test_transcription_leaves_no_files(temp_dir: Path) -> None:
    class FailingModel:
        def transcribe(self, path: str, **_):
            assert Path(path).read_bytes() == b"RIFF" * 100
            raise RuntimeError("not audio")

    service = ASRService()
    service._model = FailingModel()
    with pytest.raises(ValueError):
        asyncio.run(service.transcribe("not base64"))
    with pytest.raises(RuntimeError, match="not audio"):
        asyncio.run(service.transcribe(CLIP))
    assert list(temp_dir.iterdir()) == []
