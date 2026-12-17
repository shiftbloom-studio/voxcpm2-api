from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from test_app import FakeRuntime
from voxcpm2_api.config import Settings
from voxcpm2_api.main import create_app


class RecordingRuntime(FakeRuntime):
    def __init__(self) -> None:
        self.paths: list[str | None] = []

    async def synthesize(self, request, assets):
        self.paths.append(assets.reference_audio_path)
        return await super().synthesize(request, assets)


def _settings(**overrides) -> Settings:
    return Settings(_env_file=None, **overrides)


def _speech(client: TestClient, path: str, headers: dict[str, str] | None = None):
    return client.post(
        "/v1/speech",
        json={"text": "hello", "reference_audio_path": path, "response_format": "base64"},
        headers=headers or {},
    )


def test_defaults_are_local_only() -> None:
    settings = _settings()
    assert settings.api_host == "127.0.0.1"
    assert settings.api_key is None
    assert settings.audio_dirs == []
    assert settings.cors_origins == []


def test_audio_paths_refused_without_audio_dirs(tmp_path: Path) -> None:
    clip = tmp_path / "clip.wav"
    clip.write_bytes(b"RIFF")
    runtime = RecordingRuntime()
    with TestClient(create_app(settings=_settings(), orchestrator=runtime)) as client:
        response = _speech(client, str(clip))
    assert response.status_code == 422
    assert runtime.paths == []


def test_audio_paths_limited_to_audio_dirs(tmp_path: Path) -> None:
    allowed = tmp_path / "voices"
    allowed.mkdir()
    inside = allowed / "clip.wav"
    inside.write_bytes(b"RIFF")
    outside = tmp_path / "secret.wav"
    outside.write_bytes(b"RIFF")
    (allowed / "link.wav").symlink_to(outside)

    runtime = RecordingRuntime()
    settings = _settings(audio_dirs=[str(allowed)])
    with TestClient(create_app(settings=settings, orchestrator=runtime)) as client:
        assert _speech(client, str(inside)).status_code == 200
        for path in (str(outside), str(allowed / ".." / "secret.wav"), str(allowed / "link.wav")):
            response = _speech(client, path)
            assert response.status_code == 422, path
            assert response.json()["detail"] == "Audio path is not an allowed file"
        assert _speech(client, str(allowed / "missing.wav")).status_code == 422
    assert runtime.paths == [str(inside.resolve())]


def test_api_key_required_when_set() -> None:
    settings = _settings(api_key="s3cret")
    with TestClient(create_app(settings=settings, orchestrator=FakeRuntime())) as client:
        body = {"text": "hello", "response_format": "base64"}
        assert client.post("/v1/speech", json=body).status_code == 401
        assert client.get("/v1/runtime", headers={"X-API-Key": "wrong"}).status_code == 401
        ok = client.post("/v1/speech", json=body, headers={"Authorization": "Bearer s3cret"})
        assert ok.status_code == 200
        assert client.get("/v1/runtime", headers={"X-API-Key": "s3cret"}).status_code == 200
        assert client.get("/health").status_code == 200

        with pytest.raises(WebSocketDisconnect):
            with client.websocket_connect("/v1/stream") as websocket:
                websocket.receive_json()
        with client.websocket_connect("/v1/stream?api_key=s3cret") as websocket:
            websocket.send_json({"text": "hello"})
            assert websocket.receive_json()["type"] == "session.started"


@pytest.mark.parametrize(
    ("origin", "allowed"),
    [
        ("http://localhost:5173", True),
        ("http://127.0.0.1:8000", True),
        ("tauri://localhost", True),
        ("http://tauri.localhost", True),
        ("https://evil.example", False),
        ("http://localhost.evil.example", False),
    ],
)
def test_default_browser_origins(origin: str, allowed: bool) -> None:
    with TestClient(create_app(settings=_settings(), orchestrator=FakeRuntime())) as client:
        preflight = client.options(
            "/v1/speech",
            headers={"Origin": origin, "Access-Control-Request-Method": "POST"},
        )
        assert (preflight.headers.get("access-control-allow-origin") == origin) is allowed

        if allowed:
            with client.websocket_connect("/v1/stream", headers={"Origin": origin}) as ws:
                ws.send_json({"text": "hello"})
                assert ws.receive_json()["type"] == "session.started"
        else:
            with pytest.raises(WebSocketDisconnect):
                with client.websocket_connect("/v1/stream", headers={"Origin": origin}) as ws:
                    ws.receive_json()


def test_wildcard_cors_still_possible() -> None:
    settings = _settings(cors_origins=["*"])
    with TestClient(create_app(settings=settings, orchestrator=FakeRuntime())) as client:
        preflight = client.options(
            "/v1/speech",
            headers={"Origin": "https://any.example", "Access-Control-Request-Method": "POST"},
        )
    assert preflight.headers.get("access-control-allow-origin") == "*"
