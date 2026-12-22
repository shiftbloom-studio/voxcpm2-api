from __future__ import annotations

import asyncio
import hmac
import re
from contextlib import aclosing, asynccontextmanager

from fastapi import (
    APIRouter,
    Depends,
    FastAPI,
    HTTPException,
    Request,
    WebSocket,
    WebSocketDisconnect,
)
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, Response
from pydantic import ValidationError

from voxcpm2_api.audio import (
    SPEECH_MEDIA_TYPES,
    EncoderUnavailableError,
    encode_speech,
    ensure_encoder,
    waveform_chunk_to_base64,
    waveform_to_base64,
    waveform_to_wav_bytes,
)
from voxcpm2_api.config import Settings, get_settings
from voxcpm2_api.openai_compat import OpenAIRoute, openai_error
from voxcpm2_api.runtime.factory import RuntimeOrchestrator, configure_environment
from voxcpm2_api.asr import ASRService, is_available as asr_is_available
from voxcpm2_api.schemas import (
    ErrorEnvelope,
    OpenAISpeechRequest,
    RuntimeResponse,
    StreamingSynthesisRequest,
    SynthesisRequest,
    SynthesisResponse,
    TranscribeRequest,
    TranscribeResponse,
    TranscribeSegment,
)
from voxcpm2_api.service import prepare_audio_assets


def _apply_synthesis_defaults(request: SynthesisRequest, settings: Settings) -> SynthesisRequest:
    updates: dict[str, object] = {}
    if "language" not in request.model_fields_set:
        updates["language"] = settings.default_language
    if "response_format" not in request.model_fields_set:
        updates["response_format"] = settings.default_response_format
    if "inference_timesteps" not in request.model_fields_set:
        updates["inference_timesteps"] = min(
            request.inference_timesteps, settings.max_inference_timesteps
        )
    if not updates:
        return request
    return request.model_copy(update=updates)


def _exceeded_limit(request: SynthesisRequest, settings: Settings) -> str | None:
    """Return the name of the first field above its configured limit."""
    if len(request.text) > settings.max_text_chars:
        return "text"
    if len(request.prompt_text or "") > settings.max_prompt_text_chars:
        return "prompt_text"
    if request.inference_timesteps > settings.max_inference_timesteps:
        return "inference_timesteps"
    return None


def _limit_error(request: SynthesisRequest, settings: Settings) -> str | None:
    field = _exceeded_limit(request, settings)
    return f"{field} exceeds configured limit" if field else None


def _key_matches(expected: str, supplied: str | None) -> bool:
    if not supplied:
        return False
    return hmac.compare_digest(expected.encode(), supplied.encode())


def _supplied_key(headers, query_params=None) -> str | None:
    key = headers.get("x-api-key")
    if key:
        return key
    authorization = headers.get("authorization", "")
    scheme, _, token = authorization.partition(" ")
    if scheme.lower() == "bearer" and token:
        return token.strip()
    if query_params is not None:
        return query_params.get("api_key")
    return None


def create_app(
    settings: Settings | None = None,
    orchestrator: RuntimeOrchestrator | None = None,
) -> FastAPI:
    resolved_settings = settings or get_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        configure_environment(resolved_settings)
        runtime = orchestrator or RuntimeOrchestrator(resolved_settings)
        app.state.settings = resolved_settings
        app.state.runtime = runtime
        app.state.asr = ASRService() if asr_is_available() else None
        if resolved_settings.startup_load_model:
            await runtime.warmup()
        try:
            yield
        finally:
            await runtime.close()

    api_key = (
        resolved_settings.api_key.get_secret_value() if resolved_settings.api_key else None
    )
    audio_dirs = resolved_settings.audio_dirs
    cors_origins = resolved_settings.cors_origins
    cors_origin_regex = None if "*" in cors_origins else resolved_settings.cors_origin_regex
    allow_credentials = "*" not in cors_origins

    def origin_allowed(origin: str | None) -> bool:
        if origin is None or "*" in cors_origins or origin in cors_origins:
            return True
        return bool(cors_origin_regex and re.fullmatch(cors_origin_regex, origin))

    async def require_api_key(request: Request) -> None:
        if api_key and not _key_matches(api_key, _supplied_key(request.headers)):
            raise HTTPException(
                status_code=401,
                detail="Missing or invalid API key",
                headers={"WWW-Authenticate": "Bearer"},
            )

    protected = [Depends(require_api_key)]

    app = FastAPI(title=resolved_settings.api_title, lifespan=lifespan)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=cors_origins,
        allow_origin_regex=cors_origin_regex,
        allow_credentials=allow_credentials,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.get("/health")
    @app.get("/api/status")
    async def health() -> dict[str, object]:
        runtime: RuntimeOrchestrator = app.state.runtime
        snapshot = runtime.runtime_snapshot()
        return {"status": "ok", "runtime": snapshot.model_dump()}

    @app.get("/v1/runtime", response_model=RuntimeResponse, dependencies=protected)
    async def runtime() -> RuntimeResponse:
        return app.state.runtime.runtime_snapshot()

    @app.post("/v1/speech", responses={503: {"model": ErrorEnvelope}}, dependencies=protected)
    async def synthesize(request: SynthesisRequest):
        settings: Settings = app.state.settings
        request = _apply_synthesis_defaults(request, settings)
        limit_error = _limit_error(request, settings)
        if limit_error:
            return JSONResponse(
                status_code=422,
                content=ErrorEnvelope(error="validation_error", detail=limit_error).model_dump(),
            )

        try:
            assets = prepare_audio_assets(request, audio_dirs)
        except ValueError as exc:
            return JSONResponse(
                status_code=422,
                content=ErrorEnvelope(error="validation_error", detail=str(exc)).model_dump(),
            )
        try:
            result = await app.state.runtime.synthesize(request, assets)
        except RuntimeError as exc:
            return JSONResponse(
                status_code=503,
                content=ErrorEnvelope(error="runtime_unavailable", detail=str(exc)).model_dump(),
            )
        finally:
            assets.cleanup()

        if request.response_format == "base64":
            return SynthesisResponse(
                backend=result.backend,
                device=result.device,
                sample_rate=result.sample_rate,
                audio_base64=waveform_to_base64(result.waveform, result.sample_rate),
                language=request.language,
            )

        return Response(
            content=waveform_to_wav_bytes(result.waveform, result.sample_rate),
            media_type="audio/wav",
            headers={
                "X-VoxCPM-Backend": result.backend,
                "X-VoxCPM-Device": result.device,
                "X-VoxCPM-Sample-Rate": str(result.sample_rate),
            },
        )

    openai_router = APIRouter(route_class=OpenAIRoute, dependencies=protected)

    @openai_router.post(
        "/v1/audio/speech",
        response_class=Response,
        responses={
            200: {
                "content": {media_type: {} for media_type in SPEECH_MEDIA_TYPES.values()},
                "description": "The complete clip in the requested format.",
            }
        },
    )
    async def openai_speech(body: OpenAISpeechRequest) -> Response:
        settings: Settings = app.state.settings
        request = _apply_synthesis_defaults(body.to_synthesis_request(), settings)
        field = _exceeded_limit(request, settings)
        if field:
            param = "input" if field == "text" else field
            return openai_error(
                400, f"{param} exceeds configured limit", param=param, code="invalid_value"
            )

        try:
            ensure_encoder(body.response_format)
            assets = prepare_audio_assets(request, audio_dirs)
        except ValueError as exc:
            return openai_error(400, str(exc), code="invalid_value")
        except EncoderUnavailableError as exc:
            return openai_error(
                500, str(exc), param="response_format", code="encoder_unavailable"
            )
        try:
            result = await app.state.runtime.synthesize(request, assets)
        except RuntimeError as exc:
            return openai_error(503, str(exc), code="runtime_unavailable")
        finally:
            assets.cleanup()

        content = await asyncio.to_thread(
            encode_speech, result.waveform, result.sample_rate, body.response_format
        )
        return Response(content=content, media_type=SPEECH_MEDIA_TYPES[body.response_format])

    app.include_router(openai_router)

    @app.websocket("/v1/stream")
    async def websocket_stream(websocket: WebSocket) -> None:
        # Browsers do not apply CORS to WebSockets, so check the Origin here.
        if not origin_allowed(websocket.headers.get("origin")):
            await websocket.close(code=1008)
            return
        if api_key and not _key_matches(
            api_key, _supplied_key(websocket.headers, websocket.query_params)
        ):
            await websocket.close(code=1008)
            return
        await websocket.accept()
        disconnected = False
        try:
            payload = await websocket.receive_json()
            request = StreamingSynthesisRequest.model_validate(payload)
            request = _apply_synthesis_defaults(request, app.state.settings)
            limit_error = _limit_error(request, app.state.settings)
            if limit_error:
                await websocket.send_json(
                    {"type": "error", "error": "validation_error", "detail": limit_error}
                )
                return
            try:
                assets = prepare_audio_assets(request, audio_dirs)
            except ValueError as exc:
                await websocket.send_json(
                    {"type": "error", "error": "validation_error", "detail": str(exc)}
                )
                return
            try:
                runtime_snapshot = app.state.runtime.runtime_snapshot(request)
                await websocket.send_json(
                    {
                        "type": "session.started",
                        "backend": runtime_snapshot.selected_backend,
                        "model_source": runtime_snapshot.model_source,
                    }
                )
                # Close the stream right away when the client disconnects.
                async with aclosing(app.state.runtime.stream(request, assets)) as chunks:
                    async for chunk in chunks:
                        await websocket.send_json(
                            {
                                "type": "audio.chunk",
                                "sequence": chunk.sequence,
                                "backend": chunk.backend,
                                "device": chunk.device,
                                "sample_rate": chunk.sample_rate,
                                "chunk_format": request.chunk_format,
                                "audio_base64": waveform_chunk_to_base64(
                                    chunk.waveform,
                                    request.chunk_format,
                                    chunk.sample_rate,
                                ),
                            }
                        )
                await websocket.send_json({"type": "audio.completed"})
            finally:
                assets.cleanup()
        except ValidationError as exc:
            await websocket.send_json(
                {"type": "error", "error": "validation_error", "detail": str(exc)}
            )
        except ValueError as exc:
            await websocket.send_json(
                {"type": "error", "error": "validation_error", "detail": str(exc)}
            )
        except RuntimeError as exc:
            await websocket.send_json(
                {"type": "error", "error": "runtime_unavailable", "detail": str(exc)}
            )
        except WebSocketDisconnect:
            disconnected = True
        finally:
            if not disconnected:
                try:
                    await websocket.close()
                except RuntimeError:
                    pass

    @app.get("/v1/asr/status", dependencies=protected)
    async def asr_status() -> dict[str, object]:
        return {"available": app.state.asr is not None}

    @app.post(
        "/v1/transcribe",
        response_model=TranscribeResponse,
        responses={503: {"model": ErrorEnvelope}},
        dependencies=protected,
    )
    async def transcribe(request: TranscribeRequest):
        asr: ASRService | None = app.state.asr
        if asr is None:
            return JSONResponse(
                status_code=503,
                content=ErrorEnvelope(
                    error="asr_unavailable",
                    detail="Install faster-whisper: pip install faster-whisper",
                ).model_dump(),
            )
        try:
            result = await asr.transcribe(
                audio_base64=request.audio_base64,
                language=request.language,
            )
        except Exception as exc:
            return JSONResponse(
                status_code=500,
                content=ErrorEnvelope(error="transcription_failed", detail=str(exc)).model_dump(),
            )
        return TranscribeResponse(
            text=result.text,
            language=result.language,
            segments=[
                TranscribeSegment(start=s.start, end=s.end, text=s.text) for s in result.segments
            ],
        )

    return app


app = create_app()
