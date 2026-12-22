"""Error responses in the shape OpenAI clients expect."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any

from fastapi import HTTPException, Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from fastapi.routing import APIRoute

_VALIDATION_CODES = {
    "missing": "missing_required_parameter",
    "string_too_long": "string_above_max_length",
}


def openai_error(
    status_code: int,
    message: str,
    *,
    param: str | None = None,
    code: str | None = None,
    headers: Mapping[str, str] | None = None,
) -> JSONResponse:
    error_type = "server_error" if status_code >= 500 else "invalid_request_error"
    return JSONResponse(
        status_code=status_code,
        content={"error": {"message": message, "type": error_type, "param": param, "code": code}},
        headers=headers,
    )


def _validation_error(exc: RequestValidationError) -> JSONResponse:
    error = exc.errors()[0]
    location = error["loc"]
    # ("body", "<field>", ...); invalid JSON has a character position instead of a field.
    param = location[1] if len(location) > 1 and isinstance(location[1], str) else None
    message = error["msg"].removeprefix("Value error, ")
    return openai_error(
        400,
        f"{param}: {message}" if param else message,
        param=param,
        code=_VALIDATION_CODES.get(error["type"], "invalid_value"),
    )


class OpenAIRoute(APIRoute):
    """Route that reports invalid requests and a wrong API key like OpenAI does."""

    def get_route_handler(self) -> Callable[[Request], Any]:
        handler = super().get_route_handler()

        async def handle(request: Request) -> Response:
            try:
                return await handler(request)
            except RequestValidationError as exc:
                return _validation_error(exc)
            except HTTPException as exc:
                return openai_error(
                    exc.status_code,
                    str(exc.detail),
                    code="invalid_api_key" if exc.status_code == 401 else None,
                    headers=exc.headers,
                )

        return handle
