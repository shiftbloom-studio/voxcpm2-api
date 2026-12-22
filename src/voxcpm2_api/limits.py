"""Size limit for request bodies that is enforced while the body is read."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from fastapi import HTTPException, Request, Response
from fastapi.routing import APIRoute
from starlette.types import Message


class PayloadTooLargeError(HTTPException):
    def __init__(self, detail: str) -> None:
        super().__init__(status_code=413, detail=detail)


def base64_json_size(audio_bytes: int) -> int:
    """Largest JSON body that can carry ``audio_bytes`` of audio as base64.

    The margin covers the other fields and encoders that write ``/`` as ``\\/``.
    """
    return audio_bytes * 4 // 3 + audio_bytes // 32 + 64 * 1024


def limited_body_route(max_body_bytes: int, detail: str) -> type[APIRoute]:
    """Return a route class that stops reading a body above ``max_body_bytes``."""

    class LimitedBodyRoute(APIRoute):
        def get_route_handler(self) -> Callable[[Request], Any]:
            handler = super().get_route_handler()

            async def handle(request: Request) -> Response:
                announced = request.headers.get("content-length", "")
                if announced.isdecimal() and int(announced) > max_body_bytes:
                    raise PayloadTooLargeError(detail)

                received = 0

                async def receive() -> Message:
                    nonlocal received
                    message = await request.receive()
                    received += len(message.get("body", b""))
                    if received > max_body_bytes:
                        raise PayloadTooLargeError(detail)
                    return message

                return await handler(Request(request.scope, receive))

            return handle

    return LimitedBodyRoute
