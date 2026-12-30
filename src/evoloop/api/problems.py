"""Errors as RFC 7807 ``application/problem+json``. Unexpected errors never carry details to the client."""

from __future__ import annotations

import logging
from http import HTTPStatus
from typing import Any

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from starlette.exceptions import HTTPException

MEDIA_TYPE = "application/problem+json"
log = logging.getLogger("evoloop.api")


class ProblemField(BaseModel):
    where: str
    message: str


class Problem(BaseModel):
    type: str = "about:blank"
    title: str
    status: int
    detail: str
    instance: str
    errors: list[ProblemField] | None = None


class ApiError(Exception):
    def __init__(self, status: HTTPStatus, detail: str) -> None:
        super().__init__(detail)
        self.status, self.detail = status, detail


def not_found(what: str, key: str) -> ApiError:
    return ApiError(HTTPStatus.NOT_FOUND, f"{what} {key} does not exist")


def _respond(
    request: Request,
    status: int,
    detail: str,
    errors: list[ProblemField] | None = None,
    headers: dict[str, str] | None = None,
) -> JSONResponse:
    problem = Problem(
        title=HTTPStatus(status).phrase, status=status, detail=detail, instance=request.url.path, errors=errors
    )
    return JSONResponse(problem.model_dump(exclude_none=True), status, headers, MEDIA_TYPE)


def install(app: FastAPI) -> None:
    @app.exception_handler(ApiError)
    async def _api(request: Request, exc: ApiError) -> JSONResponse:
        return _respond(request, exc.status, exc.detail)

    @app.exception_handler(HTTPException)
    async def _http(request: Request, exc: HTTPException) -> JSONResponse:
        return _respond(request, exc.status_code, str(exc.detail), headers=dict(exc.headers or {}))

    @app.exception_handler(RequestValidationError)
    async def _invalid(request: Request, exc: RequestValidationError) -> JSONResponse:
        # the rejected input is not echoed
        errors = [ProblemField(where=".".join(map(str, e["loc"])), message=str(e["msg"])) for e in exc.errors()]
        return _respond(request, HTTPStatus.UNPROCESSABLE_ENTITY, "the request is not valid", errors)

    @app.exception_handler(Exception)
    async def _unexpected(request: Request, exc: Exception) -> JSONResponse:
        log.error("%s %s failed", request.method, request.url.path, exc_info=exc)
        return _respond(request, HTTPStatus.INTERNAL_SERVER_ERROR, "internal error; see the server log")


def responses(*codes: HTTPStatus) -> dict[int | str, dict[str, Any]]:
    """The error responses of a route, for the OpenAPI document."""
    return {int(c): {"model": Problem, "content": {MEDIA_TYPE: {}}} for c in codes}
