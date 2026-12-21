"""Local-only FastAPI workbench with an injectable classifier for isolated tests."""

from __future__ import annotations

import os
from pathlib import Path
from threading import BoundedSemaphore
from typing import Annotated, Literal
from uuid import uuid4

from fastapi import FastAPI, Header, HTTPException, Query
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field, field_validator
from starlette.middleware.trustedhost import TrustedHostMiddleware

from router.engine import Engine
from router.labels import INTENTS
from router.normalize import clean
from router.store import Conflict, Missing, Store

ROOT = Path(__file__).resolve().parents[1]


class Message(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True, strict=True)
    text: str = Field(min_length=1, max_length=500)

    @field_validator("text")
    @classmethod
    def nonempty(cls, value):
        if not any(ch.isalpha() for ch in clean(value)):
            raise ValueError("请填写具体问题，勿仅输入号码或符号。")
        return value


class Review(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    revision: int = Field(ge=0, le=2**31 - 1)
    label: str

    @field_validator("label")
    @classmethod
    def valid_label(cls, value):
        if value not in INTENTS:
            raise ValueError("请选择有效类别。")
        return value


def create_app(engine=None, db_path=None):
    if engine is None:
        folder = Path(os.getenv("ROUTER_BUNDLE", ROOT / "runs/bundle"))
        engine = Engine(folder, os.getenv("ROUTER_MODE", "cascade"))
    store = Store(db_path or os.getenv("ROUTER_DB", ROOT / "local/tickets.sqlite"))
    slots = BoundedSemaphore(2)
    app = FastAPI(title="电商工单分流台", version="1.0.0", docs_url=None, redoc_url=None)
    app.add_middleware(
        TrustedHostMiddleware, allowed_hosts=["localhost", "127.0.0.1", "testserver"]
    )
    app.mount("/static", StaticFiles(directory=ROOT / "web"), name="assets")

    @app.middleware("http")
    async def local_only(request, call_next):
        # Browser requests from unrelated sites must not mutate the local queue.
        if (
            request.method not in ("GET", "HEAD")
            and request.headers.get("origin")
            and request.headers["origin"] != str(request.base_url).rstrip("/")
        ):
            return JSONResponse(status_code=403, content={"detail": "仅允许本地同源请求。"})
        response = await call_next(request)
        response.headers["Cache-Control"] = "no-store"
        response.headers["Content-Security-Policy"] = (
            "default-src 'self'; img-src 'self' data:; style-src 'self' 'unsafe-inline'; frame-ancestors 'none'; object-src 'none'; base-uri 'none'"
        )
        response.headers["X-Content-Type-Options"] = "nosniff"
        return response

    @app.exception_handler(RequestValidationError)
    async def validation_error(request, exc):
        # Default validation errors may echo a private message or a header.
        return JSONResponse(
            {"detail": "请检查请求参数。消息应为 1 至 500 个字符，不能只有号码或符号。"},
            status_code=422,
        )

    @app.exception_handler(Conflict)
    async def conflict(request, exc):
        return JSONResponse({"detail": str(exc)}, status_code=409)

    @app.exception_handler(Missing)
    async def missing(request, exc):
        return JSONResponse({"detail": str(exc)}, status_code=404)

    @app.get("/", include_in_schema=False)
    def home():
        return FileResponse(ROOT / "web/index.html", media_type="text/html")

    @app.get("/health")
    def health():
        return {"status": "ok", "mode": engine.mode, "version": engine.version}

    @app.get("/api/meta")
    def metadata():
        return {
            **health(),
            "intents": {k: {"title": v.title, "queue": v.queue} for k, v in INTENTS.items()},
            "thresholds": engine.thresholds,
        }

    @app.get("/api/report")
    def report():
        report_path = ROOT / "reports/metrics.json"
        if not report_path.exists():
            raise HTTPException(status_code=404, detail="找不到实验报告文件。")
        return FileResponse(report_path, media_type="application/json")

    @app.post("/api/predict")
    def predict(message: Message):
        with slots:
            return engine.classify(message.text)

    @app.post("/api/tickets")
    def create_ticket(
        message: Message,
        idempotency_key: Annotated[
            str | None, Header(min_length=1, max_length=96, pattern=r"^[a-zA-Z0-9._:-]+$")
        ] = None,
    ):
        key = idempotency_key or uuid4().hex
        existing = store.lookup(key, message.text)
        if existing:
            return existing
        return store.add(key, message.text, predict(message))

    @app.get("/api/tickets")
    def list_tickets(
        state: Literal["all", "review", "routed", "reviewed"] = "all",
        limit: int = Query(default=30, ge=1, le=100),
        offset: int = Query(default=0, ge=0, le=1000000),
    ):
        return store.page(state, limit, offset)

    @app.post("/api/tickets/{ticket_id}/review")
    def review(ticket_id: str, choice: Review):
        return store.review(ticket_id, choice.revision, choice.label)

    return app
