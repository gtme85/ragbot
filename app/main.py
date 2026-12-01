"""HTTP API бота поддержки.

Запуск:  uvicorn app.main:app --host 0.0.0.0 --port 8000
Документация (Swagger):  http://localhost:8000/docs
"""
import asyncio
import json
import logging
import uuid
from contextlib import asynccontextmanager
from typing import Literal

import openai
from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field, field_validator

from app.config import Settings, get_settings
from app.rag import RAGService
from app.security import RateLimiter, require_api_key
from app.tracing import user_id_for_key

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("ragbot")


class _SkipHealthLogs(logging.Filter):
    """Docker дёргает /health каждые 30 с — не засоряем этим логи."""
    def filter(self, record: logging.LogRecord) -> bool:
        return "GET /health" not in record.getMessage()


logging.getLogger("uvicorn.access").addFilter(_SkipHealthLogs())


# ---------- схемы запросов и ответов ----------

class AskRequest(BaseModel):
    question: str = Field(min_length=3, max_length=1000, examples=["How do I unpublish my site?"])

    @field_validator("question")
    @classmethod
    def strip(cls, v: str) -> str:
        v = v.strip()
        if len(v) < 3:
            raise ValueError("question is too short")
        return v


class Source(BaseModel):
    n: int
    title: str
    url: str


class AskResponse(BaseModel):
    request_id: str
    answer: str
    sources: list[Source]
    timings_ms: dict


class FeedbackRequest(BaseModel):
    request_id: str
    score: Literal[1, -1] = Field(description="1 = 👍, -1 = 👎")
    comment: str | None = Field(default=None, max_length=2000)


# ---------- приложение ----------

def create_app(settings: Settings | None = None, rag: RAGService | None = None) -> FastAPI:
    """Фабрика: в тестах передаём поддельный RAGService, в продакшене всё создаётся при старте."""

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        s = settings or get_settings()
        app.state.settings = s
        app.state.rag = rag or RAGService(s)          # индекс грузится один раз здесь
        app.state.limiter = RateLimiter(s.rate_limit_per_minute)
        app.state.slots = asyncio.Semaphore(s.max_concurrent)
        if not s.api_key_list:
            log.warning("API_KEYS не задан: все запросы к /v1/* будут отклонены")
        log.info("index loaded: %d chunks", len(app.state.rag.index.chunks))
        yield
        app.state.rag.tracing.shutdown()              # дослать трейсы из буфера перед остановкой

    app = FastAPI(title="Wix Help Center RAG bot", version="1.0.0", lifespan=lifespan)

    @app.middleware("http")
    async def add_request_id(request: Request, call_next):
        request.state.request_id = request.headers.get("X-Request-ID") or str(uuid.uuid4())
        response = await call_next(request)
        response.headers["X-Request-ID"] = request.state.request_id
        return response

    @app.get("/health")
    async def health(request: Request):
        return {"status": "ok", "chunks": len(request.app.state.rag.index.chunks)}

    @app.post("/v1/ask", response_model=AskResponse)
    async def ask(body: AskRequest, request: Request, api_key: str = Depends(require_api_key)):
        async with request.app.state.slots:
            try:
                a = await request.app.state.rag.answer(body.question, request_id=request.state.request_id,
                                                       user_id=user_id_for_key(api_key))
            except openai.APITimeoutError:
                raise HTTPException(504, "Model provider timed out")
            except openai.APIError as e:
                log.exception("LLM provider error")
                raise HTTPException(502, f"Model provider error: {type(e).__name__}")
        return AskResponse(request_id=request.state.request_id, answer=a.answer,
                           sources=a.sources, timings_ms=a.timings_ms)

    @app.post("/v1/ask/stream")
    async def ask_stream(body: AskRequest, request: Request, api_key: str = Depends(require_api_key)):
        rag: RAGService = request.app.state.rag
        slots: asyncio.Semaphore = request.app.state.slots
        rid = request.state.request_id

        async def events():
            def sse(event: str, data) -> str:
                return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"

            yield sse("start", {"request_id": rid})
            async with slots:
                try:
                    async for e in rag.answer_stream(body.question, request_id=rid,
                                                     user_id=user_id_for_key(api_key)):
                        if await request.is_disconnected():   # клиент ушёл — не тратим токены
                            return
                        yield sse(e["event"], e["data"])
                except openai.APIError as e:
                    log.exception("LLM provider error (stream)")
                    yield sse("error", {"message": f"Model provider error: {type(e).__name__}"})

        return StreamingResponse(events(), media_type="text/event-stream",
                                 headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})

    @app.post("/v1/feedback", status_code=202, dependencies=[Depends(require_api_key)])
    async def feedback(body: FeedbackRequest, request: Request):
        traced = request.app.state.rag.tracing.score(
            body.request_id, name="user_feedback", value=body.score, comment=body.comment)
        log.info("feedback request_id=%s score=%s traced=%s", body.request_id, body.score, traced)
        return {"status": "accepted", "traced": traced}

    return app


app = create_app()
