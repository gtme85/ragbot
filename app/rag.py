"""RAG-сервис: поиск + генерация + трейсинг. FastAPI вызывает только этот модуль."""
import asyncio
import time
from collections.abc import AsyncIterator
from dataclasses import dataclass
from datetime import datetime, timezone

from app.config import Settings
from app.generation import build_messages, extract_citations, generate, generate_stream
from app.llm import make_client
from app.retrieval import Index, Retriever
from app.tracing import Tracing


@dataclass
class Answer:
    answer: str
    sources: list[dict]
    timings_ms: dict
    usage: dict


def make_tracing(s: Settings) -> Tracing:
    return Tracing(s.langfuse_public_key, s.langfuse_secret_key, s.langfuse_base_url,
                   environment=s.app_env, sample_rate=s.langfuse_sample_rate)


class RAGService:
    def __init__(self, s: Settings, index: Index | None = None, client=None, tracing: Tracing | None = None):
        self.s = s
        self.client = client or make_client(s)
        self.index = index or Index.load(s.chunks_path, s.vecs_path)
        self.tracing = tracing or make_tracing(s)
        self.retriever = Retriever(s, self.client, self.index, self.tracing)

    def _root(self, question: str, request_id: str | None, user_id: str | None, name: str):
        """Корневое наблюдение запроса + атрибуты трейса (имя, пользователь, теги)."""
        t = self.tracing
        trace_id = t.trace_id_for(request_id) if request_id else None
        attrs = t.attributes(trace_name=name, user_id=user_id, tags=[self.s.app_env],
                             metadata={"request_id": request_id or ""})
        root = t.observation(name, trace_id=trace_id, input={"question": question},
                             metadata={"request_id": request_id})
        return attrs, root

    async def answer(self, question: str, request_id: str | None = None, user_id: str | None = None) -> Answer:
        attrs, root_cm = self._root(question, request_id, user_id, "rag-answer")
        with attrs, root_cm as root:
            t0 = time.perf_counter()
            ret = await self.retriever.retrieve(question)
            t1 = time.perf_counter()
            with self.tracing.observation("answer", as_type="generation", model=self.s.chat_model,
                                          input=build_messages(question, ret.docs)) as gen:
                text, gen_usage = await generate(self.client, self.s, question, ret.docs)
                gen.update(output=text, usage_details=gen_usage)
            t2 = time.perf_counter()
            result = Answer(
                answer=text,
                sources=extract_citations(text, ret.docs),
                timings_ms={"retrieval": round((t1 - t0) * 1000), "generation": round((t2 - t1) * 1000)},
                usage={"rerank": ret.usage, "generation": gen_usage},
            )
            root.update(output={"answer": text, "sources": result.sources}, metadata={
                "request_id": request_id, "timings_ms": result.timings_ms, "rerank_ok": ret.rerank_ok})
        return result

    async def answer_stream(self, question: str, request_id: str | None = None,
                            user_id: str | None = None) -> AsyncIterator[dict]:
        """События для SSE: 'token' по кусочкам, в конце 'done' с источниками.

        Весь конвейер (с трейсингом) работает в отдельной задаче и кладёт события в очередь.
        Так блоки `with` трейсинга открываются и закрываются в одной задаче, без yield посередине:
        контекст OpenTelemetry не ломается. Если клиент отключился — задачу отменяем,
        генерация останавливается, а трейс закрывается с пометкой об отмене.
        """
        q: asyncio.Queue = asyncio.Queue()

        async def run():
            try:
                attrs, root_cm = self._root(question, request_id, user_id, "rag-answer-stream")
                with attrs, root_cm as root:
                    t0 = time.perf_counter()
                    ret = await self.retriever.retrieve(question)
                    t1 = time.perf_counter()
                    with self.tracing.observation("answer", as_type="generation", model=self.s.chat_model,
                                                  input=build_messages(question, ret.docs)) as gen:
                        usage: dict = {}
                        parts: list[str] = []
                        async for piece in generate_stream(self.client, self.s, question, ret.docs, usage):
                            if not parts:   # время первого токена — Langfuse покажет его отдельно
                                gen.update(completion_start_time=datetime.now(timezone.utc))
                            parts.append(piece)
                            q.put_nowait({"event": "token", "data": piece})
                        text = "".join(parts)
                        gen.update(output=text, usage_details=usage)
                    t2 = time.perf_counter()
                    sources = extract_citations(text, ret.docs)
                    timings = {"retrieval": round((t1 - t0) * 1000), "generation": round((t2 - t1) * 1000)}
                    root.update(output={"answer": text, "sources": sources}, metadata={
                        "request_id": request_id, "timings_ms": timings, "rerank_ok": ret.rerank_ok})
                    q.put_nowait({"event": "done", "data": {
                        "sources": sources, "timings_ms": timings,
                        "usage": {"rerank": ret.usage, "generation": usage}}})
            except Exception as e:
                q.put_nowait({"event": "_error", "data": e})
            finally:
                q.put_nowait(None)

        task = asyncio.create_task(run())
        try:
            while (ev := await q.get()) is not None:
                if ev["event"] == "_error":
                    raise ev["data"]
                yield ev
        finally:
            if not task.done():
                task.cancel()
