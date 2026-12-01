"""Трейсинг с настоящим Langfuse SDK, но без сети: спаны перехватываются в памяти."""
import uuid

import pytest
from langfuse import Langfuse
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from app.tracing import NULL, Tracing, user_id_for_key
from tests.test_rag import service

STEPS = {"embed-query", "vector-search", "rerank", "select-and-expand", "answer"}


@pytest.fixture
def traced():
    exporter = InMemorySpanExporter()
    # у каждого теста свой public_key: Langfuse — синглтон на ключ
    lf = Langfuse(public_key=f"pk-lf-test-{uuid.uuid4().hex}", secret_key="sk-lf-test", base_url="http://127.0.0.1:9",
                  span_exporter=exporter)
    yield Tracing(client=lf), lf, exporter
    exporter.clear()


def spans_of_trace(exporter, trace_id_hex):
    return [s for s in exporter.get_finished_spans() if format(s.context.trace_id, "032x") == trace_id_hex]


@pytest.mark.asyncio
async def test_answer_creates_full_trace(traced):
    tracing, lf, exporter = traced
    rid = "req-answer-1"
    a = await service(tracing).answer("how?", request_id=rid, user_id="key_abc")
    lf.flush()
    assert a.answer == "Do this [1]."

    spans = spans_of_trace(exporter, tracing.trace_id_for(rid))
    by_name = {s.name: s for s in spans}
    assert {"rag-answer"} | STEPS <= set(by_name)           # корень + все этапы, в одном трейсе
    root = by_name["rag-answer"]
    for step in STEPS:                                      # каждый этап — прямой потомок корня
        assert by_name[step].parent.span_id == root.context.span_id


@pytest.mark.asyncio
async def test_same_request_id_gives_same_trace_id(traced):
    tracing, _, _ = traced
    assert tracing.trace_id_for("abc") == tracing.trace_id_for("abc") != tracing.trace_id_for("abd")


@pytest.mark.asyncio
async def test_stream_creates_trace_with_first_token_time(traced):
    tracing, lf, exporter = traced
    rid = "req-stream-1"
    events = [e async for e in service(tracing).answer_stream("how?", request_id=rid)]
    lf.flush()
    assert events[-1]["event"] == "done"

    spans = {s.name: s for s in spans_of_trace(exporter, tracing.trace_id_for(rid))}
    assert {"rag-answer-stream"} | STEPS <= set(spans)
    attrs = dict(spans["answer"].attributes)
    assert any("completion_start_time" in k for k in attrs)   # время первого токена записано


@pytest.mark.asyncio
async def test_disabled_tracing_is_noop():
    t = Tracing()                                # нет ключей
    assert not t.enabled and t.trace_id_for("x") is None and t.score("x", "f", 1) is False
    with t.observation("anything") as o:
        assert o is NULL
        o.update(output="ignored")


@pytest.mark.asyncio
async def test_broken_langfuse_does_not_break_answer():
    class Exploding:
        def start_as_current_observation(self, **kw):
            raise RuntimeError("langfuse is down")

        def create_score(self, **kw):
            raise RuntimeError("langfuse is down")

    t = Tracing(client=Exploding())
    t.trace_id_for = lambda rid: "0" * 32          # create_trace_id — локальная функция, без сети
    a = await service(t).answer("how?", request_id="r1")
    assert a.answer == "Do this [1]."
    assert t.score("r1", "user_feedback", 1) is False


def test_our_errors_are_not_swallowed(traced):
    tracing, _, _ = traced
    with pytest.raises(ValueError):
        with tracing.observation("will-fail"):
            raise ValueError("bug in our code")


def test_user_id_hides_api_key():
    uid = user_id_for_key("super-secret-key")
    assert uid.startswith("key_") and "secret" not in uid and uid == user_id_for_key("super-secret-key")
