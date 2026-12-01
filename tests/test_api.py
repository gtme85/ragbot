"""Тесты HTTP API: ключи, лимиты, валидация, ответы, стриминг, ошибки провайдера."""
import httpx
import openai
import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.main import create_app
from app.security import RateLimiter
from app.tracing import Tracing
from tests.test_rag import service

KEY = "test-key"


def client(rate_limit=100, rag=None):
    s = Settings(_env_file=None, openrouter_api_key="test", api_keys=f"{KEY},other-key", rate_limit_per_minute=rate_limit)
    return TestClient(create_app(settings=s, rag=rag or service()))


def test_health_without_key():
    with client() as c:
        r = c.get("/health")
        assert r.status_code == 200 and r.json()["chunks"] == 8


@pytest.mark.parametrize("headers", [{}, {"X-API-Key": "wrong"}])
def test_ask_requires_valid_key(headers):
    with client() as c:
        r = c.post("/v1/ask", json={"question": "how?"}, headers=headers)
        assert r.status_code == 401


def test_ask_ok():
    with client() as c:
        r = c.post("/v1/ask", json={"question": "  how do I do it?  "}, headers={"X-API-Key": KEY})
        body = r.json()
        assert r.status_code == 200
        assert body["answer"] == "Do this [1]."
        assert body["sources"][0]["url"] == "https://x/A"
        assert body["request_id"] == r.headers["X-Request-ID"]


def test_request_id_passthrough():
    with client() as c:
        r = c.post("/v1/ask", json={"question": "how?"}, headers={"X-API-Key": KEY, "X-Request-ID": "abc-123"})
        assert r.json()["request_id"] == "abc-123"


@pytest.mark.parametrize("q", ["", "  a ", "x" * 1001])
def test_ask_validation(q):
    with client() as c:
        r = c.post("/v1/ask", json={"question": q}, headers={"X-API-Key": KEY})
        assert r.status_code == 422


def test_rate_limit_per_key():
    with client(rate_limit=2) as c:
        h = {"X-API-Key": KEY}
        codes = [c.post("/v1/ask", json={"question": "how?"}, headers=h).status_code for _ in range(3)]
        assert codes == [200, 200, 429]
        # у другого ключа свой счётчик
        assert c.post("/v1/ask", json={"question": "how?"}, headers={"X-API-Key": "other-key"}).status_code == 200


def test_rate_limiter_window_slides():
    rl = RateLimiter(limit=2, window=60)
    assert rl.check("k", now=0) == 0 and rl.check("k", now=1) == 0
    assert rl.check("k", now=2) > 0          # третий в ту же минуту — нельзя
    assert rl.check("k", now=61) == 0        # первый вышел из окна — можно


def test_stream_events():
    with client() as c:
        with c.stream("POST", "/v1/ask/stream", json={"question": "how?"}, headers={"X-API-Key": KEY}) as r:
            assert r.status_code == 200
            assert r.headers["content-type"].startswith("text/event-stream")
            text = "".join(r.iter_text())
    events = [line.split(": ", 1)[1] for line in text.splitlines() if line.startswith("event: ")]
    assert events[0] == "start" and events[-1] == "done" and events.count("token") == 3


def test_feedback_accepted():
    with client() as c:
        r = c.post("/v1/feedback", json={"request_id": "abc", "score": -1, "comment": "wrong"},
                   headers={"X-API-Key": KEY})
        assert r.status_code == 202 and r.json()["traced"] is False   # трейсинг в тестах выключен


def test_feedback_rejects_bad_score():
    with client() as c:
        r = c.post("/v1/feedback", json={"request_id": "abc", "score": 5}, headers={"X-API-Key": KEY})
        assert r.status_code == 422


class BrokenRag:
    """RAG, у которого провайдер модели отвечает ошибкой."""
    def __init__(self, exc):
        self.exc = exc
        self.index = service().index
        self.tracing = Tracing()

    async def answer(self, q, **kw):
        raise self.exc


def test_provider_error_is_502():
    exc = openai.APIError("boom", request=httpx.Request("POST", "https://x"), body=None)
    with client(rag=BrokenRag(exc)) as c:
        r = c.post("/v1/ask", json={"question": "how?"}, headers={"X-API-Key": KEY})
        assert r.status_code == 502


def test_provider_timeout_is_504():
    exc = openai.APITimeoutError(request=httpx.Request("POST", "https://x"))
    with client(rag=BrokenRag(exc)) as c:
        r = c.post("/v1/ask", json={"question": "how?"}, headers={"X-API-Key": KEY})
        assert r.status_code == 504
