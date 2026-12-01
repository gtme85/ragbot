"""Сквозная проверка RAGService с поддельным клиентом OpenRouter: весь конвейер без сети."""
from types import SimpleNamespace

import numpy as np
import pytest

from app.config import Settings
from app.rag import RAGService
from app.tracing import Tracing  # noqa: F401
from tests.test_retrieval import make_index


class FakeEmbeddings:
    async def create(self, model, input):
        v = np.zeros(8, dtype=np.float32)
        v[0] = 1.0                                     # ближе всего к чанку 0 (статья A)
        return SimpleNamespace(data=[SimpleNamespace(embedding=v.tolist())])


class FakeStream:
    def __init__(self, pieces):
        self.pieces = pieces

    def __aiter__(self):
        return self._gen()

    async def _gen(self):
        for p in self.pieces:
            yield SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content=p))], usage=None)
        yield SimpleNamespace(choices=[], usage=SimpleNamespace(prompt_tokens=100, completion_tokens=7))


class FakeChat:
    async def create(self, model, messages, max_tokens, stream=False, **kw):
        prompt = messages[-1]["content"]
        if "ranking" in prompt:                        # вызов reranker'а
            content = "[0, 1, 2]"
        else:                                          # вызов генерации
            content = "Do this [1]."
        if stream:
            return FakeStream(["Do ", "this ", "[1]."])
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=content))],
                               usage=SimpleNamespace(prompt_tokens=50, completion_tokens=5))


def fake_client():
    return SimpleNamespace(embeddings=FakeEmbeddings(),
                           chat=SimpleNamespace(completions=FakeChat()))


def service(tracing=None):
    s = Settings(_env_file=None, openrouter_api_key="test", n_candidates=4, rerank_k=3, top_k=3)
    return RAGService(s, index=make_index(), client=fake_client(), tracing=tracing)


@pytest.mark.asyncio
async def test_answer_end_to_end():
    a = await service().answer("how?")
    assert a.answer == "Do this [1]."
    assert a.sources == [{"n": 1, "title": "Title A", "url": "https://x/A"}]
    assert set(a.timings_ms) == {"retrieval", "generation"}
    assert a.usage["generation"] == {"input": 50, "output": 5}


@pytest.mark.asyncio
async def test_answer_stream_events():
    events = [e async for e in service().answer_stream("how?")]
    tokens = "".join(e["data"] for e in events if e["event"] == "token")
    done = events[-1]
    assert tokens == "Do this [1]."
    assert done["event"] == "done"
    assert done["data"]["sources"][0]["title"] == "Title A"
    assert done["data"]["usage"]["generation"] == {"input": 100, "output": 7}
