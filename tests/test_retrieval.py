"""Юнит-тесты логики поиска и генерации на маленьком искусственном индексе, без вызовов LLM."""
from types import SimpleNamespace

import numpy as np
import pytest

from app.config import Settings
from app.generation import build_context, extract_citations
from app.retrieval import Index, Retriever, expand, limit_per_article, parse_rerank_output


def make_index():
    # статья A: 3 коротких чанка; статья B: 4 длинных чанка; статья C: 1 чанк
    chunks = []
    for a, n, size in [("A", 3, 100), ("B", 4, 3000), ("C", 1, 50)]:
        for i in range(n):
            chunks.append({"chunk_id": f"{a}_{i}", "article_id": a, "url": f"https://x/{a}",
                           "title": f"Title {a}", "text": f"Article: Title {a}\n{a}{i}:" + "x" * size})
    vecs = np.eye(len(chunks), dtype=np.float32)
    return Index(chunks, vecs)


def settings(**kw):
    return Settings(_env_file=None, openrouter_api_key="test", **kw)


# --- parse_rerank_output ---

def test_parse_rerank_normal():
    assert parse_rerank_output("[3, 0, 7]", 10) == [3, 0, 7]


def test_parse_rerank_with_text_dupes_and_out_of_range():
    assert parse_rerank_output("Here: [2, 2, 15, 1]", 10) == [2, 1]


def test_parse_rerank_garbage():
    assert parse_rerank_output("no idea", 10) == []
    assert parse_rerank_output(None, 10) == []


# --- limit_per_article ---

def test_limit_per_article_caps_each_article():
    idx = make_index()
    # 0,1,2 = A; 3..6 = B; 7 = C
    assert limit_per_article(idx, [0, 1, 2, 3, 4, 5, 7], k=5, max_per_article=2) == [0, 1, 3, 4, 7]


# --- expand ---

def test_expand_short_article_whole():
    idx = make_index()
    docs = expand(idx, [1], max_article_chars=6000, window=1)
    assert len(docs) == 1 and all(f"A{i}:" in docs[0]["text"] for i in range(3))


def test_expand_long_article_neighbors_and_gap_marker():
    idx = make_index()
    docs = expand(idx, [3, 6], max_article_chars=6000, window=0)   # B0 и B3, без соседей
    text = docs[0]["text"]
    assert "B0:" in text and "B3:" in text and "B1:" not in text and "[...]" in text


def test_expand_merges_chunks_of_same_article_into_one_source():
    idx = make_index()
    docs = expand(idx, [0, 7, 2], max_article_chars=6000, window=1)
    assert [d["article_id"] for d in docs] == ["A", "C"]


# --- vector_top ---

def test_vector_top_orders_by_similarity():
    idx = make_index()
    r = Retriever(settings(), client=None, index=idx)
    qv = np.zeros(8, dtype=np.float32)
    qv[5], qv[2] = 1.0, 0.5
    assert r.vector_top(qv, 2) == [5, 2]


# --- rerank (с поддельным клиентом) ---

class FakeChat:
    def __init__(self, content):
        self.content = content

    async def create(self, **kw):
        msg = SimpleNamespace(content=self.content)
        return SimpleNamespace(choices=[SimpleNamespace(message=msg)],
                               usage=SimpleNamespace(prompt_tokens=10, completion_tokens=2))


def fake_client(content):
    return SimpleNamespace(chat=SimpleNamespace(completions=FakeChat(content)))


@pytest.mark.asyncio
async def test_rerank_uses_model_order_and_fills_up():
    idx = make_index()
    r = Retriever(settings(), fake_client("[2, 0]"), idx)
    order, ok, usage = await r.rerank("q", cand=[5, 6, 7, 1], k=3)
    assert ok and order == [7, 5, 6] and usage == {"input": 10, "output": 2}


@pytest.mark.asyncio
async def test_rerank_fallback_on_garbage():
    idx = make_index()
    r = Retriever(settings(), fake_client("sorry"), idx)
    order, ok, _ = await r.rerank("q", cand=[5, 6, 7], k=2)
    assert not ok and order == [5, 6]


# --- генерация ---

def test_citations_map_to_docs():
    docs = [{"title": "T1", "url": "u1"}, {"title": "T2", "url": "u2"}]
    assert extract_citations("a [2] b [1][2] c [9]", docs) == [
        {"n": 1, "title": "T1", "url": "u1"}, {"n": 2, "title": "T2", "url": "u2"}]


def test_build_context_numbering():
    docs = [{"url": "u1", "text": "t1"}, {"url": "u2", "text": "t2"}]
    assert build_context(docs).startswith("[1] URL: u1\nt1\n\n[2] URL: u2")
