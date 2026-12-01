"""Поиск: векторы → reranker → лимит на статью → расширение контекста.

Каждый этап — отдельный метод: на следующем шаге каждый завернём в span Langfuse.
"""
import json
import re
from collections import defaultdict
from dataclasses import dataclass, field

import numpy as np
from openai import AsyncOpenAI

from app.config import Settings
from app.llm import usage_dict
from app.prompts import RERANK_PROMPT
from app.tracing import Tracing


class Index:
    """Чанки и их векторы. Загружается один раз при старте сервиса."""

    def __init__(self, chunks: list[dict], vecs: np.ndarray):
        if len(chunks) != len(vecs):
            raise ValueError(f"chunks ({len(chunks)}) и vecs ({len(vecs)}) не совпадают по длине")
        self.chunks = chunks
        self.vecs = vecs
        self.article_chunks: dict[str, list[int]] = defaultdict(list)
        for i, c in enumerate(chunks):
            self.article_chunks[c["article_id"]].append(i)   # порядок = порядок в статье

    @classmethod
    def load(cls, chunks_path: str, vecs_path: str) -> "Index":
        with open(chunks_path) as f:
            chunks = [json.loads(line) for line in f]
        return cls(chunks, np.load(vecs_path))

    def body(self, i: int) -> str:
        """Текст чанка без первой строки 'Article: ...'."""
        text = self.chunks[i]["text"]
        return text.split("\n", 1)[1] if "\n" in text else ""


def parse_rerank_output(text: str, n_candidates: int) -> list[int]:
    """'[3, 0, 7]' → [3, 0, 7]; мусор, дубли и номера вне диапазона отбрасываются."""
    m = re.search(r"\[[\d,\s]*\]", text or "")
    if not m:
        return []
    try:
        ids = [int(x) for x in json.loads(m.group())]
    except ValueError:
        return []
    return [j for j in dict.fromkeys(ids) if 0 <= j < n_candidates]


def limit_per_article(index: Index, idxs: list[int], k: int, max_per_article: int) -> list[int]:
    out, count = [], {}
    for i in idxs:
        a = index.chunks[i]["article_id"]
        if count.get(a, 0) < max_per_article:
            out.append(i)
            count[a] = count.get(a, 0) + 1
        if len(out) == k:
            break
    return out


def expand(index: Index, selected: list[int], max_article_chars: int, window: int) -> list[dict]:
    """Выбранные чанки → источники для модели (одна статья = один источник)."""
    groups: dict[str, set[int]] = {}
    for i in selected:
        a = index.chunks[i]["article_id"]
        all_i = index.article_chunks[a]
        if sum(len(index.body(j)) for j in all_i) <= max_article_chars:
            keep = set(all_i)
        else:
            pos = all_i.index(i)
            keep = set(all_i[max(0, pos - window): pos + window + 1])
        groups.setdefault(a, set()).update(keep)

    docs = []
    for a, idxs in groups.items():
        ordered = [j for j in index.article_chunks[a] if j in idxs]
        parts, prev = [], None
        for j in ordered:
            if prev is not None and j != prev + 1:
                parts.append("[...]")
            parts.append(index.body(j))
            prev = j
        first = index.chunks[ordered[0]]
        docs.append({
            "article_id": a,
            "url": first["url"],
            "title": first["title"],
            "text": f"Article: {first['title']}\n" + "\n".join(parts),
        })
    return docs


@dataclass
class RetrievalResult:
    docs: list[dict]
    candidates: list[int] = field(default_factory=list)
    reranked: list[int] = field(default_factory=list)
    selected: list[int] = field(default_factory=list)
    rerank_ok: bool = True
    usage: dict = field(default_factory=dict)   # токены reranker'а


class Retriever:
    def __init__(self, s: Settings, client: AsyncOpenAI, index: Index, tracing: Tracing | None = None):
        self.s = s
        self.client = client
        self.index = index
        self.tracing = tracing or Tracing()      # без аргументов = выключен

    def _brief(self, i: int) -> dict:
        """Короткое описание чанка для трейса: id и заголовок, без полного текста."""
        c = self.index.chunks[i]
        return {"chunk_id": c["chunk_id"], "title": c["title"]}

    async def embed_query(self, question: str) -> np.ndarray:
        r = await self.client.embeddings.create(model=self.s.embed_model, input=[question])
        v = np.array(r.data[0].embedding, dtype=np.float32)
        return v / np.linalg.norm(v)

    def vector_top(self, qv: np.ndarray, n: int) -> list[int]:
        scores = self.index.vecs @ qv
        top = np.argpartition(-scores, n)[:n]          # быстрее полной сортировки на 14,6 тыс.
        return [int(i) for i in top[np.argsort(-scores[top])]]

    async def rerank(self, question: str, cand: list[int], k: int) -> tuple[list[int], bool, dict]:
        passages = "\n\n".join(f"[{j}] {self.index.chunks[i]['text']}" for j, i in enumerate(cand))
        r = await self.client.chat.completions.create(
            model=self.s.rerank_model,
            max_tokens=self.s.max_tokens,
            messages=[{"role": "user", "content": RERANK_PROMPT.format(
                question=question, passages=passages, k=k)}],
        )
        ids = parse_rerank_output(r.choices[0].message.content, len(cand))
        if not ids:
            return cand[:k], False, usage_dict(r.usage)      # запасной вариант: порядок векторов
        order = [cand[j] for j in ids]
        order += [i for i in cand if i not in order]
        return order[:k], True, usage_dict(r.usage)

    async def retrieve(self, question: str) -> RetrievalResult:
        t = self.tracing
        with t.observation("embed-query", as_type="embedding", model=self.s.embed_model, input=question):
            qv = await self.embed_query(question)

        with t.observation("vector-search", as_type="retriever",
                           input={"n_candidates": self.s.n_candidates}) as o:
            cand = self.vector_top(qv, self.s.n_candidates)
            o.update(output=[self._brief(i) for i in cand])

        with t.observation("rerank", as_type="generation", model=self.s.rerank_model,
                           input={"question": question, "candidates": [self._brief(i) for i in cand]}) as o:
            reranked, ok, usage = await self.rerank(question, cand, self.s.rerank_k)
            o.update(output=[self._brief(i) for i in reranked], usage_details=usage,
                     metadata={"fallback_to_vector_order": not ok},
                     level="DEFAULT" if ok else "WARNING")

        with t.observation("select-and-expand", input={
                "top_k": self.s.top_k, "max_per_article": self.s.max_per_article}) as o:
            selected = limit_per_article(self.index, reranked, self.s.top_k, self.s.max_per_article)
            docs = expand(self.index, selected, self.s.max_article_chars, self.s.window)
            o.update(output=[{"title": d["title"], "url": d["url"], "chars": len(d["text"])} for d in docs],
                     metadata={"context_chars": sum(len(d["text"]) for d in docs)})

        return RetrievalResult(docs, cand, reranked, selected, ok, usage)
