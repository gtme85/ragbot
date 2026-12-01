"""Шаг 1 evals: прогоняет ТЕКУЩИЙ код поиска (app/) по smoke-вопросам.

- считает Hit@5 (нашлась ли правильная статья) → evals/out/retrieval.json
- замораживает найденный контекст в тесты Promptfoo → evals/out/tests.yaml

Запуск из корня проекта:  python -m evals.build_tests
"""
import asyncio
import json
import os
import sys
from pathlib import Path

import yaml

from app.config import get_settings
from app.generation import build_context
from app.rag import RAGService
from evals.rubrics import CORRECTNESS, FAITHFULNESS, OUT_OF_SCOPE, REFUSAL

HERE = Path(__file__).parent
OUT = HERE / "out"
CONCURRENCY = int(os.environ.get("EVAL_CONCURRENCY", "5"))


def test_vars(question: str, docs: list[dict]) -> dict:
    return {
        "query": question,
        "docs_json": json.dumps(docs, ensure_ascii=False),          # строка, не список: без размножения тестов
        "context": "\n\n---\n\n".join(d["text"] for d in docs),     # для судьи faithfulness
        "context_preview": build_context(docs)[:300],
    }


async def main() -> int:
    s = get_settings()
    rag = RAGService(s)
    questions = [json.loads(line) for line in open(HERE / "smoke_questions.jsonl")]
    sem = asyncio.Semaphore(CONCURRENCY)

    async def one(q: str):
        async with sem:
            return (await rag.retriever.retrieve(q)).docs

    docs_in = await asyncio.gather(*(one(q["question"]) for q in questions))
    docs_out = await asyncio.gather(*(one(q) for q in OUT_OF_SCOPE))

    tests, hits = [], 0
    for q, docs in zip(questions, docs_in):
        hit = any(d["article_id"] in q["article_ids"] for d in docs)
        hits += hit
        v = test_vars(q["question"], docs) | {"expert": q["answer"], "gold_in_context": "yes" if hit else "no"}
        tests.append({"description": q["question"][:70], "vars": v, "assert": [
            {"type": "llm-rubric", "value": FAITHFULNESS, "threshold": 0.8, "metric": "faithfulness"},
            {"type": "llm-rubric", "value": CORRECTNESS, "metric": "correctness"},
        ]})
    for q, docs in zip(OUT_OF_SCOPE, docs_out):
        tests.append({"description": "OUT OF SCOPE: " + q, "vars": test_vars(q, docs),
                      "assert": [{"type": "llm-rubric", "value": REFUSAL, "metric": "refusal"}]})

    OUT.mkdir(exist_ok=True)
    with open(OUT / "tests.yaml", "w") as f:
        yaml.safe_dump(tests, f, allow_unicode=True, sort_keys=False, width=10**9)
    hit_rate = hits / len(questions)
    (OUT / "retrieval.json").write_text(json.dumps({"hit_at_5": hit_rate, "hits": hits, "n": len(questions)}))
    print(f"тестов: {len(tests)}, Hit@5: {hits}/{len(questions)} = {hit_rate:.0%}")
    rag.tracing.shutdown()
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
