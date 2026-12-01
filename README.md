# Wix Help Center RAG bot

A production-style customer-support bot that answers questions from a real help center
(6,221 Wix Help Center articles) with cited sources, measured end-to-end on 200 real
customer questions.

## Results

Evaluated on the full knowledge base (6,221 articles, 14,599 chunks) with the
[WixQA](https://huggingface.co/datasets/Wix/WixQA) expert-written set: 200 real customer
questions with expert answers.

| Metric | Result | How it's measured |
|---|---|---|
| Retrieval Hit@5 | **90%** | correct article among the 5 retrieved chunks |
| Correctness | **91%** | LLM judge vs. expert answer (Haiku, failures re-checked by Sonnet) |
| Faithfulness | **99%** | LLM judge: every claim supported by the retrieved articles |
| Off-topic refusal | **100%** | bot declines non-Wix questions |
| Latency | ~4–5 s (first token ~1.5 s with streaming) | Langfuse traces |
| Cost | ~$0.0015 per question | token usage |

### What moved the numbers

| Change | Hit@5 | Correctness |
|---|---|---|
| Vector search only | 75% | — |
| + LLM reranker (top-20 → top-10) | 89% | |
| + max 2 chunks per article | 90% | |
| + expand to full article / neighbouring chunks | 90% | 91% |

Tried and rejected with measurements: hybrid BM25 + vectors (worse than vectors at the
same candidate count), 50 reranker candidates instead of 20 (+0.5 pp for +1 s and 2.4× cost).

## Architecture

```
question ─▶ embedding ─▶ vector search (top-20) ─▶ LLM rerank (top-10)
        ─▶ ≤2 chunks per article (top-5) ─▶ expand to article / neighbours
        ─▶ answer generation with [n] citations ─▶ JSON or SSE stream
```

- **API**: FastAPI — `/v1/ask`, `/v1/ask/stream` (SSE), `/v1/feedback`, `/health`;
  API keys, per-key rate limit, concurrency cap, 502/504 on provider errors.
- **Models** (via OpenRouter): `text-embedding-3-small`, Claude Haiku 5.5 for reranking and answers.
- **Observability**: Langfuse — one trace per request with a span per pipeline step,
  token usage, time to first token, user 👍/👎 attached as a score. Tracing can never
  break a request.
- **Evals**: Promptfoo + calibrated LLM judges; CI blocks PRs that drop below quality thresholds.
- **Deploy**: Docker Compose + Caddy (automatic HTTPS), auto-deploy after green CI.

## Project layout

```
app/        config, retrieval, generation, tracing, API
evals/      smoke eval set (30 questions), Promptfoo config, threshold check
tests/      36 unit/API/tracing tests (no network, no LLM calls)
deploy/     Caddyfile
.github/    CI (tests + docker build), Evals (quality gates), Deploy
```

## Run locally

```bash
cp .env.example .env            # OPENROUTER_API_KEY, API_KEYS, optional LANGFUSE_*
# put chunks_full.jsonl and chunk_vecs_full.npy into data/
docker compose up -d --build
curl -s localhost:8000/v1/ask -H "X-API-Key: $KEY" -H "Content-Type: application/json" \
  -d '{"question": "How do I unpublish my site?"}'
```

Tests: `pip install -r requirements-dev.txt && pytest -q`

Deployment: see [deploy/DEPLOY.md](deploy/DEPLOY.md).
