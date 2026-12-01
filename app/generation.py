"""Генерация ответа по найденным статьям: обычная и потоковая."""
import re
from collections.abc import AsyncIterator

from openai import AsyncOpenAI

from app.config import Settings
from app.llm import usage_dict
from app.prompts import SYSTEM_V2


def build_context(docs: list[dict]) -> str:
    return "\n\n".join(f"[{n}] URL: {d['url']}\n{d['text']}" for n, d in enumerate(docs, 1))


def build_messages(question: str, docs: list[dict]) -> list[dict]:
    return [
        {"role": "system", "content": SYSTEM_V2},
        {"role": "user", "content": f"Sources:\n\n{build_context(docs)}\n\nQuestion: {question}"},
    ]


def extract_citations(text: str, docs: list[dict]) -> list[dict]:
    """Номера [n] из ответа → список статей со ссылками (без дублей, по порядку номеров)."""
    nums = sorted({int(n) for n in re.findall(r"\[(\d+)\]", text or "") if 1 <= int(n) <= len(docs)})
    return [{"n": n, "title": docs[n - 1]["title"], "url": docs[n - 1]["url"]} for n in nums]


async def generate(client: AsyncOpenAI, s: Settings, question: str, docs: list[dict]) -> tuple[str, dict]:
    r = await client.chat.completions.create(
        model=s.chat_model, max_tokens=s.max_tokens, messages=build_messages(question, docs))
    return r.choices[0].message.content or "", usage_dict(r.usage)


async def generate_stream(client: AsyncOpenAI, s: Settings, question: str, docs: list[dict],
                          usage_out: dict) -> AsyncIterator[str]:
    """Отдаёт текст кусками по мере генерации. Токены пишет в usage_out в конце потока."""
    stream = await client.chat.completions.create(
        model=s.chat_model, max_tokens=s.max_tokens, messages=build_messages(question, docs),
        stream=True, stream_options={"include_usage": True})
    async for chunk in stream:
        if chunk.choices and chunk.choices[0].delta.content:
            yield chunk.choices[0].delta.content
        if getattr(chunk, "usage", None):
            usage_out.update(usage_dict(chunk.usage))
