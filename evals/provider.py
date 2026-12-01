"""Провайдер Promptfoo: генерирует ответ ТЕКУЩИМ кодом app/ (промпт + модель) по замороженному контексту."""
import asyncio
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # корень проекта

from app.config import get_settings          # noqa: E402
from app.generation import generate          # noqa: E402
from app.llm import make_client              # noqa: E402

_settings = get_settings()


def call_api(prompt, options, context):
    v = (context or {}).get("vars", {})
    docs = json.loads(v["docs_json"])

    async def run():
        client = make_client(_settings)       # свой клиент на вызов: у каждого asyncio.run свой event loop
        try:
            return await generate(client, _settings, v["query"], docs)
        finally:
            await client.close()

    try:
        text, usage = asyncio.run(run())
    except Exception as e:
        return {"error": f"{type(e).__name__}: {e}"}
    return {"output": text, "tokenUsage": {"prompt": usage.get("input", 0),
                                           "completion": usage.get("output", 0),
                                           "total": usage.get("input", 0) + usage.get("output", 0)}}
