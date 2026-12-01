"""Асинхронный клиент OpenRouter. Один на всё приложение: FastAPI обслуживает много запросов параллельно."""
from openai import AsyncOpenAI

from app.config import Settings


def make_client(s: Settings) -> AsyncOpenAI:
    return AsyncOpenAI(
        base_url=s.openrouter_base_url,
        api_key=s.openrouter_api_key,
        timeout=s.llm_timeout,
        max_retries=s.llm_max_retries,
    )


def usage_dict(usage) -> dict:
    """Токены из ответа OpenAI-совместимого API в простой словарь (для логов и Langfuse)."""
    if usage is None:
        return {}
    return {"input": usage.prompt_tokens or 0, "output": getattr(usage, "completion_tokens", 0) or 0}
