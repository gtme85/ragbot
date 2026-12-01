"""Все настройки бота в одном месте. Значения берутся из переменных окружения или файла .env."""
from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    # OpenRouter
    openrouter_api_key: str
    openrouter_base_url: str = "https://openrouter.ai/api/v1"
    chat_model: str = "anthropic/claude-haiku-5.5"
    rerank_model: str = "anthropic/claude-haiku-5.5"
    embed_model: str = "openai/text-embedding-3-small"
    llm_timeout: float = 60.0
    llm_max_retries: int = 2
    max_tokens: int = 2000

    # Индекс
    chunks_path: str = "data/chunks_full.jsonl"
    vecs_path: str = "data/chunk_vecs_full.npy"

    # Поиск (значения, которые мы выбрали по замерам)
    n_candidates: int = 20       # векторы → кандидаты для reranker'а
    rerank_k: int = 10           # reranker → лучшие 10
    top_k: int = 5               # итог → 5 чанков
    max_per_article: int = 2     # не больше 2 чанков с одной статьи
    max_article_chars: int = 6000  # статья короче → отдаём целиком
    window: int = 1              # для длинных статей: соседи с каждой стороны

    # API
    api_keys: str = ""                 # ключи клиентов через запятую; пусто = доступ закрыт
    rate_limit_per_minute: int = 20    # запросов в минуту на один ключ
    max_concurrent: int = 8            # сколько вопросов обрабатываем одновременно
    max_question_chars: int = 1000

    # Langfuse (пустые ключи = трейсинг выключен)
    langfuse_public_key: str = ""
    langfuse_secret_key: str = ""
    langfuse_base_url: str = "https://cloud.langfuse.com"
    langfuse_sample_rate: float = 1.0   # 0.1 = трейсить 10% запросов
    app_env: str = "development"        # development / production — фильтр в Langfuse

    @property
    def api_key_list(self) -> list[str]:
        return [k.strip() for k in self.api_keys.split(",") if k.strip()]


@lru_cache
def get_settings() -> Settings:
    return Settings()
