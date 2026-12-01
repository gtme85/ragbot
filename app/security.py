"""Доступ к API: проверка ключа и ограничение частоты запросов."""
import secrets
import time
from collections import defaultdict, deque

from fastapi import Depends, Header, HTTPException, Request

from app.config import Settings


class RateLimiter:
    """Скользящее окно в памяти процесса: не больше `limit` запросов за `window` секунд на ключ.

    Подходит для одного процесса. Если запускать несколько воркеров или серверов,
    счётчик нужно держать в общем хранилище (обычно Redis).
    """

    def __init__(self, limit: int, window: float = 60.0):
        self.limit = limit
        self.window = window
        self.hits: dict[str, deque] = defaultdict(deque)

    def check(self, key: str, now: float | None = None) -> float:
        """0 — можно; иначе сколько секунд подождать."""
        now = time.monotonic() if now is None else now
        q = self.hits[key]
        while q and now - q[0] >= self.window:
            q.popleft()
        if len(q) >= self.limit:
            return self.window - (now - q[0])
        q.append(now)
        return 0.0


def get_settings_from_app(request: Request) -> Settings:
    return request.app.state.settings


def require_api_key(request: Request, x_api_key: str | None = Header(default=None),
                    s: Settings = Depends(get_settings_from_app)) -> str:
    keys = s.api_key_list
    if not x_api_key or not any(secrets.compare_digest(x_api_key, k) for k in keys):
        raise HTTPException(status_code=401, detail="Invalid or missing X-API-Key")
    wait = request.app.state.limiter.check(x_api_key)
    if wait > 0:
        raise HTTPException(status_code=429, detail="Rate limit exceeded",
                            headers={"Retry-After": str(int(wait) + 1)})
    return x_api_key
