"""Трейсинг в Langfuse (Python SDK v5).

Главное правило: наблюдение не должно ломать сервис.
- Нет ключей → всё превращается в пустые операции, бот работает как раньше.
- Langfuse недоступен или SDK бросил ошибку → пишем в лог и продолжаем.
- Ошибки НАШЕГО кода внутри observation() пробрасываются как обычно (их не глотаем).
"""
import hashlib
import logging
from contextlib import contextmanager
from typing import Any

log = logging.getLogger("ragbot.tracing")


class _NullObservation:
    """Заглушка, когда трейсинг выключен: принимает любые update() и ничего не делает."""
    def update(self, **kwargs: Any) -> None:
        pass


NULL = _NullObservation()


class _SafeObservation:
    """Обёртка над наблюдением Langfuse: ошибки update() не роняют запрос."""
    def __init__(self, obs):
        self._obs = obs

    def update(self, **kwargs: Any) -> None:
        try:
            self._obs.update(**kwargs)
        except Exception:
            log.warning("langfuse update failed", exc_info=True)


class Tracing:
    def __init__(self, public_key: str = "", secret_key: str = "", base_url: str = "",
                 environment: str = "development", sample_rate: float = 1.0, client=None):
        self.lf = client
        if self.lf is None and public_key and secret_key:
            try:
                from langfuse import Langfuse
                self.lf = Langfuse(public_key=public_key, secret_key=secret_key, base_url=base_url,
                                   environment=environment, sample_rate=sample_rate)
            except Exception:
                log.exception("Langfuse init failed — tracing disabled")
                self.lf = None
        self.enabled = self.lf is not None
        log.info("tracing %s", "enabled" if self.enabled else "disabled")

    def trace_id_for(self, request_id: str) -> str | None:
        """request_id из API → детерминированный trace_id. Одинаковый вход — одинаковый ID,
        поэтому /v1/feedback найдёт нужный трейс по одному request_id."""
        if not self.enabled:
            return None
        from langfuse import Langfuse
        return Langfuse.create_trace_id(seed=request_id)

    @contextmanager
    def observation(self, name: str, as_type: str = "span", trace_id: str | None = None, **kwargs):
        if not self.enabled:
            yield NULL
            return
        try:
            if trace_id:
                kwargs["trace_context"] = {"trace_id": trace_id}
            cm = self.lf.start_as_current_observation(name=name, as_type=as_type, **kwargs)
            obs = cm.__enter__()
        except Exception:
            log.warning("langfuse observation start failed", exc_info=True)
            yield NULL
            return
        try:
            yield _SafeObservation(obs)
        except BaseException as e:
            self._safe_exit(cm, e)
            raise
        else:
            self._safe_exit(cm, None)

    @staticmethod
    def _safe_exit(cm, exc: BaseException | None) -> None:
        try:
            if exc is None:
                cm.__exit__(None, None, None)
            else:
                cm.__exit__(type(exc), exc, exc.__traceback__)
        except Exception:
            log.warning("langfuse observation end failed", exc_info=True)

    @contextmanager
    def attributes(self, **kwargs):
        """user_id / session_id / tags для всех наблюдений внутри блока."""
        if not self.enabled:
            yield
            return
        try:
            from langfuse import propagate_attributes
            cm = propagate_attributes(**kwargs)
            cm.__enter__()
        except Exception:
            log.warning("langfuse propagate_attributes failed", exc_info=True)
            yield
            return
        try:
            yield
        finally:
            try:
                cm.__exit__(None, None, None)
            except Exception:
                log.warning("langfuse propagate_attributes exit failed", exc_info=True)

    def score(self, request_id: str, name: str, value: float, comment: str | None = None) -> bool:
        if not self.enabled:
            return False
        try:
            self.lf.create_score(name=name, value=value, trace_id=self.trace_id_for(request_id),
                                 data_type="NUMERIC", comment=comment)
            return True
        except Exception:
            log.warning("langfuse score failed", exc_info=True)
            return False

    def shutdown(self) -> None:
        if self.enabled:
            try:
                self.lf.shutdown()          # дослать всё, что накопилось в буфере
            except Exception:
                log.warning("langfuse shutdown failed", exc_info=True)


def user_id_for_key(api_key: str) -> str:
    """В трейс пишем не сам API-ключ, а его короткий хеш: видно, какой клиент, но ключ не утекает."""
    return "key_" + hashlib.sha256(api_key.encode()).hexdigest()[:12]
