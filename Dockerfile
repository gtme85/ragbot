# --- RAG-бот поддержки Wix: образ API ---
FROM python:3.12-slim

# Не писать .pyc, сразу выводить логи (важно для docker logs)
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /app

# Сначала только зависимости: этот слой кэшируется и не пересобирается при правке кода
COPY requirements.txt .
RUN pip install -r requirements.txt

# Код приложения. Данные (индекс) сюда НЕ копируем: они монтируются томом (см. docker-compose.yml)
COPY app ./app

# Запуск не от root: если в приложении найдут уязвимость, у атакующего не будет прав root в контейнере
RUN useradd --create-home --uid 1000 appuser
USER appuser

EXPOSE 8000

# Docker сам проверяет, жив ли сервис. start-period даёт время загрузить индекс
HEALTHCHECK --interval=30s --timeout=5s --start-period=40s --retries=3 \
    CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=4).status == 200 else 1)"

# Один воркер: приложение асинхронное, а rate limiter и индекс живут в памяти процесса.
# --proxy-headers: за обратным прокси (Caddy на шаге 8.6) видеть реальный IP клиента.
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1", \
     "--proxy-headers", "--forwarded-allow-ips", "*", "--timeout-graceful-shutdown", "20"]
