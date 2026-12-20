# Local demo image. Runs as a non-root user.
FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PYTHONPATH=/app

WORKDIR /app

RUN groupadd --system app \
    && useradd --system --gid app --create-home --home-dir /home/appuser app

COPY requirements.txt ./
RUN python -m pip install --no-cache-dir --upgrade pip \
    && python -m pip install --no-cache-dir -r requirements.txt

COPY app ./app
COPY policies ./policies
COPY scripts ./scripts

RUN mkdir -p /app/data && chown -R app:app /app /home/appuser

USER app

EXPOSE 8000

# Ingest policies (idempotent) and then serve the API + browser UI.
# Without the selected provider's API key (GEMINI_API_KEY when PROVIDER=google,
# OPENAI_API_KEY when PROVIDER=openai), ingestion is skipped with a message and
# the app still starts so the UI can show setup instructions and refusals still work.
CMD ["sh", "-c", "python -m scripts.ingest --allow-unconfigured && exec uvicorn app.main:app --host 0.0.0.0 --port 8000"]
