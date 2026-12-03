FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PATH="/app/.venv/bin:$PATH" \
    UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    HF_HOME=/home/app/.cache/huggingface

WORKDIR /app

# Installation de uv
COPY --from=ghcr.io/astral-sh/uv:0.12.18 /uv /uvx /bin/

# Dépendances seules 
COPY pyproject.toml uv.lock .python-version ./
COPY rag-an/pyproject.toml rag-an/.python-version ./rag-an/
RUN uv sync --frozen --no-cache --no-dev --no-build --no-install-workspace

# Code source
COPY rag-an/rag_an/ ./rag-an/rag_an/
COPY rag-an/README.md ./rag-an/
COPY analysis/ ./analysis/
COPY config/ ./config/
COPY manage.py ./

# Installe rag-an (commandes rag-ingest / rag-chat incluses)
# --no-build : uniquement des wheels, aucun script setup.py exécuté (les membres du workspace restent autorisés)
RUN uv sync --frozen --no-cache --no-dev --no-build

EXPOSE 8000

COPY docker-entrypoint.sh /docker-entrypoint.sh
RUN chmod +x /docker-entrypoint.sh \
    && groupadd --system --gid 10001 app \
    && useradd --system --uid 10001 --gid app --create-home app \
    && mkdir -p "$HF_HOME" \
    && chown app:app /app \
    && chown -R app:app /home/app

USER app

ENTRYPOINT ["/docker-entrypoint.sh"]

CMD ["gunicorn", "config.wsgi:application", "--bind", "0.0.0.0:8000", "--workers", "1", "--threads", "4", "--timeout", "300"]
