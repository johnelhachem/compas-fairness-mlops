
FROM python:3.12-slim

COPY --from=ghcr.io/astral-sh/uv:0.12.10 /uv /uvx /bin/

WORKDIR /app

ENV PYTHONUNBUFFERED=1
ENV PYTHONDONTWRITEBYTECODE=1
ENV UV_LINK_MODE=copy
ENV MPLBACKEND=Agg
ENV PATH="/app/.venv/bin:$PATH"

COPY pyproject.toml uv.lock .python-version ./

RUN uv sync --locked --no-dev --no-install-project --no-python-downloads

COPY src/ ./src/

RUN mkdir -p /app/data/raw \
    /app/data/processed \
    /app/artifacts \
    /mlflow

CMD ["python", "-m", "src.pipeline"]
