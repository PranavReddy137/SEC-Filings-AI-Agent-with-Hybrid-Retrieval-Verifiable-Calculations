FROM ghcr.io/astral-sh/uv:0.11.24 AS uv
FROM python:3.12.13-slim
COPY --from=uv /uv /usr/local/bin/uv
WORKDIR /cpai
ENV UV_PYTHON_DOWNLOADS=never PYTHONDONTWRITEBYTECODE=1
COPY pyproject.toml uv.lock ./
COPY src src
COPY .streamlit .streamlit
RUN uv sync --locked --no-dev --extra app --no-offline --no-editable \
    && groupadd --gid 10001 cpai && useradd --no-create-home --uid 10001 --gid cpai cpai
USER cpai
CMD ["/cpai/.venv/bin/uvicorn", "cpai.api:app", "--host", "0.0.0.0", "--port", "8000", "--no-proxy-headers", "--no-access-log", "--limit-concurrency", "12", "--timeout-graceful-shutdown", "32"]
