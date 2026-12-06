FROM python:3.12-slim

COPY --from=ghcr.io/astral-sh/uv:0.13 /uv /usr/local/bin/uv
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy PYTHONUNBUFFERED=1

WORKDIR /app
COPY pyproject.toml uv.lock README.md ./
RUN uv sync --frozen --no-dev --extra dashboard --no-install-project

COPY src ./src
COPY app ./app
RUN uv sync --frozen --no-dev --extra dashboard \
    && uv run --no-sync loganomaly demo --out /app/artifacts/demo

ENV LOGANOMALY_ARTIFACTS=/app/artifacts/demo
EXPOSE 8501
HEALTHCHECK CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8501/_stcore/health')"

# Mount real artifacts with:  -v $PWD/artifacts:/data -e LOGANOMALY_ARTIFACTS=/data
CMD ["uv", "run", "--no-sync", "streamlit", "run", "app/streamlit_app.py", \
     "--server.address=0.0.0.0", "--server.port=8501", "--server.headless=true"]
