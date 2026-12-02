# Two images from one file: docker build --target api ... or --target demo ...

# ---------- api, stage 1: install the service into /app/.venv ----------
FROM python:3.12-slim AS api-build
COPY --from=ghcr.io/astral-sh/uv:0.11.23 /uv /usr/local/bin/uv
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy UV_PYTHON_DOWNLOADS=0
WORKDIR /app
# Dependencies first: this layer is rebuilt only when pyproject.toml or uv.lock change
COPY pyproject.toml uv.lock ./
RUN uv sync --locked --no-default-groups --no-install-project
# Then the package itself; no dev, train or ui groups
COPY README.md ./
COPY src ./src
RUN uv sync --locked --no-default-groups --no-editable

# ---------- api, stage 2: only the environment and the model ----------
FROM python:3.12-slim AS api
RUN useradd --create-home --uid 1000 app
WORKDIR /app
COPY --from=api-build /app/.venv /app/.venv
# The model comes from a separate build context: --build-context model=runs/<run>.
# Its folder keeps the run name: the service reports that name as the model version
ARG MODEL_RUN
COPY --from=model . /app/runs/${MODEL_RUN}
ENV PATH="/app/.venv/bin:$PATH" I2V_MODEL_DIR=/app/runs/${MODEL_RUN}
USER app
EXPOSE 8000
HEALTHCHECK --interval=10s --timeout=3s --start-period=15s --retries=3 \
    CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health')"]
CMD ["uvicorn", "ingredient2vec.api.app:create_app", "--factory", "--host", "0.0.0.0", "--port", "8000"]

# ---------- demo, stage 1: only the ui group, without the package ----------
FROM python:3.12-slim AS demo-build
COPY --from=ghcr.io/astral-sh/uv:0.11.23 /uv /usr/local/bin/uv
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy UV_PYTHON_DOWNLOADS=0
WORKDIR /app
COPY pyproject.toml uv.lock ./
RUN uv sync --locked --only-group ui

# ---------- demo, stage 2 ----------
FROM python:3.12-slim AS demo
RUN useradd --create-home --uid 1000 app
WORKDIR /app
COPY --from=demo-build /app/.venv /app/.venv
COPY ui ./ui
ENV PATH="/app/.venv/bin:$PATH" I2V_API_URL=http://api:8000
USER app
EXPOSE 8501
CMD ["streamlit", "run", "ui/app.py", "--server.address", "0.0.0.0", "--server.port", "8501", \
     "--server.headless", "true", "--browser.gatherUsageStats", "false"]
