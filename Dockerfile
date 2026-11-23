# Both stages must use the same Python minor version and Debian release: the
# venv built here is copied into the runtime stage.
ARG PYTHON_VERSION=3.15

# TEMPORARY: the builder uses the full (non-slim) image because it has a C
# toolchain. zstandard 0.25.0 publishes no cp315 wheel, so on 3.15 it is
# compiled from its sdist here. Once it ships cp315 wheels (see the note at
# the top of requirements.in), switch back to `python:${PYTHON_VERSION}-slim`.
# The runtime stage stays slim either way; only the venv is copied across.
FROM python:${PYTHON_VERSION} AS builder

COPY --from=ghcr.io/astral-sh/uv:0.13 /uv /bin/uv

ENV UV_PYTHON_DOWNLOADS=0 \
    UV_LINK_MODE=copy

WORKDIR /app

COPY requirements.txt .
RUN --mount=type=cache,target=/root/.cache/uv \
    uv venv /opt/venv \
    && uv pip install --python /opt/venv/bin/python -r requirements.txt

FROM python:${PYTHON_VERSION}-slim AS runtime

# Configuration comes from one YAML file bind-mounted at /app/config.yaml (see
# docker-compose.yml). Naming the path explicitly means a missing mount fails at
# startup instead of silently booting on built-in defaults. Override
# MCP_CONFIG_FILE to read the configuration from somewhere else.
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PATH=/opt/venv/bin:$PATH \
    MCP_CONFIG_FILE=/app/config.yaml

WORKDIR /app

COPY --from=builder /opt/venv /opt/venv

# Create the runtime identity before copying the app so COPY can set ownership
# without adding a duplicate chown layer.
RUN useradd --create-home --uid 10001 appuser
COPY --chown=appuser:appuser . .

EXPOSE 8000

USER appuser

CMD ["python", "server.py"]
