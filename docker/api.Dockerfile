# Python API + CLI. TORCH_GROUP=gpu installs CUDA 12.6 torch (needs the NVIDIA runtime, see docker-compose.yml);
# TORCH_GROUP=cpu gives a smaller image that runs the local model on the CPU, or only API providers.
FROM python:3.12-slim

ARG TORCH_GROUP=gpu
COPY --from=ghcr.io/astral-sh/uv:0.13.5 /uv /uvx /bin/
ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never \
    PYTHONUNBUFFERED=1 \
    HF_HUB_DISABLE_XET=1

WORKDIR /app

# 1) dependencies only (cached layer)
COPY pyproject.toml uv.lock ./
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-install-project --no-default-groups --group ${TORCH_GROUP}

# 2) the project itself
COPY README.md config.json ./
COPY src ./src
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-default-groups --group ${TORCH_GROUP}

ENV PATH="/app/.venv/bin:$PATH" \
    ESCAPE_ROOM_CORS_ORIGINS="http://localhost:3000,http://127.0.0.1:3000"
EXPOSE 8000
CMD ["escape-room", "serve", "--host", "0.0.0.0", "--port", "8000"]
