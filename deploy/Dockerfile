# mem in a container: `mem serve` on an NVIDIA GPU (docs/docker.md). Build from the repository root:
#   docker build -f deploy/Dockerfile -t mem .
FROM python:3.12-slim
COPY --from=ghcr.io/astral-sh/uv:0.9 /uv /usr/local/bin/uv
WORKDIR /app
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy UV_PYTHON_DOWNLOADS=never
COPY pyproject.toml uv.lock ./
# the uv cache stays out of the image (a cache mount): it would double its size
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-dev --extra models --no-install-project
# skills/ and deploy/mem.service: the wheel's force-include needs them; bench/ is left out (only
# `mem calibrate` and the benchmark harness use it)
COPY src ./src
COPY skills/mem ./skills/mem
COPY deploy/mem.service ./deploy/mem.service
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-dev --extra models --no-editable
# The user's default paths land on the volumes, so `mem token add`, `mem backup`, `mem backup-key`
# and config.yaml work without path flags: ~/.config/mem = /config, ~/.local/share/mem and
# ~/.local/state/mem (audit log) = /data. /models holds the Hugging Face cache.
RUN mkdir -p /var/lib/mem/.config /var/lib/mem/.local/share /var/lib/mem/.local/state /data /config /models \
 && ln -s /config /var/lib/mem/.config/mem \
 && ln -s /data /var/lib/mem/.local/share/mem \
 && ln -s /data /var/lib/mem/.local/state/mem \
 && chown -R 10002:10002 /var/lib/mem /data /config /models
ENV PATH=/app/.venv/bin:$PATH HOME=/var/lib/mem HF_HOME=/models
USER 10002:10002
EXPOSE 8765
ENTRYPOINT ["mem"]
