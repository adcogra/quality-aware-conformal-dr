# Environment image built from uv.lock, tagged retdx:<short hash of uv.lock>.
# The code is mounted at /repo at run time, so this image depends only on the lockfile.
FROM ghcr.io/astral-sh/uv:0.13.7 AS uv

FROM nvidia/cuda:12.6.3-base-ubuntu22.04
COPY --from=uv /uv /uvx /usr/local/bin/

ENV UV_PYTHON_INSTALL_DIR=/opt/python \
    UV_PROJECT_ENVIRONMENT=/opt/venv \
    UV_CACHE_DIR=/tmp/uv-cache \
    UV_LINK_MODE=copy

WORKDIR /build
COPY pyproject.toml uv.lock ./
COPY packages/retdeg/pyproject.toml packages/retdeg/pyproject.toml

# Python 3.11 is installed at build time, never at run time.
RUN uv python install 3.11.9 \
    && uv sync --frozen --no-install-workspace --python 3.11.9 \
    && rm -rf /tmp/uv-cache \
    && chmod -R a+rX /opt/python /opt/venv

ENV PATH=/opt/venv/bin:$PATH \
    PYTHONPATH=/repo/src:/repo/packages/retdeg/src \
    HOME=/tmp \
    MPLCONFIGDIR=/tmp/matplotlib

WORKDIR /repo
