# AgentShield backend image — multi-stage build.
#
# One image, shared by every Python service in docker-compose.yml: migrate (alembic),
# backend (FastAPI), worker (Temporal worker) and the 6 sample agents. They differ only in
# the `command:` compose gives each one.
#
#   1. builder — install requirements.txt into a virtualenv (/opt/venv), with pip and its
#                build cache confined to this stage
#   2. runtime — a fresh python:slim with only that virtualenv + the app code, run as a
#                non-root user
#
# --host 0.0.0.0 (set in docker-compose.yml) is the only Docker-specific runtime change.

# ---- 1. builder -------------------------------------------------------------
FROM python:3.12-slim AS builder

ENV PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"

COPY requirements.txt .
# The temporalio wheel also ships the Rust source of its sdk-core (bridge/sdk-core). Nothing
# loads it at runtime — the compiled temporal_sdk_bridge*.so is what runs, built from
# bridge/Cargo.lock — but its Cargo.lock is what image scanners read, so it gets flagged for
# crates the compiled bridge never contains (e.g. aws-smithy-json, CVE-2026-18140). Drop it.
RUN pip install -r requirements.txt \
 && rm -rf /opt/venv/lib/python3*/site-packages/temporalio/bridge/sdk-core

# ---- 2. runtime -------------------------------------------------------------
FROM python:3.12-slim AS runtime

ENV PATH="/opt/venv/bin:$PATH" \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

# Pull in Debian security patches newer than the base image (e.g. zlib), so the image
# scan doesn't fail on OS packages that already have a fix.
RUN apt-get update \
 && apt-get upgrade -y --no-install-recommends \
 && rm -rf /var/lib/apt/lists/*

# Unprivileged user to run as. Nothing in the app writes to disk.
RUN useradd --create-home --uid 10001 app

WORKDIR /app

COPY --from=builder /opt/venv /opt/venv
COPY --chown=app:app . .

USER app

EXPOSE 8000

# Default: the backend API. Other services override this in docker-compose.yml.
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
