# =============================================================================
# Louisville 311 Service Desk - thin FastAPI client over HOST Ollama
#
# Ported from wildfire-atlas/Dockerfile. No CUDA, no GPU reservation:
# inference is host Ollama (qwen3.6:35b, the copy PII and Grant Machine share),
# and DuckDB runs on the CPU. python:3.12-slim is multi-arch, so this builds on
# aarch64 and x86_64 alike. The same image also fetches and builds the dataset
# at install time (backend/build/), so the host needs no extra Python packages.
# =============================================================================
FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1

RUN apt-get update && apt-get install -y --no-install-recommends curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY backend/requirements-docker.txt /tmp/requirements.txt
RUN pip install --no-cache-dir -r /tmp/requirements.txt

# DuckDB's full-text-search extension, for deep research's search_text. INSTALL
# downloads, so it happens here at build time; at runtime the store only LOADs it
# from this directory (autoinstall off), so the demo still runs with no network.
# World-readable: the container runs as the operator's UID, not root.
ENV DUCKDB_EXTENSION_DIR=/opt/duckdb_ext
RUN python -c "import duckdb; c = duckdb.connect(); c.execute(\"SET extension_directory = '/opt/duckdb_ext'\"); c.execute('INSTALL fts'); c.execute('LOAD fts')" \
    && chmod -R a+rX /opt/duckdb_ext

COPY backend/ /app/backend/
COPY config/ /app/config/
COPY frontend/ /app/frontend/

# 8100 is this demo's slot in the Demo Center port map (RUNBOOK.md). Under
# network_mode: host there is no port mapping, so the app binds it directly.
EXPOSE 8100

CMD ["uvicorn", "backend.main:app", "--host", "0.0.0.0", "--port", "8100"]
