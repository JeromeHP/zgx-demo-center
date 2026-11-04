# =============================================================================
# Wildfire History Atlas - thin FastAPI client over HOST Ollama
#
# No CUDA, no GPU reservation: inference is host Ollama (fire-analyst =
# qwen3.6:35b), and DuckDB runs on the Grace CPU. python:3.12-slim is
# multi-arch, so this builds on aarch64 and x86_64 alike -- the vehicle /
# ballistics shape. The same image also builds the dataset at install time
# (backend/build_dataset.py), so the host needs no extra Python packages.
# =============================================================================
FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1

RUN apt-get update && apt-get install -y --no-install-recommends curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY backend/requirements-docker.txt /tmp/requirements.txt
RUN pip install --no-cache-dir -r /tmp/requirements.txt

COPY backend/ /app/backend/
COPY frontend/ /app/frontend/

# 8098 is this demo's slot in the Demo Center port map (RUNBOOK.md). Under
# network_mode: host there is no port mapping, so the app binds it directly.
EXPOSE 8098

CMD ["uvicorn", "backend.main:app", "--host", "0.0.0.0", "--port", "8098"]
