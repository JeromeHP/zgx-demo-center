# =============================================================================
# Mission Continues - thin FastAPI service (the wildfire / vehicle shape)
#
# No CUDA, no GPU reservation: the simulation is pure Python on the Grace CPU,
# and the recommendation (phase 3) calls HOST Ollama over loopback.
# python:3.12-slim is multi-arch, so this builds on aarch64 and x86_64 alike.
# =============================================================================
FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1

RUN apt-get update && apt-get install -y --no-install-recommends curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY backend/requirements-docker.txt /tmp/requirements.txt
RUN pip install --no-cache-dir -r /tmp/requirements.txt

COPY backend/ /app/backend/
COPY scenario/ /app/scenario/
COPY frontend/ /app/frontend/

# 8099 is this demo's slot in the Demo Center port map (RUNBOOK.md). Under
# network_mode: host there is no port mapping, so the app binds it directly.
EXPOSE 8099

CMD ["uvicorn", "backend.main:app", "--host", "0.0.0.0", "--port", "8099"]
