#!/bin/bash
# =============================================================================
# Louisville 311 Service Desk - Start Script
# Detects host IP and launches the Docker container on :8099.
# Ported from wildfire-atlas/start.sh.
#
# Non-interactive by design: the launcher runs this through an SSE stream, so
# a prompt would hang the launch.
# =============================================================================

set -e
cd "$(dirname "${BASH_SOURCE[0]}")"

PORT=8099
NAME=louisville-311-demo

# ── Pre-flight checks ───────────────────────────────────────────────────────

# The data is installed, not shipped. Without it the app starts and serves a
# map with nothing on it -- say so here instead.
if [ ! -f data/requests.parquet ]; then
    echo ""
    echo "❌ data/requests.parquet is missing -- the 311 record has not been built."
    echo "   Run Install for this demo in the Demo Center (or: bash scripts/fetch_data.sh)."
    echo ""
    exit 1
fi
if [ ! -f data/tiles/basemap.pmtiles ]; then
    echo "⚠  data/tiles/basemap.pmtiles is missing -- the map will have no basemap."
    echo "   Re-run: bash scripts/fetch_data.sh basemap"
fi

# Preserve the previous attempt's logs before removing its container: with
# restart: "no", a failed container holds the only copy of the error.
if docker ps -a --format '{{.Names}}' | grep -q "^${NAME}$"; then
    LOG_DIR="${LOG_DIR:-$HOME/demos/logs}"
    mkdir -p "$LOG_DIR" 2>/dev/null || true
    if docker logs "$NAME" > "$LOG_DIR/louisville311_previous.log" 2>&1; then
        echo "Saved the previous container's log to $LOG_DIR/louisville311_previous.log"
    fi
    echo "Removing existing container..."
    docker rm -f "$NAME"
fi

if ! docker info &>/dev/null; then
    echo ""
    echo "❌ Docker daemon is not running."
    echo "   Start it with: sudo systemctl start docker"
    echo ""
    exit 1
fi

# Something other than our (just-removed) container on 8099 means the port map
# has been broken somewhere. Say which process, rather than fail inside uvicorn.
if ss -ltn "sport = :${PORT}" 2>/dev/null | grep -q LISTEN; then
    echo ""
    echo "❌ Port ${PORT} is already in use by another process."
    echo "   8099 is reserved for this demo (RUNBOOK.md port map)."
    echo "   Find the owner with: sudo ss -ltnp | grep :${PORT}"
    echo ""
    exit 1
fi

# runtime/ is the one read-write mount (playbook edits, audit log). Untracked;
# created here so Docker does not create it as root.
mkdir -p runtime
export UID GID="$(id -g)"

# ── Detect host LAN IP ──────────────────────────────────────────────────────

if [ -z "$HOST_IP" ]; then
    HOST_IP=$(ip route get 1.1.1.1 2>/dev/null | awk '{for(i=1;i<=NF;i++) if($i=="src") print $(i+1)}')
fi
if [ -z "$HOST_IP" ]; then
    HOST_IP=$(hostname -I | awk '{print $1}')
fi
export HOST_IP

echo ""
echo "============================================================"
echo "  Louisville 311 Service Desk"
echo "  qwen3.6:35b | Ollama | DuckDB"
echo "============================================================"
echo "  Host IP: $HOST_IP"
echo ""
echo "  Click here for Demo 👉:   http://$HOST_IP:${PORT}"
echo "  ➜  Health:  http://$HOST_IP:${PORT}/api/health"
echo "============================================================"
echo ""

# Pass all arguments through (e.g., --build, -d)
docker compose up "$@"
