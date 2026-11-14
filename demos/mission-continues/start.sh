#!/bin/bash
# =============================================================================
# Mission Continues - Start Script
# Launches the container on :8099.
#
# Non-interactive by design: the launcher runs this through an SSE stream, so
# a prompt would hang the launch.
# =============================================================================

set -e
cd "$(dirname "${BASH_SOURCE[0]}")"

PORT=8099
NAME=mission-continues-demo

# Preserve the previous attempt's logs before removing its container: with
# restart: "no", a failed container holds the only copy of the error.
if docker ps -a --format '{{.Names}}' | grep -q "^${NAME}$"; then
    LOG_DIR="${LOG_DIR:-$HOME/demos/logs}"
    mkdir -p "$LOG_DIR" 2>/dev/null || true
    if docker logs "$NAME" > "$LOG_DIR/mission_previous.log" 2>&1; then
        echo "Saved the previous container's log to $LOG_DIR/mission_previous.log"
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

if [ -z "$HOST_IP" ]; then
    HOST_IP=$(ip route get 1.1.1.1 2>/dev/null | awk '{for(i=1;i<=NF;i++) if($i=="src") print $(i+1)}')
fi
if [ -z "$HOST_IP" ]; then
    HOST_IP=$(hostname -I | awk '{print $1}')
fi

echo ""
echo "============================================================"
echo "  Mission Continues"
echo "  Deterministic mission simulation | local AI recommendation"
echo "============================================================"
echo "  Click here for Demo 👉:   http://$HOST_IP:${PORT}"
echo "  ➜  Health:  http://$HOST_IP:${PORT}/api/health"
echo "============================================================"
echo ""

# Pass all arguments through (e.g., --build, -d)
docker compose up "$@"
