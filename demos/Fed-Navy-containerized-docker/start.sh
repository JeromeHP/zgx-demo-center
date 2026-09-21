#!/bin/bash
# =============================================================================
# Maritime Surveillance Intelligence Generator - Start Script
# Detects host IP and launches the Docker container
# =============================================================================

set -e

# ── Pre-flight checks ───────────────────────────────────────────────────────

# Remove existing container if present
if docker ps -a --format '{{.Names}}' | grep -q "^maritime-surveillance-demo$"; then
    echo "Removing existing container..."
    docker rm -f maritime-surveillance-demo
fi

# Check that model exists
MODEL_DIR="./models/Qwen3-VL-8B-Instruct-FP8"
if [ ! -d "$MODEL_DIR" ]; then
    echo ""
    echo "❌ Model not found: $MODEL_DIR"
    echo ""
    echo "   Download the model first:"
    echo "     ./download_models.sh"
    echo ""
    exit 1
fi

# Check Docker is running
if ! docker info &>/dev/null; then
    echo ""
    echo "❌ Docker daemon is not running."
    echo "   Start it with: sudo systemctl start docker"
    echo ""
    exit 1
fi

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
echo "  Maritime Surveillance Intelligence Generator"
echo "  Qwen3-VL-8B-Instruct | HP ZGX Nano | vLLM"
echo "============================================================"
echo "  Host IP: $HOST_IP"
echo ""
echo "  Click here for Demo 👉:   http://$HOST_IP:8000"
echo "  ➜  Health:  http://$HOST_IP:8000/api/health"
echo ""
echo "  Note: First startup takes 2-3 minutes for model loading."
echo "============================================================"
echo ""

# Select the compose stack for this machine's accelerator.
#
# The default stack runs vLLM in-container from nvcr.io/nvidia/vllm against an
# FP8 checkpoint -- NVIDIA-only twice over. On anything else, the AMD overlay
# swaps in a slim multi-arch image that speaks to host Ollama instead, so this
# demo becomes a thin frontend like pharmacy/pii/ballistics and needs no GPU in
# the container at all. Set MARITIME_COMPOSE to override.
COMPOSE_FILES="-f docker-compose.yml"
DETECT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/zgx_hardware.py"
PROFILE="${ZGX_HW_PROFILE:-}"
if [ -z "$PROFILE" ] && [ -f "$DETECT" ]; then
    PROFILE="$(python3 -c "
import sys; sys.path.insert(0, '$(dirname "$DETECT")')
import zgx_hardware; print(zgx_hardware.detect()['profile'])" 2>/dev/null || echo "")"
fi
if [ -n "${MARITIME_COMPOSE:-}" ]; then
    COMPOSE_FILES="$MARITIME_COMPOSE"
elif [ "$PROFILE" != "nvidia-cuda" ] && [ -n "$PROFILE" ]; then
    COMPOSE_FILES="-f docker-compose.yml -f docker-compose.amd.yml"
    echo "  Accelerator profile: $PROFILE — using the external-endpoint stack"
    echo "  (host Ollama; no vLLM, no GPU needed inside the container)"
    echo ""
fi

# Pass all arguments through (e.g., --build, -d)
docker compose $COMPOSE_FILES up "$@"
