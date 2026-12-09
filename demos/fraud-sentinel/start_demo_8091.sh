#!/bin/bash
# HP ZGX Nano — Fraud Sentinel (Private Pattern Detection) launcher
# Port: 8091

DEMO_DIR="$(cd "$(dirname "$0")" && pwd)"
DEMO_LINK="$HOME/demos"
# The kit root (demos/) — ~/demos must point here, not at this demo's subfolder.
KIT_DIR="$(dirname "$DEMO_DIR")"
# Guard: ~/demos must resolve to this checkout before we create anything under it.
# A plain mkdir -p "$HOME/demos/logs" here would silently create ~/demos as a
# real directory, which then blocks ensure_demos_link.sh and the whole stack.
if [[ ! -e "$DEMO_LINK" ]] || [[ "$(readlink -f "$DEMO_LINK")" != "$(readlink -f "$KIT_DIR")" ]]; then
    echo "ERROR: ~/demos does not point at this checkout ($KIT_DIR)."
    echo "ERROR: Run run_demos.sh first (it creates the ~/demos link), or fix with:"
    echo "  ln -sfn '$KIT_DIR' '$DEMO_LINK'"
    exit 1
fi
LOG_DIR="$DEMO_LINK/logs"
mkdir -p "$LOG_DIR"
NANO_IP=$(hostname -I | awk '{print $1}')

# Kill any existing instance on 8091
fuser -k 8091/tcp 2>/dev/null || true
sleep 2

PY="${ZGX_PYTHON:-$HOME/miniforge3/envs/zgx/bin/python3}"
if [ ! -x "$PY" ]; then
    echo "ERROR: zgx env python not found at $PY"
    exit 1
fi

# Machine config as GM_* env vars (never written into config/local.yaml)
export GM_LLM__BASE_URL="http://127.0.0.1:11434/v1"
export GM_LLM__MODEL="qwen3.6:35b"
export GM_LLM__THINKING_CONTROL="reasoning_effort"
export GM_SERVER__PORT=8091

DETECT="$KIT_DIR/zgx_hardware.py"
if [ -f "$DETECT" ]; then
  GM_DEMO__DEVICE_LABEL="$("$PY" -c "
import json,sys; sys.path.insert(0,'$KIT_DIR')
import zgx_hardware; print(zgx_hardware.detect()['device_label'])" 2>/dev/null)"
fi
export GM_DEMO__DEVICE_LABEL="${GM_DEMO__DEVICE_LABEL:-this AI Station}"
echo "  device label: $GM_DEMO__DEVICE_LABEL"

cd "$DEMO_DIR"
nohup "$PY" -m app.main > "$LOG_DIR/fraud_sentinel_demo.log" 2>&1 &

echo "Fraud Sentinel starting on http://${NANO_IP}:8091"
echo "Log: $LOG_DIR/fraud_sentinel_demo.log"
