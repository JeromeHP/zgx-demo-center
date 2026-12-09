#!/bin/bash
# HP ZGX Nano — Spectrum Duel (AI Electronic Warfare) launcher
# Port: 8089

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

# Kill any existing instance on 8089
fuser -k 8089/tcp 2>/dev/null || true
pkill -f "ew_demo.py" 2>/dev/null || true
sleep 2

# Start Spectrum Duel
# The zgx env is the load-bearing interpreter for every native demo, and it is
# addressed by a fixed absolute path. Renaming the env (conda rename) leaves that
# path dangling and `nohup` then fails into the redirected log file, where the
# launcher never sees it — the demo silently never starts and the UI spins for its
# full poll budget. Fail here instead, on stdout, so the message reaches the
# install API's SSE stream and the operator sees the real cause immediately.
PY="${ZGX_PYTHON:-$HOME/miniforge3/envs/zgx/bin/python3}"
if [ ! -x "$PY" ]; then
    echo "ERROR: zgx env python not found at $PY"
    echo "ERROR: the Demo Center cannot start native demos. Check: conda env list"
    exit 1
fi

cd "$DEMO_DIR"
nohup "$PY" ew_demo.py \
    > "$LOG_DIR/ew_spectrum_demo.log" 2>&1 &

echo "Spectrum Duel starting on http://$(hostname -I | awk '{print $1}'):8089"
echo "Log: $LOG_DIR/ew_spectrum_demo.log"
