#!/bin/bash
# HP ZGX Nano — Spectrum Duel (AI Electronic Warfare) launcher
# Port: 8089

DEMO_DIR="$(cd "$(dirname "$0")" && pwd)"
LOG_DIR="$HOME/demos/logs"
mkdir -p "$LOG_DIR"

# Kill any existing instance on 8089
fuser -k 8089/tcp 2>/dev/null || true
pkill -f "ew_demo.py" 2>/dev/null || true
sleep 2

# Start Spectrum Duel
cd "$DEMO_DIR"
nohup $HOME/miniforge3/envs/zgx/bin/python3 ew_demo.py \
    > "$LOG_DIR/ew_spectrum_demo.log" 2>&1 &

echo "Spectrum Duel starting on http://$(hostname -I | awk '{print $1}'):8089"
echo "Log: $LOG_DIR/ew_spectrum_demo.log"
