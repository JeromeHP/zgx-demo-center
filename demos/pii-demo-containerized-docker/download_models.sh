#!/usr/bin/env bash
# Download the GLiNER2 PII detector (~1.2GB) into models/gliner2-pii.
# Delegates to _dl_models.py so this script and the launcher's install step
# fetch exactly the same files. The agent model is separate:
#   ollama pull qwen3.6:35b
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

# Prefer the zgx env python (has huggingface_hub); fall back to PATH python3.
PY="$HOME/miniforge3/envs/zgx/bin/python3"
[ -x "$PY" ] || PY="python3"

"$PY" "$SCRIPT_DIR/_dl_models.py"
echo "Detector downloaded to $SCRIPT_DIR/models/gliner2-pii"
