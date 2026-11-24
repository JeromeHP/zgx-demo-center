#!/usr/bin/env bash
# =============================================================================
# Louisville 311 on AMD (or any new box): build, install, test, benchmark.
#
# Run on the AMD machine after `git pull`, from anywhere:
#     bash demos/louisville-311/scripts/amd_check.sh            # everything
#     bash demos/louisville-311/scripts/amd_check.sh --dry-run  # print the steps only
#
# It stops the booth loop if one is running (the benchmark needs the model to
# itself) and leaves the demo running at the end. Writes, under
# demos/louisville-311/reports/:
#     amd_check_<stamp>.log                        everything printed here
#     metro311_bench_<profile>_<date>.json         the numbers (scripts/bench.py)
# Send both back (or commit them on a branch); they are compared with the
# committed GB10 baseline, metro311_bench_nvidia-cuda_*.json.
#
# Nothing here is AMD-specific code: the demo has no GPU code (host Ollama over
# HTTP). What differs on AMD is the CPU architecture (x86_64 wheels, the
# linux_amd64 DuckDB fts extension, both fetched at build) and the speed of the
# model -- which decides whether the booth's timeouts need the BOOTH_* knobs.
# =============================================================================
set -uo pipefail

DEMO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DEMOS="$(dirname "$DEMO")"
DRY=0; [[ "${1:-}" == "--dry-run" ]] && DRY=1
STAMP="$(date +%Y%m%d_%H%M)"
mkdir -p "$DEMO/reports"
LOG="$DEMO/reports/amd_check_${STAMP}.log"
[[ $DRY == 1 ]] && LOG=/dev/null
exec > >(tee -a "$LOG") 2>&1

FAILED=()
step() { echo; echo "== $*"; }
run()  { echo "+ $*"; [[ $DRY == 1 ]] && return 0; "$@"; }
must() { run "$@" || { FAILED+=("$*"); echo "!! failed: $*"; return 1; }; }

step "1/6 The box"
run uname -m
run python3 "$DEMOS/zgx_hardware.py"
if command -v rocminfo >/dev/null 2>&1; then run sh -c "rocminfo | grep -m2 -E 'Marketing Name|gfx'"; fi
if command -v rocm-smi >/dev/null 2>&1; then run rocm-smi --showproductname; fi
run ollama --version
run sh -c "ollama list | grep -E '^qwen3.6:35b' || echo 'qwen3.6:35b is not pulled yet'"

step "2/6 The model (guarded pull, as the install plan does)"
must sh -c "ollama list | grep -q '^qwen3.6:35b' || ollama pull qwen3.6:35b"

step "3/6 Build the image (x86_64 wheels, DuckDB fts for this platform)"
must sh -c "cd '$DEMO' && docker compose build"

step "4/6 Data and start"
if [[ -f "$DEMO/data/requests.parquet" ]]; then
  echo "data present: $(python3 -c "import json;m=json.load(open('$DEMO/data/MANIFEST.json'));print(m['requests'].get('rows','?'),'rows')" 2>/dev/null || echo installed)"
else
  must bash "$DEMO/scripts/fetch_data.sh"          # assets, 2.4M requests, basemap: ~5 min, needs internet
fi
must sh -c "cd '$DEMO' && ./start.sh -d"
if [[ $DRY == 0 ]]; then
  for i in $(seq 1 90); do
    s=$(curl -s localhost:8100/api/health | python3 -c "import sys,json;print(json.load(sys.stdin)['status'])" 2>/dev/null)
    [[ "$s" == healthy ]] && break; sleep 2
  done
  echo "health: ${s:-no answer}"
  [[ "$s" == healthy ]] || FAILED+=("demo not healthy")
  docker logs louisville-311-demo 2>&1 | grep -E "Loaded|text search" | tail -1
fi

step "5/6 The test suite, inside the image"
must docker run --rm --network host --user "$(id -u):$(id -g)" -e HOME=/tmp -e PYTHONDONTWRITEBYTECODE=1 \
  -v "$DEMOS:/demos" louisville-311-demo:latest sh -c \
  "pip install -q --user pytest && cd /demos && python -m pytest -p no:cacheprovider tests/test_metro311_*.py -q"

step "6/6 Benchmark (about 10 min on the GB10; expect longer here)"
must python3 "$DEMO/scripts/bench.py" --stop-booth

step "Done"
if ((${#FAILED[@]})); then
  echo "FAILED steps:"; printf '  - %s\n' "${FAILED[@]}"
else
  echo "All steps passed."
fi
echo "Send back: $LOG and the newest $DEMO/reports/metro311_bench_*.json"
echo "If booth cycles run long here, see README 'Running on AMD' (BOOTH_* knobs)."
((${#FAILED[@]} == 0))
