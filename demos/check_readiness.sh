#!/usr/bin/env bash
# HP ZGX Demo Center — pre-install readiness check
#
# Reports every Phase 1 prerequisite that install.sh / install.py will demand,
# in one pass, BEFORE the long downloads (42 GB model + demo images) begin.
# Run this after unzipping the bundle and BEFORE ./install.sh.
#
# Exit 0 when everything is present; exit 1 if anything is missing.
set -euo pipefail

REPO_DEMOS="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

GREEN=$'\033[32m'; RED=$'\033[31m'; YELLOW=$'\033[33m'; BLUE=$'\033[34m'; BOLD=$'\033[1m'; RESET=$'\033[0m'
ok()   { printf '%s✓ %s%s\n' "$GREEN" "$*" "$RESET"; }
fail() { printf '%s✗ %s%s\n' "$RED" "$*" "$RESET"; }
info() { printf '%sℹ %s%s\n' "$BLUE" "$*" "$RESET"; }

FAILURES=0

check_cmd() {  # name, cmd...
    local name="$1"; shift
    if "$@" >/dev/null 2>&1; then ok "$name"; else fail "$name (missing or not working)"; FAILURES=$((FAILURES+1)); fi
}

printf '%s=== ZGX Demo Center — pre-install readiness ===%s\n\n' "$BOLD" "$RESET"

# ── Hardware profile ──
if command -v python3 >/dev/null 2>&1; then
    PROFILE="$(python3 -c 'import sys; sys.path.insert(0,"'"$REPO_DEMOS"'"); import zgx_hardware; print(zgx_hardware.detect()["profile"])' 2>/dev/null || echo unknown)"
    info "Hardware profile: $PROFILE"
else
    fail "python3 not available (needed to detect hardware profile)"; FAILURES=$((FAILURES+1))
    PROFILE=unknown
fi

# ── Internet ──
printf '\n--- Internet (TCP/443) ---\n'
for host in huggingface.co registry.ollama.ai registry-1.docker.io; do
    if (exec 3<>/dev/tcp/"$host"/443) 2>/dev/null; then
        ok "Internet: $host reachable"; exec 3>&-
    else
        fail "Internet: $host NOT reachable"; FAILURES=$((FAILURES+1))
    fi
done
if [[ "$PROFILE" == "nvidia-cuda" ]]; then
    if (exec 3<>/dev/tcp/nvcr.io/443) 2>/dev/null; then
        ok "Internet: nvcr.io reachable (NVIDIA profile)"; exec 3>&-
    else
        fail "Internet: nvcr.io NOT reachable (NVIDIA profile needs it)"; FAILURES=$((FAILURES+1))
    fi
fi

# ── Disk ──
printf '\n--- Disk ---\n'
FREE_GB="$(df -h ~ | awk 'NR==2{print $4}' | tr -d 'G')"
if command -v bc >/dev/null 2>&1; then
    if (( $(echo "$FREE_GB >= 150" | bc -l) )); then
        ok "Disk free: ${FREE_GB}GB (need ~150GB)"
    else
        fail "Disk free: ${FREE_GB}GB (need ~150GB)"; FAILURES=$((FAILURES+1))
    fi
else
    info "Disk free: ${FREE_GB}GB (need ~150GB — verify manually)"
fi

# ── Host prerequisites ──
printf '\n--- Host prerequisites ---\n'
check_cmd "Docker Engine" docker info
check_cmd "Docker Compose" docker compose version
check_cmd "Ollama" ollama --version
check_cmd "Chromium/Chrome" sh -c 'command -v chromium >/dev/null || command -v chromium-browser >/dev/null || [[ -x /snap/bin/chromium ]]'
check_cmd "wmctrl" sh -c 'command -v wmctrl >/dev/null'

# ── ~/demos path ──
printf '\n--- ~/demos path ---\n'
DEMO_LINK="$HOME/demos"
REPO_DEMOS_RESOLVED="$(readlink -f "$REPO_DEMOS")"
if [[ ! -e "$DEMO_LINK" ]]; then
    fail "~/demos does not exist (run run_demos.sh or create the symlink first)"; FAILURES=$((FAILURES+1))
elif [[ -L "$DEMO_LINK" ]]; then
    TARGET="$(readlink -f "$DEMO_LINK")"
    if [[ "$TARGET" == "$REPO_DEMOS_RESOLVED" ]]; then
        ok "~/demos → $TARGET (this checkout)"
    else
        fail "~/demos → $TARGET, but this checkout is $REPO_DEMOS_RESOLVED"; FAILURES=$((FAILURES+1))
    fi
elif [[ -d "$DEMO_LINK" ]]; then
    TARGET="$(readlink -f "$DEMO_LINK")"
    if [[ "$TARGET" == "$REPO_DEMOS_RESOLVED" ]]; then
        ok "~/demos is this checkout (direct layout)"
    else
        fail "~/demos is a real directory ($DEMO_LINK), not a link to $REPO_DEMOS_RESOLVED"; FAILURES=$((FAILURES+1))
    fi
fi

printf '\n'
if [[ $FAILURES -eq 0 ]]; then
    printf '%s✓ All readiness checks passed. You are ready to run ./install.sh%s\n' "$GREEN" "$RESET"
    exit 0
else
    printf '%s✗ %d check(s) failed. Fix them, then re-run this check, then run ./install.sh.%s\n' "$RED" "$FAILURES" "$RESET"
    exit 1
fi
