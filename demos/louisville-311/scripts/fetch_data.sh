#!/usr/bin/env bash
# =============================================================================
# Louisville 311 Service Desk - install-time data
#
#   bash scripts/fetch_data.sh            # everything (what Install runs)
#   bash scripts/fetch_data.sh requests   # 311 layers -> data/raw/ -> data/requests.parquet
#   bash scripts/fetch_data.sh basemap    # Protomaps Louisville extract -> data/tiles/basemap.pmtiles
#   bash scripts/fetch_data.sh assets     # map glyphs + sprites -> data/assets/
#
# Ported from wildfire-atlas/scripts/fetch_data.sh (helpers, pinned tools,
# the in-image build as the operator's uid). Every step is idempotent: it
# checks its output and skips when it is already good, so a re-install after
# a partial failure only redoes what failed. All output lands under data/
# (gitignored). After this, the demo needs no network.
#
# Needs: curl, tar, sha256sum, docker (the fetch and the dataset build run
# inside the demo image, so `docker compose build` must have run first).
# =============================================================================
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

DATA="$PWD/data"
mkdir -p "$DATA/raw" "$DATA/tiles" "$DATA/assets" "$DATA/tools"

# go-pmtiles CLI, used only to cut the Louisville extract out of the planet build.
PMTILES_VER="1.31.2"
PMTILES_SHA_arm64="f8bd47e7ea866863489cad588fbaf2f31f42e5821f7a03f009b3769f05801cb1"
PMTILES_SHA_x86_64="3ed7dbf4ec2e6dfe5e25b6f70d1ffc932729f93c86db353bf514dd71010a312f"

# Protomaps publishes a daily planet build and deletes old ones after a few
# days, so a build date cannot be pinned. The newest build is chosen at install
# time and recorded in data/MANIFEST.json.
PROTOMAPS_INDEX="https://build-metadata.protomaps.dev/builds.json"
PROTOMAPS_BASE="https://build.protomaps.com"
# z15 is street and building detail -- a dispatcher reads addresses off it.
# The wildfire demo's z11 US extract is far too coarse for that, so this is
# its own (much smaller) extract. Measured size goes in MANIFEST.json.
BASEMAP_MAXZOOM="${BASEMAP_MAXZOOM:-15}"

# Glyph PBFs and sprites the Protomaps style needs (pinned commit).
ASSETS_SHA="028c18f713baecad011301ff7a69acc39bcc2ae7"
ASSETS_URL="https://codeload.github.com/protomaps/basemaps-assets/tar.gz/$ASSETS_SHA"
FONTS=("Noto Sans Regular" "Noto Sans Medium" "Noto Sans Italic")

IMAGE="louisville-311-demo:latest"

log() { printf '[metro311] %s\n' "$*"; }
die() { printf '[metro311] ERROR: %s\n' "$*" >&2; exit 1; }
sha_ok() { [ -f "$1" ] && [ "$(sha256sum "$1" | awk '{print $1}')" = "$2" ]; }

manifest_set() {  # manifest_set <key> <json-object>
  python3 - "$DATA/MANIFEST.json" "$1" "$2" <<'PY'
import json, sys, pathlib
p = pathlib.Path(sys.argv[1])
m = json.loads(p.read_text()) if p.exists() else {}
m[sys.argv[2]] = json.loads(sys.argv[3])
p.write_text(json.dumps(m, indent=2))
PY
}

# Files written into data/ must belong to the operator, not root. Docker: run
# as the operator's uid. Rootless Podman (which `docker` is on some boxes): a
# bare --user would map to a subuid that cannot write data/, so keep-id maps
# the operator's uid straight through instead.
in_image() {
  docker image inspect "$IMAGE" >/dev/null 2>&1 || die "$IMAGE not built -- run: docker compose build"
  local as_user=(--user "$(id -u):$(id -g)")
  if docker --version 2>/dev/null | grep -qi podman; then as_user=(--userns=keep-id); fi
  # Host networking: the fetch talks to ArcGIS Online, the same way the app
  # container reaches the network. HOME points somewhere writable for the uid.
  docker run --rm --network host "${as_user[@]}" -e HOME=/tmp -v "$DATA:/app/data" "$IMAGE" "$@"
}

# -- requests ---------------------------------------------------------------------
step_requests() {
  # fetch.py skips any layer whose download already matches the server's count,
  # and build_dataset.py rewrites the Parquet atomically, so this step is safe
  # to re-run; a re-run after the weekly republish picks up the new rows.
  log "Fetching 311 layers from ArcGIS Online (config/sources.yaml, enabled layers)..."
  in_image python -m backend.build.fetch --raw /app/data/raw
  log "Building requests.parquet (unified schema + H3 cells) inside $IMAGE..."
  in_image python -m backend.build.build_dataset --data /app/data
}

# -- basemap ----------------------------------------------------------------------
pmtiles_bin() {
  local arch; arch="$(uname -m)"
  case "$arch" in aarch64|arm64) arch=arm64 ;; x86_64) ;; *) die "no go-pmtiles build for $arch" ;; esac
  local bin="$DATA/tools/pmtiles-$PMTILES_VER"
  if [ ! -x "$bin" ]; then
    local tgz="$DATA/tools/pmtiles.tar.gz" sha_var="PMTILES_SHA_$arch"
    curl -fsSL --retry 3 -o "$tgz" \
      "https://github.com/protomaps/go-pmtiles/releases/download/v$PMTILES_VER/go-pmtiles_${PMTILES_VER}_Linux_${arch}.tar.gz"
    sha_ok "$tgz" "${!sha_var}" || die "go-pmtiles checksum mismatch"
    tar xzf "$tgz" -C "$DATA/tools" pmtiles
    mv "$DATA/tools/pmtiles" "$bin"
    rm -f "$tgz"
  fi
  echo "$bin"
}

step_basemap() {
  local out="$DATA/tiles/basemap.pmtiles" bin
  bin="$(pmtiles_bin)"
  if [ -f "$out" ] && "$bin" show "$out" >/dev/null 2>&1; then
    log "basemap.pmtiles already present -- skipping"
    return
  fi
  local build
  build="$(curl -fsSL --retry 3 "$PROTOMAPS_INDEX" | python3 -c "import sys,json; print(json.load(sys.stdin)[-1]['key'])")" \
    || die "could not read the Protomaps build index ($PROTOMAPS_INDEX)"
  log "Extracting Louisville basemap from Protomaps $build (maxzoom $BASEMAP_MAXZOOM)..."
  "$bin" extract "$PROTOMAPS_BASE/$build" "$out.part" \
    --region=scripts/louisville_region.geojson --maxzoom="$BASEMAP_MAXZOOM" --download-threads=8
  mv "$out.part" "$out"
  local bytes; bytes="$(stat -c %s "$out")"
  log "basemap.pmtiles: $((bytes / 1024 / 1024)) MB"
  manifest_set basemap "{\"source\": \"Protomaps $build (OpenStreetMap contributors, ODbL)\", \"maxzoom\": $BASEMAP_MAXZOOM, \"bytes\": $bytes}"
}

# -- assets ----------------------------------------------------------------------
step_assets() {
  local dst="$DATA/assets"
  if [ -f "$dst/sprites/v4/dark.json" ] && [ -f "$dst/fonts/Noto Sans Regular/0-255.pbf" ]; then
    log "glyphs + sprites already present -- skipping"
    return
  fi
  log "Fetching map glyphs and sprites (basemaps-assets @ ${ASSETS_SHA:0:7})..."
  local tmp; tmp="$(mktemp -d)"
  curl -fsSL --retry 3 "$ASSETS_URL" | tar xz -C "$tmp"
  local src="$tmp/basemaps-assets-$ASSETS_SHA"
  mkdir -p "$dst/fonts" "$dst/sprites"
  for f in "${FONTS[@]}"; do cp -r "$src/fonts/$f" "$dst/fonts/"; done
  cp -r "$src/sprites/v4" "$dst/sprites/"
  rm -rf "$tmp"
}

case "${1:-all}" in
  requests) step_requests ;;
  basemap) step_basemap ;;
  assets) step_assets ;;
  all) step_assets; step_requests; step_basemap ;;
  *) die "unknown step '$1' (requests | basemap | assets | all)" ;;
esac
log "done: ${1:-all}"
