"""Page Louisville's 311 FeatureServer layers down to data/raw/ (run at install).

    python -m backend.build.fetch                       # every enabled layer
    python -m backend.build.fetch --layer metro_311_2025 --force

ArcGIS caps a query at 1000 rows (maxRecordCount), so a layer is fetched as:
  1. every ObjectId, in one `returnIdsOnly` call (not subject to the cap)
  2. the sorted ids cut into 1000-id chunks; each chunk is one range query,
     `oid >= first AND oid <= last`, which returns exactly that chunk
  3. chunks fetched by a few worker threads, written in id order

Step 2 makes every page independently checkable: a chunk that comes back
short, or flagged exceededTransferLimit, is an error, never silently a gap.
The total is then checked against the id list and the layer's `min_rows`.

Output per layer: <layer>.jsonl.gz (one {"a": attributes, "g": geometry} per
line) and <layer>.meta.json. Written to .part files and renamed, so an
interrupted fetch never leaves a file the build would trust. A layer whose
meta already matches the server's current count is skipped.
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import datetime as dt
import gzip
import hashlib
import json
import sys
import threading
import time
from pathlib import Path

import httpx
import yaml

PAGE = 1000
WORKERS = 4
TIMEOUT = 60.0
RETRIES = 4
# Generic client name: nothing about the operator or the box goes upstream.
HEADERS = {"User-Agent": "louisville-311-demo/1.0 (open-data fetch)"}

_local = threading.local()


def _client() -> httpx.Client:
    if not hasattr(_local, "c"):
        _local.c = httpx.Client(timeout=TIMEOUT, headers=HEADERS, follow_redirects=True)
    return _local.c


class FetchError(RuntimeError):
    pass


def _call(url: str, params: dict, *, post: bool = False) -> dict:
    """One ArcGIS REST call with retries. ArcGIS reports many failures as an
    HTTP 200 carrying {"error": {...}}, so that counts as a failure too."""
    last = ""
    for attempt in range(RETRIES):
        try:
            c = _client()
            r = c.post(url, data=params) if post else c.get(url, params=params)
            if r.status_code == 429 or r.status_code >= 500:
                raise FetchError(f"HTTP {r.status_code}")
            r.raise_for_status()
            body = r.json()
            if "error" in body:
                raise FetchError(f"ArcGIS error: {body['error']}")
            return body
        except (httpx.HTTPError, FetchError, ValueError) as e:
            last = str(e)
            time.sleep(2 * (attempt + 1))
    raise FetchError(f"{url}: gave up after {RETRIES} attempts: {last}")


def layer_url(base_url: str, name: str) -> str:
    return f"{base_url}/{name}/FeatureServer/0"


def layer_info(url: str) -> dict:
    return _call(url, {"f": "json"})


def server_count(url: str) -> int:
    return int(_call(f"{url}/query", {"where": "1=1", "returnCountOnly": "true", "f": "json"})["count"])


def object_ids(url: str) -> tuple[str, list[int]]:
    body = _call(f"{url}/query", {"where": "1=1", "returnIdsOnly": "true", "f": "json"}, post=True)
    return body["objectIdFieldName"], sorted(body.get("objectIds") or [])


def _chunk(url: str, oid_field: str, ids: list[int]) -> list[dict]:
    body = _call(f"{url}/query", {
        "where": f"{oid_field} >= {ids[0]} AND {oid_field} <= {ids[-1]}",
        "outFields": "*", "orderByFields": oid_field,
        "returnGeometry": "true", "outSR": "4326", "f": "json",
    }, post=True)
    feats = body.get("features") or []
    if body.get("exceededTransferLimit") or len(feats) != len(ids):
        raise FetchError(f"chunk {ids[0]}..{ids[-1]}: expected {len(ids)} rows, got {len(feats)}"
                         f"{' (transfer limit hit)' if body.get('exceededTransferLimit') else ''}")
    return [{"a": f.get("attributes") or {}, "g": f.get("geometry")} for f in feats]


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def fetch_layer(base_url: str, layer: dict, raw_dir: Path, *, force: bool = False,
                workers: int = WORKERS, log=print) -> dict:
    name = layer["name"]
    url = layer_url(base_url, name)
    out = raw_dir / f"{name}.jsonl.gz"
    meta_path = raw_dir / f"{name}.meta.json"

    count = server_count(url)
    if count < layer["min_rows"]:
        raise FetchError(f"{name}: server reports {count:,} rows, below min_rows {layer['min_rows']:,}")
    if not force and out.exists() and meta_path.exists():
        meta = json.loads(meta_path.read_text())
        if meta.get("rows") == count:
            log(f"{name}: {count:,} rows already fetched -- skipping")
            return meta

    info = layer_info(url)
    oid_field, ids = object_ids(url)
    if len(ids) != count:
        raise FetchError(f"{name}: {len(ids):,} object ids but count says {count:,}")
    chunks = [ids[i:i + PAGE] for i in range(0, len(ids), PAGE)]
    log(f"{name}: {count:,} rows in {len(chunks)} pages ({workers} workers)...")

    t0 = time.time()
    results: list[list[dict] | None] = [None] * len(chunks)
    with cf.ThreadPoolExecutor(max_workers=workers) as pool:
        futs = {pool.submit(_chunk, url, oid_field, c): i for i, c in enumerate(chunks)}
        done = 0
        for fut in cf.as_completed(futs):
            results[futs[fut]] = fut.result()  # a failed page fails the layer
            done += 1
            if done % 25 == 0 or done == len(chunks):
                log(f"  {name}: {done}/{len(chunks)} pages")

    part = out.with_suffix(".gz.part")
    rows = 0
    with gzip.open(part, "wt", encoding="utf-8") as f:
        for page in results:
            for rec in page or []:
                f.write(json.dumps(rec, separators=(",", ":")) + "\n")
                rows += 1
    if rows != count:
        part.unlink(missing_ok=True)
        raise FetchError(f"{name}: wrote {rows:,} rows, expected {count:,}")
    part.replace(out)

    edit = (info.get("editingInfo") or {}).get("lastEditDate")
    meta = {
        "layer": name, "url": url, "rows": rows, "oid_field": oid_field,
        "fields": [f["name"] for f in info.get("fields", [])],
        "source_last_edit": (dt.datetime.fromtimestamp(edit / 1000, dt.timezone.utc).isoformat(timespec="seconds")
                             if edit else None),
        "fetched_at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "seconds": round(time.time() - t0, 1), "sha256": _sha256(out),
    }
    meta_path.write_text(json.dumps(meta, indent=2))
    log(f"{name}: {rows:,} rows in {meta['seconds']}s")
    return meta


def load_config(path: Path) -> dict:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--config", type=Path, default=Path("/app/config/sources.yaml"))
    ap.add_argument("--raw", type=Path, default=Path("/app/data/raw"))
    ap.add_argument("--layer", action="append", help="fetch only this layer (repeatable)")
    ap.add_argument("--force", action="store_true", help="refetch even if already current")
    args = ap.parse_args(argv)

    cfg = load_config(args.config)
    layers = [l for l in cfg["layers"] if (l["name"] in args.layer if args.layer else l.get("enabled"))]
    if not layers:
        print("no layers selected", file=sys.stderr)
        return 2
    args.raw.mkdir(parents=True, exist_ok=True)
    for layer in layers:
        fetch_layer(cfg["base_url"], layer, args.raw, force=args.force)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
