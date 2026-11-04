"""Wildfire Atlas: the suite's invariants hold for the new demo.

Static checks only -- no DuckDB, no network. Backend behaviour is in
test_wildfire_backend.py.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
DEMO = ROOT / "wildfire-atlas"
sys.path.insert(0, str(ROOT))

import install_plans  # noqa: E402

PLAN = install_plans.INSTALL_PLANS["wildfire"]
COMPOSE = yaml.safe_load((DEMO / "docker-compose.yml").read_text(encoding="utf-8"))
SERVICE = next(iter(COMPOSE["services"].values()))


def test_runs_on_host_networking_with_no_published_ports():
    """Docker-published ports bypass ufw, so lockdown-tailnet.sh could not
    cover them; host networking also means the app's own bind IS the host port."""
    assert SERVICE.get("network_mode") == "host"
    assert "ports" not in SERVICE


def test_binds_its_registered_port_everywhere():
    env = dict(e.split("=", 1) for e in SERVICE["environment"])
    assert int(env["PORT"]) == PLAN["port"] == 8098
    assert "8098" in (DEMO / "Dockerfile").read_text()
    assert "PORT=8098" in (DEMO / "start.sh").read_text()
    assert 'os.environ.get("PORT", 8098)' in (DEMO / "backend" / "main.py").read_text()


def test_every_mount_is_read_only():
    """data/ is generated and frontend/ is tracked; the app writes to neither."""
    for vol in SERVICE["volumes"]:
        assert vol.endswith(":ro"), vol


def test_the_model_the_container_asks_for_is_the_one_install_registers():
    env = dict(e.split("=", 1) for e in SERVICE["environment"])
    assert env["OLLAMA_MODEL"] == PLAN["readiness_check"]["ollama_model"] == "fire-analyst"
    create = next(s["cmd"] for s in PLAN["steps"] if "ollama create" in s["cmd"])
    assert "fire-analyst -f Modelfile.fire" in create
    base = re.search(r"^FROM (\S+)", (DEMO / "Modelfile.fire").read_text(), re.M).group(1)
    pull = next(s["cmd"] for s in PLAN["steps"] if "ollama pull" in s["cmd"])
    assert pull.endswith(base)


def test_image_is_built_before_the_dataset_step_that_runs_in_it():
    cmds = [s["cmd"] for s in PLAN["steps"]]
    build = next(i for i, c in enumerate(cmds) if "docker compose build" in c)
    fires = next(i for i, c in enumerate(cmds) if "fetch_data.sh fires" in c)
    assert build < fires
    # ...and the image name fetch_data.sh runs is the one compose builds.
    fetch = (DEMO / "scripts" / "fetch_data.sh").read_text()
    assert f'IMAGE="{SERVICE["image"]}"' in fetch


def test_install_steps_point_at_steps_fetch_data_knows():
    fetch = (DEMO / "scripts" / "fetch_data.sh").read_text()
    for s in PLAN["steps"]:
        m = re.search(r"fetch_data\.sh (\w+)", s["cmd"])
        if m:
            assert f"  {m.group(1)}) step_{m.group(1)} ;;" in fetch, m.group(1)


def test_frontend_loads_nothing_from_the_internet():
    """The historical demo must run with no network: every script and style
    is served from this container."""
    html = (DEMO / "frontend" / "index.html").read_text(encoding="utf-8")
    html = html.split("<!-- zgx-ui:begin")[0]  # the shared chrome is audited separately
    # Things the page LOADS. Plain <a href> attribution links load nothing.
    loads = re.findall(r'<(?:script|img)\b[^>]*\bsrc="([^"]+)"', html) + \
        re.findall(r'<link\b[^>]*\bhref="([^"]+)"', html)
    assert loads
    assert loads.index("/static/vendor/h3-js.umd.js") < loads.index("/static/vendor/deck.gl.min.js")
    for ref in loads:
        assert ref.startswith("/"), f"external asset: {ref}"
    # URLs built in JS (tiles, glyphs, sprites) must be same-origin too.
    for ref in re.findall(r'"(?:pmtiles://)?(https?://[^"]+)"', html):
        assert ref.startswith(("https://openstreetmap.org", "https://protomaps.com")), ref
    # h3-js: found in a headless render -- deck.gl's bundle leaves it external,
    # so without it the hex layer throws "getResolution is not a function".
    for lib in ("maplibre-gl.js", "maplibre-gl.css", "pmtiles.js", "basemaps.js", "h3-js.umd.js", "deck.gl.min.js"):
        assert (DEMO / "frontend" / "vendor" / lib).is_file(), lib


def test_generated_data_is_gitignored():
    ignore = (DEMO / ".gitignore").read_text()
    for pat in ("data/*", "!data/.gitkeep", "*.parquet", "*.pmtiles"):
        assert pat in ignore.splitlines(), pat


def test_readiness_needs_the_data_not_just_the_code():
    files = PLAN["readiness_check"]["files"]
    assert any(f.endswith("data/fires.parquet") for f in files)
    assert any(f.endswith("basemap.pmtiles") for f in files)
