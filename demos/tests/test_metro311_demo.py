"""Louisville 311: the suite's invariants hold for the new demo.

Static checks only -- no DuckDB, no network. Ported from test_wildfire_demo.py;
backend behaviour is in test_metro311_backend.py.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
DEMO = ROOT / "louisville-311"
sys.path.insert(0, str(ROOT))

import install_plans  # noqa: E402

PLAN = install_plans.INSTALL_PLANS["metro311"]
COMPOSE = yaml.safe_load((DEMO / "docker-compose.yml").read_text(encoding="utf-8"))
SERVICE = next(iter(COMPOSE["services"].values()))
ENV = dict(e.split("=", 1) for e in SERVICE["environment"])


def test_runs_on_host_networking_with_no_published_ports():
    """Docker-published ports bypass ufw, so lockdown-tailnet.sh could not
    cover them; host networking also means the app's own bind IS the host port."""
    assert SERVICE.get("network_mode") == "host"
    assert "ports" not in SERVICE


def test_binds_its_registered_port_everywhere():
    assert int(ENV["PORT"]) == PLAN["port"] == 8100
    assert "8100" in (DEMO / "Dockerfile").read_text()
    assert "PORT=8100" in (DEMO / "start.sh").read_text()
    assert 'os.environ.get("PORT", 8100)' in (DEMO / "backend" / "main.py").read_text()
    assert "localhost:8100/api/health" in " ".join(SERVICE["healthcheck"]["test"])


def test_only_the_untracked_runtime_dir_is_writable():
    """data/ is generated and frontend/ and config/ are tracked; the app writes
    to none of them. runtime/ (playbook edits, audit log) is the one read-write
    mount, and it must be untracked and ignored (audit_ui_standard.sh #6)."""
    rw = [v for v in SERVICE["volumes"] if not v.endswith(":ro")]
    assert rw == ["./runtime:/app/runtime"]
    assert "runtime/" in (DEMO / ".gitignore").read_text().splitlines()
    assert "mkdir -p runtime" in (DEMO / "start.sh").read_text()
    import shutil
    import subprocess
    if shutil.which("git"):  # absent in the slim demo image; the host run checks it
        tracked = subprocess.run(["git", "ls-files", "runtime"], cwd=DEMO, capture_output=True, text=True).stdout
        assert tracked.strip() == "", f"runtime/ must stay untracked: {tracked}"
    # Files in runtime/ belong to the operator, not root.
    assert SERVICE.get("user", "").startswith("${UID")


def test_shares_the_plain_model_tag_and_pulls_it_guarded():
    """The plain qwen3.6:35b tag -- no Modelfile, no per-demo copy -- is the
    resident model PII and Grant Machine already use. The pull is guarded: a
    bare `ollama pull` on a box that has the tag can swap the build under them."""
    assert ENV["OLLAMA_MODEL"] == PLAN["readiness_check"]["ollama_model"] == "qwen3.6:35b"
    assert not list(DEMO.glob("Modelfile*"))
    assert not any("ollama create" in s["cmd"] for s in PLAN["steps"])
    pulls = [s["cmd"] for s in PLAN["steps"] if "ollama pull" in s["cmd"]]
    assert pulls == ["ollama list | grep -q '^qwen3.6:35b' || ollama pull qwen3.6:35b"]


def test_no_model_call_sends_num_ctx():
    """A per-request num_ctx that differs from the resident runner's reloads
    the shared 22 GB model (pii backend/llm.py)."""
    for py in (DEMO / "backend").rglob("*.py"):
        assert '"num_ctx"' not in py.read_text(), py


def test_image_is_built_before_the_dataset_step_that_runs_in_it():
    cmds = [s["cmd"] for s in PLAN["steps"]]
    build = next(i for i, c in enumerate(cmds) if "docker compose build" in c)
    data = next(i for i, c in enumerate(cmds) if "fetch_data.sh requests" in c)
    assert build < data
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
    """The demo must run with no network: every script and style is served
    from this container, including the JS modules the page imports."""
    html = (DEMO / "frontend" / "index.html").read_text(encoding="utf-8")
    html = html.split("<!-- zgx-ui:begin")[0]  # the shared chrome is audited separately
    loads = re.findall(r'<(?:script|img)\b[^>]*\bsrc="([^"]+)"', html) + \
        re.findall(r'<link\b[^>]*\bhref="([^"]+)"', html)
    assert loads
    assert loads.index("/static/vendor/h3-js.umd.js") < loads.index("/static/vendor/deck.gl.min.js")
    for ref in loads:
        assert ref.startswith("/"), f"external asset: {ref}"
    for js in (DEMO / "frontend" / "js").glob("*.js"):
        src = js.read_text(encoding="utf-8")
        for imp in re.findall(r'from\s+"([^"]+)"', src):
            assert imp.startswith("./"), f"{js.name} imports {imp}"
        for ref in re.findall(r'"(?:pmtiles://)?(https?://[^"]+)"', src):
            assert ref.startswith(("https://openstreetmap.org", "https://protomaps.com")), f"{js.name}: {ref}"
    for lib in ("maplibre-gl.js", "maplibre-gl.css", "pmtiles.js", "basemaps.js", "h3-js.umd.js", "deck.gl.min.js"):
        assert (DEMO / "frontend" / "vendor" / lib).is_file(), lib


def test_every_module_the_page_loads_exists():
    html = (DEMO / "frontend" / "index.html").read_text(encoding="utf-8")
    entry = re.search(r'<script type="module" src="/static/(js/[^"]+)"', html).group(1)
    seen, todo = set(), [entry]
    while todo:
        rel = todo.pop()
        if rel in seen:
            continue
        seen.add(rel)
        path = DEMO / "frontend" / rel
        assert path.is_file(), rel
        for imp in re.findall(r'from\s+"\./([^"]+)"', path.read_text(encoding="utf-8")):
            todo.append(f"js/{imp}")
    assert {"js/app.js", "js/map.js", "js/research.js", "js/timeline.js", "js/state.js"} <= seen


def test_generated_data_is_gitignored():
    ignore = (DEMO / ".gitignore").read_text()
    for pat in ("data/*", "!data/.gitkeep", "*.parquet", "*.pmtiles"):
        assert pat in ignore.splitlines(), pat


def test_readiness_needs_the_data_not_just_the_code():
    files = PLAN["readiness_check"]["files"]
    assert any(f.endswith("data/requests.parquet") for f in files)
    assert any(f.endswith("basemap.pmtiles") for f in files)


def test_sources_config_builds_every_year_and_the_agents_work_only_2025_26():
    """Phase 3: every layer 2010-2026 is built (Research and the map see all of
    it); the agents work only the 2025 replay layer and the 2026 live backlog.
    Every era named has an adapter, so no enabled layer can fail the install."""
    cfg = yaml.safe_load((DEMO / "config" / "sources.yaml").read_text())
    names = [l["name"] for l in cfg["layers"]]
    assert len(names) == len(set(names))
    assert all(l["enabled"] for l in cfg["layers"])
    assert {l["era"] for l in cfg["layers"]} == set("ABCDE")
    assert {l["year"] for l in cfg["layers"] if l.get("agents")} == {2025, 2026}
    assert all(l["min_rows"] <= l["rows"] for l in cfg["layers"])
    assert {l["year"] for l in cfg["layers"]} == set(range(2010, 2027))
    eras = (DEMO / "backend" / "build" / "eras.py").read_text()
    assert 'ADAPTERS = {"A": adapt_a, "B": adapt_b, "C": adapt_c, "D": adapt_d, "E": adapt_e}' in eras


def test_fetch_identifies_itself_generically():
    """Nothing about the operator or the box goes upstream."""
    fetch = (DEMO / "backend" / "build" / "fetch.py").read_text()
    ua = re.search(r'"User-Agent":\s*"([^"]+)"', fetch).group(1)
    assert "@" not in ua and "louisville-311-demo" in ua
