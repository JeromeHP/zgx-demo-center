"""The port / demo map is served once, by the install API (GET /demos), which
reads install_plans.py — the single source of truth. The launcher no longer
hardcodes PORT_CONFLICTS / PORT_PATHS / HEALTH_CHECK_PATHS; it fetches the map
at load (initDemoMap).

This test pins the consistency that used to be maintained by hand across the
launcher HTML, install_plans.py, and RUNBOOK.md:

  * every plan has a port, and its health_url lives on that port
  * the launcher's DEMOS display array (port + path) matches install_plans.py
  * every plan is represented in the launcher's DEMOS array
  * no two demos share a port outside the declared :8000 group
  * no demo sits on an infrastructure port
  * RUNBOOK.md's port map lists every primary port
"""

from __future__ import annotations

import re
import sys
from pathlib import Path
from urllib.parse import urlsplit

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import install_plans  # noqa: E402

PLANS = install_plans.INSTALL_PLANS
HTML = (ROOT / "zgx-demo-launcher.html").read_text(encoding="utf-8")

# pharmacy / pii share :8000 by design (RUNBOOK.md); the launcher stops one
# before starting another. No other sharing is allowed.
SHARED_8000 = {"pharmacy", "pii"}
# Launcher UI, install API, SearXNG (grant's side service), Ollama.
INFRA_PORTS = {8085, 8086, 8096, 11434}


def _demos_entries() -> dict[str, tuple[int, str]]:
    """Parse the launcher's DEMOS display array: id -> (port, path).

    Each DEMOS entry puts id, port and path on its first line, so a single-line
    regex is enough to pull the functional fields out of the display metadata.
    """
    keys = re.search(r"const DEMO_KEY_BY_ID=\[(.*?)\];", HTML).group(1)
    keys = re.findall(r"'(\w+)'", keys)
    out = {}
    for idx, port, path in re.findall(
        r"\{id:(\d+),[^\n]*?port:(\d+),path:'([^']*)'", HTML
    ):
        out[keys[int(idx)]] = (int(port), path)
    return out


DEMOS = _demos_entries()


def test_every_plan_has_port_and_health_on_that_port():
    for demo_id, plan in PLANS.items():
        assert isinstance(plan.get("port"), int), f"{demo_id} has no port"
        url = urlsplit(plan["health_url"])
        assert url.port == plan["port"], f"{demo_id} health_url port != plan port"
        assert url.path, f"{demo_id} health_url has no path"


def test_every_plan_registered_in_launcher_demos():
    for demo_id in PLANS:
        assert demo_id in DEMOS, f"{demo_id} missing from launcher DEMOS array"


@pytest.mark.parametrize("demo_id", sorted(PLANS))
def test_launcher_port_and_path_match_the_plan(demo_id):
    plan = PLANS[demo_id]
    port, path = DEMOS[demo_id]
    assert port == plan["port"], "DEMOS card port disagrees with install_plans.py"
    assert path == plan.get("port_path", "/"), "DEMOS card path disagrees with install_plans.py"


def test_no_two_demos_share_a_port_outside_the_declared_8000_group():
    owners: dict[int, set[str]] = {}
    for demo_id, plan in PLANS.items():
        for port in {plan["port"], *(plan.get("extra_ports") or [])}:
            owners.setdefault(port, set()).add(demo_id)
    for port, ids in owners.items():
        if len(ids) > 1:
            assert port == 8000 and ids <= SHARED_8000, f"port {port} claimed by {sorted(ids)}"


def test_no_demo_sits_on_an_infrastructure_port():
    for demo_id, plan in PLANS.items():
        clash = {plan["port"], *(plan.get("extra_ports") or [])} & INFRA_PORTS
        assert not clash, f"{demo_id} uses reserved port(s) {sorted(clash)}"


def test_runbook_port_map_defers_to_the_live_demo_map():
    """RUNBOOK.md no longer hand-copies the port table (a fifth copy that drifted);
    it must point readers at the install API's GET /demos, built from install_plans."""
    runbook = (ROOT.parent / "RUNBOOK.md").read_text(encoding="utf-8")
    assert "## Port map" in runbook, "RUNBOOK.md lost its '## Port map' section"
    section = runbook.split("## Port map", 1)[1].split("\n## ", 1)[0]
    assert "GET /demos" in section and "install_plans.py" in section, \
        "RUNBOOK.md port map must defer to GET /demos / install_plans.py"
