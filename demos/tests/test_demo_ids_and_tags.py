"""Demo ids used as install flags, and the deployment tags on launcher cards.

`--skip-<id>` is matched against install.WEB_INSTALL_IDS. An id missing there
(or a retired one like `maritime` still passed) used to be ignored silently, so
the demo it meant to skip was installed anyway. The ids are also listed by hand
in install.sh --help, so these pin all three to install_plans.py.

Each card carries a slate deployment tag (Docker or Native) that must agree
with the launcher's DOCKER_DEMOS list, which drives the actual teardown path.
"""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import install  # noqa: E402
import install_plans  # noqa: E402

HTML = (ROOT / "zgx-demo-launcher.html").read_text(encoding="utf-8")
DOCKER_DEMOS = set(re.findall(r"'(\w+)'", re.search(r"const DOCKER_DEMOS = \[(.*?)\];", HTML).group(1)))
CARDS = {
    re.search(r'id="cbadge-(\w+)"', line).group(1): line
    for line in HTML.splitlines()
    if 'class="card"' in line and 'data-demo="' in line
}


def test_every_plan_is_installable_by_id():
    assert sorted(install.WEB_INSTALL_IDS) == sorted(install_plans.INSTALL_PLANS)
    assert len(set(install.WEB_INSTALL_IDS)) == len(install.WEB_INSTALL_IDS)


def test_install_sh_help_lists_every_demo_id():
    out = subprocess.run(["bash", str(ROOT / "install.sh"), "--help"],
                         capture_output=True, text=True, check=True).stdout
    listed = set(re.search(r"ids: (.*?)\n\n", out, re.S).group(1).split())
    assert listed == set(install.WEB_INSTALL_IDS)


def test_unknown_skip_id_is_refused(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["install.py", "--skip-maritime"])
    assert install.main() == 2


@pytest.mark.parametrize("key", sorted(CARDS))
def test_card_deployment_tag_matches_docker_demos(key):
    deploy = re.findall(r'data-color="slate">(Docker|Native)<', CARDS[key])
    assert deploy == (["Docker"] if key in DOCKER_DEMOS else ["Native"])


ROW_META = dict(re.findall(r'id="row-(\w+)">.*?ir-meta">([^<]*)', HTML, re.S))
MEM_GB = {k: int(v) for k, v in re.findall(
    r"(\w+):(\d+)", re.search(r"const MEM_GB = \{(.*?)\};", HTML, re.S).group(1))}


@pytest.mark.parametrize("key", sorted(CARDS))
def test_memory_figures_agree(key):
    """Card, install row and MEM_GB state one number (scripts/measure_model_memory.py)."""
    card = re.search(r"</strong>~(\d+)GB", CARDS[key]).group(1)
    row = re.search(r"~(\d+)GB", ROW_META[key]).group(1)
    assert int(card) == int(row) == MEM_GB[key]


@pytest.mark.parametrize("key", sorted(CARDS))
def test_online_demos_are_not_tagged_air_gap(key):
    online = install_plans.INSTALL_PLANS[key].get("network") == "online"
    tagged = ">Air-Gap<" in CARDS[key]
    assert not (online and tagged)
