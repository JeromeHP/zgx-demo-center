"""The UI is plain JS against a static document, so a renamed element fails at
runtime in the browser and nowhere else.

This caught a real one: `pill-app-conn-text` outlived the element it referenced when
Discover replaced that pill, throwing a TypeError on every network_status event — a
timer that fires for the whole run.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

WEB = Path(__file__).resolve().parents[1] / "web"
JS = (WEB / "app.js").read_text(encoding="utf-8")
HTML = (WEB / "index.html").read_text(encoding="utf-8")

_HTML_IDS = set(re.findall(r'id="([^"]+)"', HTML))


def test_every_element_the_script_reaches_for_exists():
    referenced = set(re.findall(r'\$\$?\("#([a-zA-Z0-9_-]+)"\)', JS))
    assert referenced, "sanity: the selector pattern should match something"
    assert sorted(r for r in referenced if r not in _HTML_IDS) == []


def test_every_inline_handler_names_a_real_function():
    handlers = set(re.findall(r'on\w+="(\w+)\(', HTML))
    defined = set(re.findall(r"function (\w+)\(", JS))
    assert sorted(h for h in handlers if h not in defined) == []


@pytest.mark.parametrize("mode", ["story", "explore", "discover", "grade", "replay"])
def test_every_mode_in_the_selector_has_its_controls(mode):
    assert f'<option value="{mode}">' in HTML
    if mode in ("explore", "discover", "grade", "replay"):
        assert f'id="{mode}-group"' in HTML, f"{mode} has no control group to show"


def test_every_output_tab_has_a_panel():
    tabs = set(re.findall(r'data-tab="([a-z]+)"', HTML))
    panels = set(re.findall(r'id="panel-([a-z]+)"', HTML))
    assert tabs and tabs == panels, f"tabs {tabs ^ panels} have no matching panel"


def test_the_ui_makes_no_external_requests():
    """Restated here as a test, not only in the portability audit: the UI must render
    with the network unplugged."""
    urls = [u for u in re.findall(r'https?://[^\s"\'<>)]+', HTML + JS)
            if not any(local in u for local in ("localhost", "127.0.0.1"))]
    assert urls == [], f"external URL in the UI: {urls}"
