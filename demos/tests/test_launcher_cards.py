"""Each launcher card must agree with its own Details modal and launch ticker.

A demo is described twice in zgx-demo-launcher.html: a static card in the grid,
and a DEMOS entry rendered into the Details modal. The card's "⏱ … to load" line
is a third copy of LOAD_TIMES, which the launch ticker shows. These drifted
(a card saying "~10–15 sec" while the ticker said "60–90 sec"; titles that
differed between card and modal), so this pins them together.

It also pins the index contract: DEMOS is addressed by position (DEMOS[idx],
openModal(n), data-demo="n"), so ids must be 0..n-1 in order and every card's
openModal(n) must open its own entry.
"""

from __future__ import annotations

import html
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
HTML = (ROOT / "zgx-demo-launcher.html").read_text(encoding="utf-8")

KEYS = re.findall(r"'(\w+)'", re.search(r"const DEMO_KEY_BY_ID=\[(.*?)\];", HTML).group(1))
LOAD_TIMES = dict(re.findall(r"(\w+):'([^']*)'",
                             re.search(r"const LOAD_TIMES = \{(.*?)\};", HTML, re.S).group(1)))
ENTRIES = re.findall(r"\{id:(\d+),icon:'[^']*',color:'[^']*',kicker:'([^']*)',title:'([^']*)'", HTML)
CARDS = {
    re.search(r'id="cbadge-(\w+)"', line).group(1): line
    for line in HTML.splitlines()
    if 'class="card"' in line and 'data-demo="' in line
}


def test_demos_ids_are_contiguous_and_keyed():
    assert [int(i) for i, _, _ in ENTRIES] == list(range(len(ENTRIES)))
    assert len(KEYS) == len(ENTRIES) == len(CARDS)
    assert set(KEYS) == set(CARDS)


@pytest.mark.parametrize("key", sorted(CARDS))
def test_card_matches_its_modal_and_ticker(key):
    card = CARDS[key]
    idx = KEYS.index(key)
    assert f'data-demo="{idx}"' in card
    assert f"openModal({idx})" in card
    _, kicker, title = ENTRIES[idx]
    card_title = html.unescape(re.search(r'class="card-title">(.*?)<', card).group(1))
    card_ind = html.unescape(re.search(r'class="card-industry">(.*?)<', card).group(1))
    assert card_title == html.unescape(title)
    assert card_ind == html.unescape(kicker)
    load = re.search(r"⏱ ~?(.*?) to load", card).group(1)
    assert load == LOAD_TIMES[key].lstrip("~")
