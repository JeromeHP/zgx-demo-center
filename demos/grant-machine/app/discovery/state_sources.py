"""Where to look for non-federal funding, by state (no network).

Reads `data/state_funding/sources.yaml`: a committed, link-checked list of funders'
own pages for the states the shipped institutions are in. Looking a state up sends
nothing anywhere -- it is a local file -- which is why `list_state_funders` needs no
egress check. Anything the agent then wants from one of those pages goes through
`fetch_url`, and so through the egress guard, like every other request.

`US_STATES` is the canonical list `draft_profile` checks a claimed state against.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import yaml

US_STATES: tuple[str, ...] = (
    "Alabama", "Alaska", "Arizona", "Arkansas", "California", "Colorado", "Connecticut",
    "Delaware", "Florida", "Georgia", "Hawaii", "Idaho", "Illinois", "Indiana", "Iowa",
    "Kansas", "Kentucky", "Louisiana", "Maine", "Maryland", "Massachusetts", "Michigan",
    "Minnesota", "Mississippi", "Missouri", "Montana", "Nebraska", "Nevada",
    "New Hampshire", "New Jersey", "New Mexico", "New York", "North Carolina",
    "North Dakota", "Ohio", "Oklahoma", "Oregon", "Pennsylvania", "Rhode Island",
    "South Carolina", "South Dakota", "Tennessee", "Texas", "Utah", "Vermont", "Virginia",
    "Washington", "West Virginia", "Wisconsin", "Wyoming", "District of Columbia",
    "Puerto Rico", "Guam", "Virgin Islands", "American Samoa", "Northern Mariana Islands",
)

_BY_LOWER = {s.lower(): s for s in US_STATES}

KINDS = ("state_agency", "state_program", "regional", "foundation", "community_foundation", "corporate")


def canonical_state(name: str) -> str | None:
    """'north dakota' / 'North Dakota' -> 'North Dakota'; anything else -> None."""
    return _BY_LOWER.get(" ".join((name or "").split()).lower())


@dataclass(frozen=True)
class FundingSource:
    state: str
    funder: str
    kind: str
    url: str
    funds: str
    applicants: str
    program: str = ""
    fetchable: bool = True
    note: str = ""

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class StateDirectory:
    verified: str
    kinds: dict[str, str]
    by_state: dict[str, list[FundingSource]]

    @classmethod
    def load(cls, path: Path) -> "StateDirectory":
        if not path.is_file():
            return cls(verified="", kinds={}, by_state={})
        doc = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        by_state: dict[str, list[FundingSource]] = {}
        for state, entries in (doc.get("states") or {}).items():
            by_state[str(state)] = [
                FundingSource(
                    state=str(state),
                    funder=str(e.get("funder", "")),
                    kind=str(e.get("kind", "")),
                    url=str(e.get("url", "")),
                    funds=str(e.get("funds", "")),
                    applicants=str(e.get("applicants", "")),
                    program=str(e.get("program", "") or ""),
                    fetchable=bool(e.get("fetchable", True)),
                    note=str(e.get("note", "") or ""),
                )
                for e in (entries or [])
            ]
        return cls(verified=str(doc.get("verified", "")), kinds=dict(doc.get("kinds") or {}), by_state=by_state)

    def lookup(self, state: str) -> list[FundingSource]:
        canon = canonical_state(state)
        return list(self.by_state.get(canon, [])) if canon else []

    def all_sources(self) -> list[FundingSource]:
        return [s for entries in self.by_state.values() for s in entries]
