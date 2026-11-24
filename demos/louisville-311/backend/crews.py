"""SIMULATED crews: loaded from config/crews.yaml, expanded per program.

The city publishes no crew, shift or work-order data. Every crew and depot
here carries `simulated: True` into the API, and the UI labels them. The
what-if controls never touch the file: `crews_for(program, extra_crews=..,
extra_minutes=..)` builds an adjusted copy for one solve.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path

import yaml


@dataclass(frozen=True)
class Depot:
    id: str
    name: str
    lat: float
    lon: float
    simulated: bool = True


@dataclass(frozen=True)
class Crew:
    id: str
    program: str
    label: str
    depot: Depot
    start_min: int          # minutes after midnight
    capacity_min: int       # work + travel minutes in the shift (break excluded)
    overtime_max: int
    simulated: bool = True

    def to_dict(self) -> dict:
        d = asdict(self)
        d["depot"] = asdict(self.depot)
        return d


class CrewBook:
    def __init__(self, config_path: Path):
        raw = yaml.safe_load(Path(config_path).read_text(encoding="utf-8"))
        if raw.get("simulated") is not True:
            raise ValueError("crews.yaml must declare `simulated: true` -- these crews are not city data")
        self.depots = {k: Depot(k, v["name"], float(v["lat"]), float(v["lon"])) for k, v in raw["depots"].items()}
        s = raw["shift"]
        h, m = (int(x) for x in s["start"].split(":"))
        self.start_min = h * 60 + m
        self.shift_minutes = int(s["minutes"])
        self.break_minutes = int(s["break_minutes"])
        self.overtime_max = int(s["overtime_max"])
        self.programs: dict[str, dict] = raw["programs"]
        for pid, p in self.programs.items():
            missing = [d for d in p["depots"] if d not in self.depots]
            if missing:
                raise ValueError(f"program {pid}: unknown depots {missing}")
        self.partners = raw.get("partners", {})
        self.outreach = raw.get("outreach", {})
        self.info = raw.get("info", {})

    def program_name(self, pid: str) -> str:
        if pid in self.programs:
            return self.programs[pid]["name"]
        return {"partners": self.partners, "outreach": self.outreach, "info": self.info}.get(pid, {}).get("name", pid)

    def crews_for(self, pid: str, *, extra_crews: int = 0, extra_minutes: int = 0) -> list[Crew]:
        p = self.programs[pid]
        n = max(0, int(p["crews"]) + int(extra_crews))
        cap = max(60, self.shift_minutes - self.break_minutes + int(extra_minutes))
        prefix = "".join(w[0] for w in p["name"].replace("&", " ").split()).upper()[:3]
        crews = []
        for i in range(n):
            depot = self.depots[p["depots"][i % len(p["depots"])]]
            crews.append(Crew(id=f"{prefix}-{i + 1}", program=pid, label=f"{p['crew_label']} {i + 1}",
                              depot=depot, start_min=self.start_min, capacity_min=cap,
                              overtime_max=self.overtime_max))
        return crews

    def appointments(self, pid: str) -> dict | None:
        return self.programs.get(pid, {}).get("appointments")

    def summary(self) -> dict:
        return {
            "simulated": True,
            "shift": {"start_min": self.start_min, "minutes": self.shift_minutes, "break_minutes": self.break_minutes,
                      "overtime_max": self.overtime_max},
            "depots": {k: asdict(v) for k, v in self.depots.items()},
            "programs": {pid: {"name": p["name"], "crews": p["crews"], "crew_label": p["crew_label"],
                               "depots": p["depots"], "appointments": p.get("appointments")}
                         for pid, p in self.programs.items()},
            "partners": self.partners.get("members", []),
        }
