"""Drive time between two points, for scheduling SIMULATED crews.

Haversine distance x 1.35 (a typical street-network detour factor), at
22 mph within 5 km of downtown and 35 mph elsewhere, plus a fixed 4 minutes
to park and walk up at every stop. Crude on purpose: no road graph ships
with the demo, and the same model is used for the plan and its baseline, so
comparisons between them are fair even where the absolute minutes are rough.
"""

from __future__ import annotations

import math

DETOUR = 1.35
CORE = (38.2527, -85.7585)   # downtown Louisville
CORE_RADIUS_KM = 5.0
CORE_MPH, OUTER_MPH = 22.0, 35.0
PARK_MIN = 4


def km(a: tuple[float, float], b: tuple[float, float]) -> float:
    lat1, lon1, lat2, lon2 = map(math.radians, (a[0], a[1], b[0], b[1]))
    h = math.sin((lat2 - lat1) / 2) ** 2 + math.cos(lat1) * math.cos(lat2) * math.sin((lon2 - lon1) / 2) ** 2
    return 2 * 6371.0 * math.asin(min(1.0, math.sqrt(h)))


def minutes(a: tuple[float, float], b: tuple[float, float]) -> int:
    if a == b:
        return 0
    mid = ((a[0] + b[0]) / 2, (a[1] + b[1]) / 2)
    mph = CORE_MPH if km(mid, CORE) <= CORE_RADIUS_KM else OUTER_MPH
    return max(1, round(km(a, b) * DETOUR / (mph * 1.609344) * 60))


def matrix(points: list[tuple[float, float]]) -> list[list[int]]:
    return [[minutes(p, q) for q in points] for p in points]
