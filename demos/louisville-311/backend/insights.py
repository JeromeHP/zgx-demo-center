"""Leadership insights: three questions a 311 director asks, answered by SQL.

No model computes these numbers. Each insight is a handful of plain queries
over the sealed store, returned WITH the SQL that produced every figure, so a
viewer can read and re-run it (the acceptance test runs each figure again as a
direct query). The model's only part is the optional briefing (main.py
/api/insights/brief), and its numbers are checked against these results
(deep.ground) the same way deep research's are.

  aging      the open backlog by age -- what is stuck, and since when
  hotspots   where requests are rising: the last 13 weeks against the same 13
             weeks a year earlier, per H3 cell (res 8, ~0.7 km2)
  equity     district response times ADJUSTED FOR THE MIX OF REQUESTS: each
             closed request is ranked against the same type in the same year
             citywide, so a district is not "slow" just because it files more
             of the slow kinds

Where the data cannot carry a measure, the insight says so (`caveats`)
instead of computing it anyway: status exists only from 2022, hand-off types
close when they are passed on (not when fixed), districts are today's lines.
"""

from __future__ import annotations

import datetime as dt
import math
from statistics import NormalDist

from backend.sqlguard import TABLE

# Types whose close date is the day the request was passed to the department that
# does the work (research.py SCHEMA): their days_to_close says nothing about the repair.
HANDOFF_TYPES = ("Streets", "Traffic Signals", "Street Signs", "Sidewalks/Curbs", "Street Lights",
                 "Drainage and Sewer", "KYTC", "Solid Waste Missed Services", "Solid Waste Container Request",
                 "Animal Issue")
AGE_BUCKETS = ((7, "0–7 days"), (30, "8–30 days"), (90, "31–90 days"), (365, "91 days–1 year"), (None, "Over 1 year"))
HOTSPOT_DAYS = 91           # 13 weeks
HOTSPOT_MIN_RECENT = 20     # a cell needs this many recent requests to be ranked
EQUITY_FROM_YEAR = 2023     # today's district lines took effect for 2023
EQUITY_MIN_TYPE_YEAR = 30   # a type-year needs this many closed requests citywide to rank against
EQUITY_MIN_POINTS = 2.0     # a district is called slower/faster only this far from the norm (and significant)
HOTSPOT_ALPHA = 0.05        # family-wise: the bar is corrected for the number of cells compared


def _q(s: str) -> str:
    return "'" + s.replace("'", "''") + "'"


class Insights:
    def __init__(self, store):
        self.store = store
        self._cache: dict[str, dict] = {}
        cols = store._columns
        self.district = "district_now" if "district_now" in cols else "council_district"
        # Status is recorded from 2022 (era E); before that OPEN is a frozen export.
        self.status_years = "era = 'E'" if "era" in cols else "year >= 2022"

    def _run(self, sql: str):
        cols, rows, _ = self.store.run(sql)
        return cols, rows

    def _as_of_sql(self) -> str:
        """Per-layer 'as of' dates as a VALUES list: an open request's age is measured to the
        day its layer was last republished, not to the end of the whole record."""
        by = self.store.as_of_by_layer or {}
        if not by:
            return f"(SELECT DATE '{self.store.as_of}' AS as_of, NULL::VARCHAR AS layer)"
        vals = ", ".join(f"({_q(layer)}, DATE '{d}')" for layer, d in sorted(by.items()))
        return f"(SELECT * FROM (VALUES {vals}) v(layer, as_of))"

    # -- backlog aging ------------------------------------------------------------------

    def aging(self) -> dict:
        if "aging" in self._cache:
            return self._cache["aging"]
        a = self._as_of_sql()
        join = (f"JOIN {a} a ON a.layer = r.layer" if self.store.as_of_by_layer else f"CROSS JOIN {a} a")
        base = (f"SELECT r.*, date_diff('day', r.requested_date, a.as_of) AS age FROM {TABLE} r {join} "
                f"WHERE r.status = 'OPEN' AND NOT r.info_only AND r.{self.status_years}")
        bucket = "CASE " + " ".join(
            f"WHEN age <= {lim} THEN {_q(lbl)}" for lim, lbl in AGE_BUCKETS if lim is not None) + \
            f" ELSE {_q(AGE_BUCKETS[-1][1])} END"
        agents = ", ".join(_q(l) for l in self.store.agent_layers)
        # The live backlog is the agents' layers (2025-26): the same open work the Dispatch tab
        # works. Older layers' OPEN requests are shown apart -- a long tail that is partly records.
        base = f"SELECT *, layer IN ({agents}) AS live FROM ({base})"
        sql = {
            "headline": f"WITH o AS ({base}) SELECT count(*) FILTER (WHERE live) AS live_backlog, "
                        f"median(age) FILTER (WHERE live) AS live_median_age_days, "
                        f"count(*) FILTER (WHERE live AND age > 90) AS live_over_90_days, "
                        f"min(year) FILTER (WHERE live) AS live_from, max(year) FILTER (WHERE live) AS live_to, "
                        f"count(*) FILTER (WHERE NOT live) AS older_still_open, "
                        f"min(year) FILTER (WHERE NOT live) AS older_from, max(year) FILTER (WHERE NOT live) AS older_to, "
                        f"count(*) AS all_open, count(*) FILTER (WHERE age > 365) AS all_over_1_year FROM o",
            "buckets": f"WITH o AS ({base}) SELECT {bucket} AS age, count(*) AS open_work, min(age) AS lo "
                       f"FROM o WHERE live GROUP BY 1 ORDER BY lo",
            "by_year": f"WITH o AS ({base}) SELECT year AS filed, count(*) AS open_work, median(age) AS median_age_days "
                       f"FROM o GROUP BY 1 ORDER BY 1",
            "by_type": f"WITH o AS ({base}) SELECT service_name, count(*) AS open_work, median(age) AS median_age_days, "
                       f"count(*) FILTER (WHERE age > 365) AS over_1_year, "
                       f"round(100.0 * count(*) FILTER (WHERE age > 365) / count(*), 1) AS pct_over_1_year "
                       f"FROM o GROUP BY 1 ORDER BY over_1_year DESC, open_work DESC LIMIT 12",
            "by_district": f"WITH o AS ({base}) SELECT {self.district} AS district, count(*) AS open_work, "
                           f"count(*) FILTER (WHERE age > 365) AS over_1_year FROM o "
                           f"WHERE {self.district} IS NOT NULL GROUP BY 1 ORDER BY 1",
        }
        out = {k: self._table(v) for k, v in sql.items()}
        for t in out.values():
            if t["columns"][-1] == "lo":
                t["columns"] = t["columns"][:-1]
                t["rows"] = [r[:-1] for r in t["rows"]]
        h = dict(zip(out["headline"]["columns"], out["headline"]["rows"][0]))
        as_of = sorted({d for l, d in (self.store.as_of_by_layer or {}).items() if d.year >= 2023}) or [self.store.as_of]
        res = {
            "headline": h, "tables": out, "sql": sql,
            "as_of": [d.isoformat() for d in as_of],
            "live_years": sorted({y for y in (h.get("live_from"), h.get("live_to")) if y is not None}),
            "caveats": [
                "The live backlog is the open work filed in the years the agents work, the same set the Dispatch "
                "tab shows. Older requests still OPEN in the city's records are counted apart.",
                "Open means OPEN in the city's latest republish of each year's layer; age is counted to that date.",
                "Only requests filed from 2022 on: the older systems' exports do not record whether a request is open.",
                "Info calls (NSR) are excluded: they are questions, never worked, and never closed.",
                "Hand-off types (Streets, Street Lights, Animal Issue, ...) close when passed to the department, so "
                "their open requests are the ones not yet handed off.",
                "Some very old open requests are probably done but were never closed in the system: a long tail is "
                "partly a records problem, which is itself worth knowing.",
            ],
        }
        self._cache["aging"] = res
        return res

    # -- where requests are rising ------------------------------------------------------

    def hotspots(self, group: str | None = None) -> dict:
        key = f"hotspots:{group or ''}"
        if key in self._cache:
            return self._cache[key]
        end = self.store.date_range[1]
        r0, b1 = end - dt.timedelta(days=HOTSPOT_DAYS), end - dt.timedelta(days=365)
        b0 = b1 - dt.timedelta(days=HOTSPOT_DAYS)
        gf = f" AND service_group = {_q(group)}" if group else ""
        win = (f"CASE WHEN requested_date > DATE '{r0}' AND requested_date <= DATE '{end}' THEN 'recent' "
               f"WHEN requested_date > DATE '{b0}' AND requested_date <= DATE '{b1}' THEN 'base' END")
        base = (f"SELECT *, {win} AS w FROM {TABLE} WHERE NOT info_only AND h3_8 IS NOT NULL{gf} "
                f"AND requested_date > DATE '{b0}'")
        counts = (f"WITH x AS ({base}), c AS (SELECT h3_8, count(*) FILTER (WHERE w = 'recent') AS recent, "
                  f"count(*) FILTER (WHERE w = 'base') AS year_before FROM x WHERE w IS NOT NULL GROUP BY 1) ")
        tested_sql = counts + f"SELECT count(*) AS cells_compared FROM c WHERE recent >= {HOTSPOT_MIN_RECENT}"
        tested = self._table(tested_sql)["rows"][0][0] or 0
        # Hundreds of cells are compared at once, so a few rise sharply by chance alone: the bar is
        # Bonferroni-corrected for the number compared (one-sided, family-wise 5%).
        z_bar = round(NormalDist().inv_cdf(1 - HOTSPOT_ALPHA / max(tested, 1)), 2)
        cells = (counts + f"SELECT h3_8, recent, year_before, recent - year_before AS change, "
                 f"round((recent - year_before) / sqrt(recent + year_before), 2) AS z FROM c "
                 f"WHERE recent >= {HOTSPOT_MIN_RECENT} AND recent > year_before "
                 f"AND (recent - year_before) / sqrt(recent + year_before) >= {z_bar} ORDER BY z DESC LIMIT 10")
        sql = {
            "compared": tested_sql,
            "citywide": f"WITH x AS ({base}) SELECT count(*) FILTER (WHERE w = 'recent') AS recent, "
                        f"count(*) FILTER (WHERE w = 'base') AS year_before, "
                        f"round(100.0 * avg((lat IS NOT NULL)::INT) FILTER (WHERE w = 'recent'), 1) AS pct_located_recent, "
                        f"round(100.0 * avg((lat IS NOT NULL)::INT) FILTER (WHERE w = 'base'), 1) AS pct_located_year_before "
                        f"FROM (SELECT *, {win} AS w FROM {TABLE} WHERE NOT info_only{gf}) WHERE w IS NOT NULL",
            "cells": cells,
            # What is driving each top cell: the type that grew most, the busiest address, its district.
            "drivers": f"WITH x AS ({base}), top AS ({cells}), t AS (SELECT h3_8, service_name, "
                       f"count(*) FILTER (WHERE w = 'recent') - count(*) FILTER (WHERE w = 'base') AS grew, "
                       f"count(*) FILTER (WHERE w = 'recent') AS recent FROM x WHERE h3_8 IN (SELECT h3_8 FROM top) "
                       f"GROUP BY 1, 2) SELECT t.h3_8, arg_max(t.service_name, t.grew) AS top_type, max(t.grew) AS type_grew, "
                       # Most frequent, ties broken by value: mode() picks arbitrarily among ties.
                       f"(SELECT address FROM x WHERE x.h3_8 = t.h3_8 AND w = 'recent' AND address IS NOT NULL "
                       f"GROUP BY 1 ORDER BY count(*) DESC, 1 LIMIT 1) AS busiest_address, "
                       f"(SELECT {self.district} FROM x WHERE x.h3_8 = t.h3_8 AND w = 'recent' AND {self.district} IS NOT NULL "
                       f"GROUP BY 1 ORDER BY count(*) DESC, 1 LIMIT 1) AS district "
                       f"FROM t GROUP BY 1",
            # Who filed them, as far as the record says: through the call center, or with no channel
            # recorded (which can include inspectors' own cases -- the data cannot say).
            "channels": f"WITH x AS ({base}), top AS ({cells}) SELECT h3_8, "
                        f"count(*) FILTER (WHERE w = 'recent' AND channel = 'Call Center') AS call_center_recent, "
                        f"count(*) FILTER (WHERE w = 'base' AND channel = 'Call Center') AS call_center_year_before, "
                        f"count(*) FILTER (WHERE w = 'recent' AND channel IS DISTINCT FROM 'Call Center') AS other_recent, "
                        f"count(*) FILTER (WHERE w = 'base' AND channel IS DISTINCT FROM 'Call Center') AS other_year_before "
                        f"FROM x WHERE h3_8 IN (SELECT h3_8 FROM top) GROUP BY 1",
        }
        city = self._table(sql["citywide"])
        top = self._table(sql["cells"])
        drv = {r[0]: r[1:] for r in self._table(sql["drivers"])["rows"]}
        chan = {r[0]: r[1:] for r in self._table(sql["channels"])["rows"]}
        rows = []
        for k, (cell, recent, before, change, z) in enumerate(top["rows"], 1):
            t, grew, addr, dist = drv.get(cell, (None, None, None, None))
            cc_r, cc_b, ot_r, ot_b = chan.get(cell, (None, None, None, None))
            rows.append({"rank": k, "cell": format(int(cell), "x"), "recent": recent, "year_before": before,
                         "change": change, "z": z, "top_type": t, "type_grew": grew, "busiest_address": addr,
                         "district": dist, "call_center": [cc_b, cc_r], "no_channel_recorded": [ot_b, ot_r]})
        c = dict(zip(city["columns"], city["rows"][0])) if city["rows"] else {}
        res = {
            "group": group or None, "windows": {"recent": [r0 + dt.timedelta(days=1), end],
                                                "year_before": [b0 + dt.timedelta(days=1), b1]},
            "citywide": c, "cells": rows, "sql": sql, "cells_compared": tested, "z_bar": z_bar,
            "method": f"H3 resolution 8 cells (about 0.7 km²). For each, requests in the last {HOTSPOT_DAYS} days "
                      f"against the same {HOTSPOT_DAYS} days a year earlier; z = (recent − year before) / "
                      f"√(recent + year before), the standard test for a change between two counts. {tested} cells "
                      f"with {HOTSPOT_MIN_RECENT}+ recent requests were compared, so a few rise sharply by chance alone: "
                      f"a cell is shown only if z ≥ {z_bar}, the bar corrected for comparing {tested} at once "
                      f"(Bonferroni, 5%). At most ten are shown.",
            "caveats": [
                f"Requests with a map location only: {c.get('pct_located_recent')}% of recent requests and "
                f"{c.get('pct_located_year_before')}% a year before, so the comparison is like for like.",
                "Info calls are excluded. A rise can be one resident filing many requests: check the busiest address.",
                "Requests not taken by the call center have no channel recorded, and the data cannot say who filed "
                "them: a rise there can be an inspection sweep rather than residents reporting more.",
                "More requests is more reported, not necessarily more problems.",
            ],
        }
        self._cache[key] = res
        return res

    # -- type-adjusted district response ------------------------------------------------

    def equity(self) -> dict:
        if "equity" in self._cache:
            return self._cache["equity"]
        handoff = ", ".join(_q(t) for t in HANDOFF_TYPES)
        d = self.district
        scope = (f"NOT info_only AND year >= {EQUITY_FROM_YEAR} AND {d} IS NOT NULL "
                 f"AND service_name NOT IN ({handoff})")
        closed = (f"SELECT service_name, year, {d} AS district, days_to_close AS x FROM {TABLE} "
                  f"WHERE status = 'CLOSED' AND days_to_close >= 0 AND {scope}")
        # Mid-rank percentile of each request among the same type and year citywide: 0 = fastest,
        # 1 = slowest, ties split. Its city-wide average is exactly 0.5 by construction.
        ranked = (f"WITH c AS ({closed}), r AS (SELECT *, rank() OVER w - 1 AS faster, "
                  f"count(*) OVER (PARTITION BY service_name, year, x) AS ties, "
                  f"count(*) OVER (PARTITION BY service_name, year) AS n FROM c "
                  f"WINDOW w AS (PARTITION BY service_name, year ORDER BY x)) "
                  f"SELECT *, (faster + 0.5 * ties) / n AS pct FROM r WHERE n >= {EQUITY_MIN_TYPE_YEAR}")
        sql = {
            "districts": f"WITH p AS ({ranked}) SELECT district, count(*) AS closed, "
                         f"round(100 * (avg(pct) - 0.5), 1) AS slower_than_city_pts, "
                         f"round(100 * 1.96 * stddev_samp(pct) / sqrt(count(*)), 1) AS ci95_pts, "
                         f"median(x) AS raw_median_days FROM p GROUP BY 1 ORDER BY slower_than_city_pts DESC",
            "scope": f"WITH p AS ({ranked}) SELECT count(*) AS closed_requests, count(DISTINCT service_name) AS types, "
                     f"min(year) AS from_year, max(year) AS to_year, median(x) AS city_median_days FROM p",
            # Only closed requests can be ranked. A district with many of the same requests still open
            # may look faster than it is, so its open share is shown beside its score.
            "still_open": f"SELECT {d} AS district, round(100.0 * count(*) FILTER (WHERE status = 'OPEN') / count(*), 1) "
                          f"AS pct_still_open FROM {TABLE} WHERE {scope} GROUP BY 1 ORDER BY 1",
            # Why adjustment matters: each district's mix of slow vs fast types.
            "mix": f"WITH p AS ({ranked}), tm AS (SELECT service_name, median(x) AS type_median FROM p GROUP BY 1) "
                   f"SELECT district, round(avg(tm.type_median), 1) AS typical_days_for_its_mix FROM p "
                   f"JOIN tm USING (service_name) GROUP BY 1 ORDER BY 1",
        }
        dist = self._table(sql["districts"])
        scope = self._table(sql["scope"])
        mix = {r[0]: r[1] for r in self._table(sql["mix"])["rows"]}
        still_open = {r[0]: r[1] for r in self._table(sql["still_open"])["rows"]}
        rows = []
        for district, n, pts, ci, raw in dist["rows"]:
            sig = ("slower" if pts - ci > 0 and pts >= EQUITY_MIN_POINTS else
                   "faster" if pts + ci < 0 and pts <= -EQUITY_MIN_POINTS else "about the same")
            rows.append({"district": district, "closed": n, "slower_than_city_pts": pts, "ci95_pts": ci,
                         "raw_median_days": raw, "typical_days_for_its_mix": mix.get(district),
                         "pct_still_open": still_open.get(district), "verdict": sig})
        # Ranks by raw median vs adjusted, to show what the adjustment changes.
        by_raw = sorted(rows, key=lambda r: (-(r["raw_median_days"] or 0), r["district"]))
        for k, r in enumerate(by_raw, 1):
            r["rank_raw"] = k
        for k, r in enumerate(rows, 1):
            r["rank_adjusted"] = k
        res = {
            "districts": rows, "scope": dict(zip(scope["columns"], scope["rows"][0])) if scope["rows"] else {},
            "sql": sql, "excluded_types": list(HANDOFF_TYPES),
            "method": "Each closed request is ranked against every closed request of the same type filed the same "
                      "year citywide (a mid-rank percentile: 0 = fastest, 100 = slowest). A district's score is its "
                      "average minus 50: +5 points means its requests close slower than 55% of the same requests "
                      f"citywide, on average. The ± is a 95% interval. A district is called 'slower' or 'faster' only "
                      f"when it is at least {EQUITY_MIN_POINTS:g} points from the norm AND the interval excludes 0; "
                      f"smaller differences are 'about the same'.",
            "caveats": [
                f"Closed requests filed {EQUITY_FROM_YEAR} on (today's council districts, from each request's "
                "location), excluding info calls.",
                "Hand-off types are left out: they close when passed to the department, not when fixed.",
                "Close time is when the request was closed in the 311 system; it can lag or lead the work.",
                "Only closed requests can be ranked: a district with many of the same requests still open may look "
                "faster than it is (its % still open is shown beside it).",
                "The city norm is the average request citywide, so the busiest districts weigh most in it; districts "
                "that file few requests are compared with a norm set mostly by others.",
                f"A type is compared only in years with {EQUITY_MIN_TYPE_YEAR}+ closed requests citywide.",
            ],
        }
        self._cache["equity"] = res
        return res

    # -- helpers ------------------------------------------------------------------------

    def _table(self, sql: str) -> dict:
        cols, rows = self._run(sql)
        return {"columns": cols, "rows": [[_cell(v) for v in r] for r in rows]}

    def numbers(self) -> list:
        """Every figure the briefing may quote (for deep.ground)."""
        out = []
        for res in (self.aging(), self.hotspots(), self.equity()):
            out.append(res)
        return out

    def brief_context(self) -> str:
        """The three insights as compact text: the ONLY facts the leadership briefing sees."""
        a, h, e = self.aging(), self.hotspots(), self.equity()
        hd = a["headline"]
        years = a.get("live_years") or []
        lines = [f"BACKLOG (as of {', '.join(a['as_of'])}): the live backlog -- open work requests filed "
                 f"{'-'.join(str(y) for y in (years[0], years[-1])) if years else 'recently'}, the set the Dispatch "
                 f"tab works -- is {hd['live_backlog']} open; median age {hd['live_median_age_days']} days; "
                 f"{hd['live_over_90_days']} older than 90 days. Separately, {hd['older_still_open']} requests filed "
                 f"{hd['older_from']}-{hd['older_to']} are still OPEN in the city's records (a long tail that is partly "
                 f"a records problem: work done but never closed).",
                 "Live backlog by age: " + "; ".join(f"{r[0]} {r[1]}" for r in a["tables"]["buckets"]["rows"]),
                 "Open by year filed: " + "; ".join(f"{r[0]}: {r[1]}" for r in a["tables"]["by_year"]["rows"]),
                 # Two lists, not one list with tags: the model generalised a tag to its neighbours.
                 # One number per type, its scope named: given "X of Y open", the model attached Y to the
                 # live backlog. Two lists, not one list with tags: it generalised a tag to its neighbours.
                 "Requests open more than a year, counting every year filed since 2022 (live and older), HAND-OFF "
                 "types (they close when passed to the department, so these were never closed in the 311 system -- "
                 "not repairs waiting): " + ("; ".join(
                     f"{r[0]} {r[3]}" for r in a["tables"]["by_type"]["rows"] if r[0] in HANDOFF_TYPES) or "none"),
                 "Requests open more than a year, counting every year filed since 2022, types the city works to "
                 "completion (NOT hand-off types): " + ("; ".join(
                     f"{r[0]} {r[3]}" for r in a["tables"]["by_type"]["rows"] if r[0] not in HANDOFF_TYPES) or "none")]
        w = h["windows"]
        lines.append(f"WHERE REQUESTS ARE RISING ({w['recent'][0]} to {w['recent'][1]} vs {w['year_before'][0]} to "
                     f"{w['year_before'][1]}): citywide {h['citywide'].get('recent')} requests vs "
                     f"{h['citywide'].get('year_before')}. {h['cells_compared']} areas compared; {len(h['cells'])} rose "
                     f"beyond chance: " + ("; ".join(
                         f"#{c['rank']} near {c['busiest_address']} (district {c['district']}): {c['recent']} vs "
                         f"{c['year_before']} (+{c['change']}), mostly {c['top_type']} (+{c['type_grew']}); via the call "
                         f"center {c['call_center'][0]} then {c['call_center'][1]}, with no channel recorded "
                         f"{c['no_channel_recorded'][0]} then {c['no_channel_recorded'][1]}"
                         for c in h["cells"][:5]) or "none") + ". A rise with no channel recorded may be an inspection "
                     "sweep rather than residents reporting more; the data cannot say.")
        s = e["scope"]
        slow = [r for r in e["districts"] if r["verdict"] == "slower"]
        fast = [r for r in e["districts"] if r["verdict"] == "faster"]
        lines.append(f"DISTRICT RESPONSE, adjusted for request mix ({s.get('closed_requests')} closed requests, "
                     f"{s.get('from_year')}-{s.get('to_year')}, hand-off types excluded; points = percentile points "
                     f"slower than the same type citywide): slower: " + "; ".join(
                         f"district {r['district']} +{r['slower_than_city_pts']} (±{r['ci95_pts']})" for r in slow[:5])
                     + ". Faster: " + "; ".join(
                         f"district {r['district']} {r['slower_than_city_pts']} (±{r['ci95_pts']})" for r in fast[-5:]) + ".")
        return "\n".join(lines)


def _cell(v):
    if isinstance(v, float):
        return None if math.isnan(v) else round(v, 2)
    if isinstance(v, (dt.date, dt.datetime)):
        return v.isoformat()
    if hasattr(v, "__float__") and not isinstance(v, (int, bool)):
        return round(float(v), 2)
    return v
