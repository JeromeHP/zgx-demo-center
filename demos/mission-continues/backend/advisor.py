"""Mission Continues — the local advisor (spec §7).

The model's job is narrow on purpose: read the commander's intent and the
situation reports, choose ONE of the candidates the simulation already
generated and validated, and explain the trade-off in a sentence. It never
supplies a route, a time or a count.

Its answer is validated before it is shown as actionable:
  - well-formed JSON with exactly the expected fields
  - state_revision equals the revision it was asked about (and the mission has
    not moved on while it was thinking)
  - candidate_id is one of the candidates offered
  - short: the spec asks for ~40 words; more than MAX_WORDS is rejected
  - every number in its prose appears in the facts it was given -- it may
    repeat the simulation's numbers, never invent or compute its own

Anything else -- timeout, Ollama down, malformed or invalid output -- yields a
rule-based pick that is labelled as a CALCULATED FALLBACK, with the reason.
Canned text is never presented as a model response.
"""

from __future__ import annotations

import json
import math
import re
import time

import httpx

try:  # noqa: E402 -- `python backend/main.py` vs `uvicorn backend.main:app`
    from sim import InvalidAction, Mission, StaleRevision
except ImportError:  # pragma: no cover
    from backend.sim import InvalidAction, Mission, StaleRevision

MAX_WORDS = 60          # prompt asks for ~40; this is the hard rejection line
NUM_BATCH = 256         # KNOWN-ISSUES.md: qwen3.6:35b crashes at >=1024-token prompts with 512
KEEP_ALIVE = "30m"

SYSTEM_PROMPT = """You are the decision-support assistant for a storm-resupply mission. You run locally, on the mission's own computer.

You do not plan routes or calculate anything. The mission system has already calculated every feasible response and its consequences. Your job: choose the candidate that best fits the commander's intent and the situation reports, and explain the trade-off to the commander.

Rules:
- candidate_id must be exactly one of the candidate ids given.
- state_revision must equal the state_revision given.
- The commander's intent is your primary guide. Situation reports can change what "if possible" or "acceptable" means; when one changes your choice, say so.
- A situation report that says an outcome is not acceptable is a hard constraint: rule out every candidate that produces it. A possible future need is a preference: weigh it only among candidates that meet the hard constraints.
- First, assess every candidate: in "violates", name any hard constraint from the intent or situation reports that the candidate's calculated outcome breaks ("none" if it breaks none); "acceptable" is false if it breaks one.
- Choose an acceptable candidate. If none or several are acceptable, choose the one that best fits the intent and preferences.
- Your reason must not contradict your assessment or your choice.
- Use only numbers and times that appear in the input, written exactly as given. Never calculate or estimate a new number.
- Each candidate states whether it keeps all deliveries on time and whether the reserve truck stays available. These are calculated facts; rely on them, do not re-derive them.
- reason: one sentence, at most 25 words, naming the chosen action and connecting it to the intent and situation.
- tradeoff: what this choice costs, at most 15 words.
- candidate_id: the id of the candidate your reason chose.
- recommendation: the action, at most 8 words.
- Plain language for a non-specialist. No preamble."""


def response_schema(candidate_ids: list[str]) -> dict:
    return {
        "type": "object",
        # Order matters: the model judges every candidate, then writes its
        # reason, and only then commits to an id, so the choice follows the
        # reasoning. With candidate_id first it picked whichever candidate was
        # listed first; without the per-candidate assessment it sometimes
        # misread a late plan as on time when two reports pulled opposite ways.
        "properties": {
            "state_revision": {"type": "integer"},
            "assessment": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "candidate_id": {"type": "string", "enum": candidate_ids},
                        "violates": {"type": "string"},
                        "acceptable": {"type": "boolean"},
                    },
                    "required": ["candidate_id", "violates", "acceptable"],
                },
            },
            "reason": {"type": "string"},
            "tradeoff": {"type": "string"},
            "candidate_id": {"type": "string", "enum": candidate_ids},
            "recommendation": {"type": "string"},
        },
        "required": ["state_revision", "assessment", "reason", "tradeoff", "candidate_id", "recommendation"],
    }


# ── formatting: the same strings the page shows ─────────────────────────────

def fmt_clock(m: float, base: str) -> str:
    bh, bm = (int(x) for x in base.split(":"))
    tot = round((bh * 60 + bm + m) * 60)
    return f"{tot // 3600}:{(tot % 3600) // 60:02d}"


def fmt_delivery(eta: float, late_min: float, base: str) -> str:
    when = fmt_clock(eta, base)
    return f"{when}, {max(1, math.ceil(late_min))} min late" if late_min > 0 else f"{when}, on time"


_WORDS = {w: str(i) for i, w in enumerate(
    "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen "
    "sixteen seventeen eighteen nineteen twenty".split())}


def numbers_in(text: str) -> set[str]:
    """Digit runs plus spelled-out numbers ("two minutes" must not slip past)."""
    found = {str(int(d)) for d in re.findall(r"\d+", text)}   # "09" and "9" are the same number
    found |= {_WORDS[w] for w in re.findall(r"[a-z]+", text.lower()) if w in _WORDS}
    return found


class Advisor:
    def __init__(self, ollama_url: str, model: str, timeout_s: float = 8.0,
                 transport: httpx.AsyncBaseTransport | None = None, ledger=None):
        self.url = ollama_url.rstrip("/")
        self.model = model
        self.timeout_s = timeout_s
        self.client = httpx.AsyncClient(timeout=timeout_s, transport=transport)
        self.ledger = ledger
        self.cache: dict[tuple, dict] = {}
        self.last: dict | None = None        # for the presenter view

    async def aclose(self) -> None:
        await self.client.aclose()

    # ── prompt ──
    def facts(self, m: Mission, intent_id: str, chip_ids: list[str]) -> dict:
        sc = m.sc
        intents = {i["id"]: i for i in sc["intents"]}
        chips = {c["id"]: c for c in sc["chips"]}
        if intent_id not in intents:
            raise InvalidAction(f"unknown intent {intent_id!r}")
        unknown = [c for c in chip_ids if c not in chips]
        if unknown:
            raise InvalidAction(f"unknown situation report(s) {unknown}")
        if m.phase != "decision":
            raise InvalidAction("there is no pending decision")
        base = sc["clock_base"]
        dis = sc["disruption"]
        veh = m.vehicles[dis["affected_vehicle"]]
        sh = sc["shelters"][veh["assignment"]]
        bridge = m.bridges[dis["bridge"]]["name"]
        names = {sid: s["short"] for sid, s in sc["shelters"].items()}
        cands = []
        for c in m.candidates.values():
            imp = c["impacts"]
            entry = {"id": c["id"], "action": c["label"] + ". " + c["summary"],
                     f"{names[veh['assignment']].lower()}_delivery": fmt_delivery(imp["north_eta"], imp["north_late_min"], base)}
            for sid, eta in imp["other_etas"].items():
                entry[f"{names[sid].lower()}_delivery"] = fmt_delivery(eta, eta - sc["shelters"][sid]["deadline_min"], base)
            entry["all_deliveries_on_time"] = "yes" if imp["north_late_min"] <= 0 and all(
                eta <= sc["shelters"][sid]["deadline_min"] for sid, eta in imp["other_etas"].items()) else "no"
            entry["reserve_truck_after"] = imp["reserve_after"]
            entry["depot_stock_after"] = f"{imp['depot_kits_after']} kits"
            cands.append(entry)
        return {
            "state_revision": m.revision,
            "time_now": fmt_clock(m.sim_now(), base),
            "what_changed": f"The {bridge} is closed. {veh['label']} ({veh['kits']} kits for {sh['label'].title()}, "
                            f"needed by {fmt_clock(sh['deadline_min'], base)}) is stopped before it.",
            "commanders_intent": intents[intent_id]["instruction"],
            "situation_reports": [chips[c]["fact"] for c in chip_ids],
            "candidates": cands,
        }

    def messages(self, facts: dict) -> list[dict]:
        return [{"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": json.dumps(facts, indent=1)}]

    # ── validation ──
    def validate(self, content: str, facts: dict) -> dict:
        """Return the parsed answer or raise ValueError naming what failed."""
        try:
            out = json.loads(content)
        except (json.JSONDecodeError, TypeError):
            raise ValueError("output is not valid JSON")
        if not isinstance(out, dict):
            raise ValueError("output is not a JSON object")
        need = {"state_revision", "assessment", "candidate_id", "recommendation", "reason", "tradeoff"}
        if set(out) != need:
            raise ValueError(f"fields {sorted(out)} != {sorted(need)}")
        if not all(isinstance(out[k], str) and out[k].strip() for k in need - {"state_revision", "assessment"}):
            raise ValueError("an explanation field is empty or not text")
        if out["state_revision"] != facts["state_revision"]:
            raise ValueError(f"stale: answered revision {out['state_revision']}, asked {facts['state_revision']}")
        ids = [c["id"] for c in facts["candidates"]]
        if out["candidate_id"] not in ids:
            raise ValueError(f"unknown candidate {out['candidate_id']!r}")
        # The model's own per-candidate judgment must cover every candidate
        # once, and its pick must be one it judged acceptable (when any was).
        # This checks consistency, not the answer: the model still decides what
        # the plain-language intent and reports rule out.
        a = out["assessment"]
        if not isinstance(a, list) or not all(isinstance(x, dict) and isinstance(x.get("acceptable"), bool)
                                              and isinstance(x.get("violates"), str) for x in a):
            raise ValueError("assessment is malformed")
        if sorted(x.get("candidate_id") for x in a) != sorted(ids):
            raise ValueError("assessment does not cover each candidate exactly once")
        ok = {x["candidate_id"] for x in a if x["acceptable"]}
        if ok and out["candidate_id"] not in ok:
            raise ValueError(f"inconsistent: chose {out['candidate_id']!r}, which its own assessment marked unacceptable")
        prose = " ".join(out[k] for k in ("recommendation", "reason", "tradeoff"))
        words = len(prose.split())
        if words > MAX_WORDS:
            raise ValueError(f"too long: {words} words (limit {MAX_WORDS})")
        given = numbers_in(json.dumps(facts))
        invented = numbers_in(prose) - given
        if invented:
            raise ValueError(f"unsupported number(s) in prose: {sorted(invented)}")
        return out

    # ── fallback ──
    @staticmethod
    def fallback_pick(m: Mission, intent_id: str) -> str:
        """Rule-based and labelled as such: on-time intent → the earliest North
        arrival; preserve intent → a plan that keeps the reserve, if one exists."""
        cands = list(m.candidates.values())
        if intent_id == "preserve":
            keep = [c for c in cands if c["impacts"]["reserve_after"] == "available"]
            if keep:
                return keep[0]["id"]
        return min(cands, key=lambda c: c["impacts"]["north_eta"])["id"]

    def _fallback(self, m: Mission, facts: dict, intent_id: str, chips: list[str], why: str,
                  notice: str, latency_ms: int | None) -> dict:
        cid = self.fallback_pick(m, intent_id)
        c = m.candidates[cid]
        imp = c["impacts"]
        cost = ("No reserve truck remains available." if imp["reserve_after"] == "committed"
                else f"North arrives {fmt_delivery(imp['north_eta'], imp['north_late_min'], m.sc['clock_base']).split(', ')[1]}.")
        return {"revision": facts["state_revision"], "intent": intent_id, "chips": chips,
                "source": "fallback", "candidate": cid, "recommendation": c["label"] + ".",
                "reason": "Calculated by rule from your intent; situation reports were not weighed.",
                "tradeoff": cost, "validation": why, "notice": notice,
                "latency_ms": latency_ms, "model": self.model}

    # ── the call ──
    async def recommend(self, m: Mission, intent_id: str, chip_ids: list[str]) -> dict:
        chips = sorted(set(chip_ids))
        facts = self.facts(m, intent_id, chips)
        rev = facts["state_revision"]
        key = (rev, intent_id, tuple(chips))
        if key in self.cache:
            return self.cache[key] | {"cached": True}
        msgs = self.messages(facts)
        body = {"model": self.model, "messages": msgs, "stream": False, "think": False,
                "format": response_schema([c["id"] for c in facts["candidates"]]),
                "keep_alive": KEEP_ALIVE,
                "options": {"temperature": 0, "num_batch": NUM_BATCH, "num_predict": 200}}
        record = {"at": time.time(), "revision": rev, "intent": intent_id, "chips": chips,
                  "request": {"url": f"{self.url}/api/chat", "model": self.model, "messages": msgs,
                              "format": body["format"], "options": body["options"]}}
        t0 = time.monotonic()
        raw = None
        try:
            r = await self.client.post(f"{self.url}/api/chat", json=body)
            latency_ms = round((time.monotonic() - t0) * 1000)
            if r.status_code != 200:
                raise RuntimeError(f"Ollama HTTP {r.status_code}: {r.text[:200]}")
            raw = r.json()
            if self.ledger is not None:
                self.ledger.record(raw, wall_s=latency_ms / 1000)
            content = (raw.get("message") or {}).get("content", "")
            record["response"] = {"content": content,
                                  **{k: raw.get(k) for k in ("total_duration", "load_duration", "prompt_eval_count",
                                                             "eval_count", "eval_duration")}}
            try:
                out = self.validate(content, facts)
            except ValueError as e:
                result = self._fallback(m, facts, intent_id, chips, f"rejected: {e}",
                                        "Local AI response failed validation. Calculated options remain available.",
                                        latency_ms)
            else:
                result = {"revision": rev, "intent": intent_id, "chips": chips, "source": "model",
                          "candidate": out["candidate_id"], "recommendation": out["recommendation"].strip(),
                          "reason": out["reason"].strip(), "tradeoff": out["tradeoff"].strip(),
                          "validation": "ok", "notice": None, "latency_ms": latency_ms, "model": self.model}
        except httpx.TimeoutException:
            latency_ms = round((time.monotonic() - t0) * 1000)
            result = self._fallback(m, facts, intent_id, chips, f"timeout after {self.timeout_s:g} s",
                                    "Local AI unavailable. Calculated options remain available.", latency_ms)
        except (httpx.HTTPError, RuntimeError, ValueError) as e:
            latency_ms = round((time.monotonic() - t0) * 1000)
            result = self._fallback(m, facts, intent_id, chips, f"unavailable: {e}",
                                    "Local AI unavailable. Calculated options remain available.", latency_ms)
        record["result"] = result
        self.last = record
        # Reset (or any mutation) during inference: the answer describes a
        # mission that no longer exists. Discard it rather than show it.
        if m.revision != rev:
            raise StaleRevision(f"mission moved to revision {m.revision} during inference")
        if result["source"] == "model":
            self.cache[key] = result
        return result

    # ── status and warm-up ──
    async def status(self) -> dict:
        """registered / loaded, straight from Ollama. Never raises."""
        try:
            tags = (await self.client.get(f"{self.url}/api/tags", timeout=3.0)).json()
            names = {x.get("name") for x in tags.get("models", [])}
            registered = self.model in names or f"{self.model}:latest" in names
            ps = (await self.client.get(f"{self.url}/api/ps", timeout=3.0)).json()
            loaded = any(x.get("name") in (self.model, f"{self.model}:latest") for x in ps.get("models", []))
            state = "ready" if loaded else ("cold" if registered else "missing")
            return {"state": state, "model": self.model, "endpoint": self.url, "registered": registered,
                    "loaded": loaded}
        except Exception as e:  # noqa: BLE001
            return {"state": "unreachable", "model": self.model, "endpoint": self.url, "error": str(e)}

    async def warm(self) -> None:
        """Load the model so the first visitor is not the cold call."""
        try:
            await self.client.post(f"{self.url}/api/chat", timeout=180.0, json={
                "model": self.model, "messages": [{"role": "user", "content": "ok"}], "stream": False,
                "think": False, "keep_alive": KEEP_ALIVE, "options": {"num_predict": 1, "num_batch": NUM_BATCH}})
        except Exception:  # noqa: BLE001 -- status() reports it
            pass
