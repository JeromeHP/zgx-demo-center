"""The triage agent: classify, prioritise, de-duplicate and route each request.

One structured-output call per batch of up to BATCH requests (measured on
this box: 6 requests in 6.9 s, 1.1 s each, vs 1.6 s for one alone). Thinking
off, temperature 0, a JSON Schema in `format` with every list capped
(PII's lesson, pii-demo-containerized-docker/backend/agent/tools.py:29-33:
an uncapped list at temperature 0 can repeat until the context runs out).

What the model sees per request is what a call-taker had: the description,
the address, the council district, the hazard cues the playbook already
found, and up to 3 nearby open requests. It never sees the request id (the
SR-XXXX prefix encodes the filed type) and, for BLIND requests, never the
type the city filed -- that is the label its answer is scored against.

The system prompt is the same for every call under one playbook version (the
city's own type catalogue, defined, plus the rubric), so Ollama can reuse it.

After the call, deterministic gates decide what a person must see:
  P1, the agent disagreeing with the filed type, low confidence, a sensitive
  type, a possible duplicate the rules could not settle, the agent wanting
  review, or the agent going below a hazard-cue floor  -> Review
  everything else                                     -> auto-routed
Requests with no usable description, info calls, and everything while the
model is down are triaged by the rules alone, and say so.
"""

from __future__ import annotations

import datetime as dt
import json
import logging
import re

from backend.agent import rules
from backend.agent.dedupe import certain_duplicate
from backend.agent.session import Session
from backend.agent.world import WorkItem
from backend.dispatch.model import PRIORITY_RANK
from backend.llm import LLMError
from backend.playbooks import PinnedPlaybooks

logger = logging.getLogger("louisville-311.triage")

BATCH = 6
DESC_CHARS = 400
CANDIDATES = 3
HAZARDS = ("injury_risk", "traffic_safety", "water_main", "flooding", "ice", "electrical", "gas", "sewage",
           "fire", "animal_bite", "vulnerable_person", "blocked_access", "public_health")
OPTIONS = {"temperature": 0, "num_predict": 1400}


# -- prompt ------------------------------------------------------------------------------

def system_prompt(pins: PinnedPlaybooks) -> str:
    rubric = "\n".join(f"  {k}: {v}" for k, v in pins.rubric.items())
    return f"""You are the triage desk for Louisville Metro 311. For each request below decide, from its
description and place only:

- type: which of the city's request types it is. Use the definitions -- they say how the CITY files
  things (a dead tree on private land is Exterior, not Trees; an interstate pothole is KYTC).
- type_conf: high | medium | low.  alt_type: the next most likely type, or "none".
- priority, by this rubric:
{rubric}
  The playbook floor shown with each request comes from hazard phrases already found in its text;
  you may raise it, and you need a reason to go below it.
- priority_reason: one short sentence a dispatcher would accept.
- hazards: up to 3 from the allowed list, or none.
- duplicate_of: if a nearby open request (N..) clearly describes the SAME problem at the SAME place,
  its label; otherwise "none". Same street is not enough.
- needs_review: true if the type is unclear, a person may be in danger, or the text suggests the work
  belongs to a partner agency or a different department than usual.

Request types (the city's definitions):
{pins.catalog_lines()}

Write every reason in plain English. Reply with JSON only, one entry per request, e.g.
{{"items": [{{"ref": "R1", "type": "Illegal Dumping", "type_conf": "high", "alt_type": "Litter Issue",
  "priority": "P3", "priority_reason": "Furniture dumped in an alley; no immediate hazard.",
  "hazards": [], "duplicate_of": "none", "needs_review": false, "review_reason": ""}}]}}"""


def schema(n: int, n_candidates: int, types: list[str]) -> dict:
    refs = [f"R{i + 1}" for i in range(n)]
    dups = [f"N{i + 1}" for i in range(n_candidates)] + ["none"]
    return {
        "type": "object", "required": ["items"], "additionalProperties": False,
        "properties": {"items": {"type": "array", "minItems": n, "maxItems": n, "items": {
            "type": "object", "additionalProperties": False,
            "required": ["ref", "type", "type_conf", "alt_type", "priority", "priority_reason", "hazards",
                         "duplicate_of", "needs_review", "review_reason"],
            "properties": {
                "ref": {"type": "string", "enum": refs},
                "type": {"type": "string", "enum": types},
                "type_conf": {"type": "string", "enum": ["high", "medium", "low"]},
                "alt_type": {"type": "string", "enum": types + ["none"]},
                "priority": {"type": "string", "enum": ["P1", "P2", "P3", "P4"]},
                "priority_reason": {"type": "string", "maxLength": 160},
                "hazards": {"type": "array", "maxItems": 3, "items": {"type": "string", "enum": list(HAZARDS)}},
                "duplicate_of": {"type": "string", "enum": dups},
                "needs_review": {"type": "boolean"},
                "review_reason": {"type": "string", "maxLength": 120},
            }}}}}


def _clip(s: str | None, n: int) -> str:
    s = (s or "").replace("\n", " ").strip()
    return s if len(s) <= n else s[: n - 1] + "…"


def user_message(entries: list[dict]) -> str:
    """entries: {label, item, floor, cands: [(label, other, metres, days)]}. No rids, no filed type
    for blind requests."""
    lines = []
    for e in entries:
        it: WorkItem = e["item"]
        place = f"district {it.district}" if it.district else "district unknown"
        addr = f" | at {it.address}" if it.address else ""
        filed = "" if it.blind or not it.svc_filed else f" | filed as: {it.svc_filed}"
        near = "; ".join(f'{lab} {m} m away, {d} day(s) earlier, {o.svc or o.svc_filed}: "{_clip(o.desc, 90)}"'
                         for lab, o, m, d in e["cands"]) or "none"
        lines.append(f'{e["label"]} | {place}{addr}{filed} | playbook floor: {e["floor"]} | '
                     f'"{_clip(it.desc, DESC_CHARS)}" | nearby open: {near}')
    return "\n".join(lines)


# -- verdicts ----------------------------------------------------------------------------

def rules_verdict(item: WorkItem, pins: PinnedPlaybooks, why: str) -> dict:
    pb = pins.get(item.svc_filed)
    pri, cues = rules.floor(item.desc, pb, pins)
    return {"type": item.svc_filed, "type_conf": "filed", "alt_type": "none", "priority": pri,
            "priority_reason": (f"Playbook default {pb.default_priority}" if pb else "No playbook")
            + (f", raised by: {', '.join(cues)}" if cues else "") + ".",
            "hazards": [], "duplicate_of": "none", "needs_review": False, "review_reason": "", "by": "rules",
            "why_rules": why}


_LABEL = re.compile(r"\b(?:N|R)\d{1,2}\b")


def _relabel(text: str, cands: dict[str, WorkItem]) -> str:
    """The prompt's labels (N1 = a nearby request, R1 = this one) mean nothing
    on screen: swap them for the work-item refs a dispatcher can click."""
    if not text:
        return text
    return _LABEL.sub(lambda m: cands[m.group(0)].ref if m.group(0) in cands
                      else "this request" if m.group(0).startswith("R") else "a nearby request", text)


def apply_verdict(session: Session, item: WorkItem, v: dict, cands: dict[str, WorkItem]) -> None:
    """Set the item's triage fields and decide auto-route vs review."""
    pins = session.pins
    v = {**v, "priority_reason": _relabel(v.get("priority_reason", ""), cands),
         "review_reason": _relabel(v.get("review_reason", ""), cands)}
    item.triage = {k: v.get(k) for k in ("type", "type_conf", "alt_type", "priority", "priority_reason",
                                          "hazards", "duplicate_of", "needs_review", "review_reason", "by",
                                          "why_rules")}
    item.by = v.get("by", "llm")
    suggested = v["type"]
    # Until a person agrees, a request keeps the type the city filed it under.
    retyped = bool(item.svc_filed) and suggested != item.svc_filed
    svc = item.svc_filed if retyped else suggested
    pb = pins.get(suggested) or pins.get(item.svc_filed)
    floor, cues = rules.floor(item.desc, pb, pins)
    item.floor, item.cues = floor, cues
    item.hazards = list(v.get("hazards") or [])
    reasons: list[str] = []

    notes: list[str] = []
    pri = v["priority"]
    if PRIORITY_RANK[pri] > PRIORITY_RANK[floor]:
        if floor == "P1" and cues:  # the agent went below a P1 hazard phrase: a person decides
            reasons.append(f"agent said {pri}, below the P1 floor set by: {', '.join(cues)}")
        else:
            notes.append(f"raised from {pri} to the playbook's {floor}" + (f" (cue: {', '.join(cues)})" if cues else ""))
        pri = floor
    item.priority = pri
    item.reason = v.get("priority_reason", "")

    if retyped:
        # Review only when the disagreement changes who does the work. Trash vs
        # Solid Waste Violation is the same inspector either way; Streets vs
        # KYTC is a different agency. And when the agent itself has the filed
        # type as its runner-up and is not sure, the city's call stands.
        spb, fpb = pins.get(suggested), pins.get(item.svc_filed)
        same_work = bool(spb and fpb and spb.program == fpb.program and spb.mode == fpb.mode)
        runner_up = v.get("alt_type") == item.svc_filed and v.get("type_conf") != "high"
        if same_work or runner_up:
            notes.append(f"agent reads it as {suggested}; kept as filed ({item.svc_filed}): "
                         + ("same crew either way" if same_work else "the filed type is its second choice"))
        else:
            reasons.append(f"agent reads it as {suggested}; filed as {item.svc_filed}")
    if v.get("type_conf") == "low":
        reasons.append("low confidence in the type")
    if pri == "P1":
        reasons.append("P1: confirm before dispatch")
    if pb and pb.review_always:
        reasons.append(f"{pb.service} is always reviewed")
    if v.get("needs_review"):
        reasons.append(v.get("review_reason") or "agent asked for review")

    item.duplicate_of = None
    dup = v.get("duplicate_of")
    if dup and dup != "none" and dup in cands:
        other = cands[dup]
        item.duplicate_of = other.ref
        window = (pb.dedupe["window_days"] if pb else 30)
        if not certain_duplicate(item, other, svc, window):
            reasons.append(f"possible duplicate of {other.ref}")

    item.svc = svc
    _route(session, item)
    item.review_reasons = reasons
    item.triage["notes"] = notes
    if reasons:
        item.state = "review"
    elif item.duplicate_of:
        item.state = "duplicate"
    elif item.mode == "info":
        item.state = "info"
    else:
        item.state = "routed"


def _route(session: Session, item: WorkItem) -> None:
    pb = session.pins.get(item.svc)
    if not pb:
        item.program = item.mode = item.owner = None
        item.due = None
        return
    item.program, item.mode, item.owner = pb.program, pb.mode, (pb.owner[0] if pb.owner else None)
    item.due = item.requested + dt.timedelta(days=pb.sla(item.priority or pb.default_priority))


# -- one batch ---------------------------------------------------------------------------

def _candidates(session: Session, item: WorkItem) -> list[tuple[WorkItem, int, int]]:
    pb = session.pins.get(item.svc_filed)
    radius = pb.dedupe["radius_m"] if pb else 150
    window = pb.dedupe["window_days"] if pb else 30
    # Blind: any type (filtering by the filed type would tell the model the answer).
    return session.index.candidates(item, radius_m=radius, window_days=window,
                                    same_type=None if item.blind else item.svc_filed, limit=CANDIDATES)


async def triage_batch(session: Session, items: list[WorkItem], chat) -> dict:
    """Triage `items` (all blind or with usable text) in one model call.
    Returns batch stats. Any item the model did not answer cleanly falls back
    to the rules, and says so."""
    pins = session.pins
    entries, label_of = [], {}
    n_cand = 0
    for k, it in enumerate(items):
        cands = []
        for o, m, d in _candidates(session, it):
            n_cand += 1
            cands.append((f"N{n_cand}", o, m, d))
        floor_pb = None if it.blind else pins.get(it.svc_filed)
        floor = rules.floor(it.desc, floor_pb, pins)[0] if floor_pb else _type_agnostic_floor(it, pins)
        entries.append({"label": f"R{k + 1}", "item": it, "floor": floor, "cands": cands})
        label_of[f"R{k + 1}"] = (it, {lab: o for lab, o, _, _ in cands})
    types = list(pins.types)
    messages = [{"role": "system", "content": system_prompt(pins)},
                {"role": "user", "content": user_message(entries)}]
    res = await chat(messages, format=schema(len(items), n_cand, types), think=False, options=OPTIONS)
    try:
        answers = res.json().get("items") or []
    except LLMError as e:
        logger.warning("triage batch unparseable: %s", e)
        answers = []
    seen = set()
    for a in answers:
        ref = a.get("ref")
        if ref in label_of and ref not in seen and a.get("type") in pins.types:
            seen.add(ref)
            it, cands = label_of[ref]
            apply_verdict(session, it, {**a, "by": "llm"}, cands)
    for ref, (it, cands) in label_of.items():
        if ref not in seen:
            apply_verdict(session, it, rules_verdict(it, pins, "the model's answer for this request was unusable"), {})
    return {"n": len(items), "answered": len(seen), "seconds": round(res.elapsed, 2),
            "prompt_tokens": res.usage.get("prompt_eval_count"), "output_tokens": res.usage.get("eval_count")}


def _type_agnostic_floor(item: WorkItem, pins: PinnedPlaybooks) -> str:
    """For a blind request: the floor from the GLOBAL cues only (P3 if none) --
    the type's own cues would reveal which type was filed."""
    cues = rules.matched_cues(item.desc, None, pins)
    return "P1" if cues.get("P1") else "P2" if cues.get("P2") else "P3"


def triage_by_rules(session: Session, item: WorkItem, why: str) -> None:
    cands = {}
    pb = session.pins.get(item.svc_filed)
    if not item.blind:
        for o, _m, _d in _candidates(session, item):
            if certain_duplicate(item, o, item.svc_filed, pb.dedupe["window_days"] if pb else 30):
                cands = {"N1": o}
                break
    v = rules_verdict(item, session.pins, why)
    if cands:
        v["duplicate_of"] = "N1"
    apply_verdict(session, item, v, cands)


# -- review ------------------------------------------------------------------------------

ACTIONS = ("accept", "keep_filed", "set")


def resolve_review(session: Session, item: WorkItem, decision: dict, *, by: str) -> None:
    """A person's (or the hands-free countdown's) decision on a review item."""
    action = decision.get("action", "accept")
    if action not in ACTIONS:
        raise ValueError(f"action must be one of {ACTIONS}")
    pins = session.pins
    suggested = (item.triage or {}).get("type") or item.svc_filed
    if action == "accept":
        svc = suggested
    elif action == "keep_filed":
        svc = item.svc_filed or suggested
    else:
        svc = decision.get("type") or item.svc
        if svc not in pins.types:
            raise ValueError(f"unknown type {svc!r}")
    item.svc = svc
    pb = pins.get(svc)
    floor, cues = rules.floor(item.desc, pb, pins)
    pri = decision.get("priority") or item.priority or floor
    if pri not in PRIORITY_RANK:
        raise ValueError("priority must be P1..P4")
    # A person may go below the floor (they own the call); hands-free may not.
    if by != "supervisor" and PRIORITY_RANK[pri] > PRIORITY_RANK[floor]:
        pri = floor
    item.priority, item.floor, item.cues = pri, floor, cues
    # "confirm" merges into the earlier request; "reject" drops the link; no
    # answer (and every hands-free decision) keeps the link visible but the
    # work live -- hands-free never merges.
    dup = decision.get("duplicate") if by == "supervisor" else None
    if dup == "reject":
        item.duplicate_of = None
    _route(session, item)
    item.by = "human" if by == "supervisor" else item.by
    item.review_reasons = []
    if item.duplicate_of and dup == "confirm":
        item.state = "duplicate"
    elif item.mode == "info":
        item.state = "info"
    else:
        item.state = "routed"


def hands_free_decision(item: WorkItem, pins: PinnedPlaybooks) -> dict | None:
    """What the countdown does when nobody clicks. None = it must wait for a
    person (outreach, review_always types). Fail-safe defaults: keep the
    city's filed type when the agent disagrees, keep P1, never merge."""
    pb = pins.get((item.triage or {}).get("type")) or pins.get(item.svc_filed)
    filed_pb = pins.get(item.svc_filed)
    if (pb and pb.review_always) or (filed_pb and filed_pb.review_always) or (pb and pb.mode == "outreach"):
        return None
    agrees = not item.blind or (item.triage or {}).get("type") == item.svc_filed
    return {"action": "accept" if agrees else "keep_filed", "priority": item.priority}


def verdict_json(item: WorkItem) -> str:
    return json.dumps(item.triage or {}, default=str)
