"""The program planner agent: turns a program's backlog into tomorrow's plan.

The PII agent loop (pii-demo-containerized-docker/backend/agent/orchestrator.py:
161-233), pointed at scheduling. A solver drafts the routes before the agent
starts; the agent works through tools on the exceptions only -- sweeps,
deferrals with reasons, locks, overtime, escalations -- then compares its plan
with first-come-first-served and briefs each crew. `submit_plan` is gated
(PlanRun.missing), and every tool result carries `remaining`, so a step
cannot be skipped (PII's finding: without it the agent ran steps out of order).

Guardrails kept from PII and Grant Machine: MAX_TURNS, three identical calls
refused, one nudge for a turn with no tool call, tool results capped, tool
arguments validated against their schema (errors returned as data), and a
fixed pipeline that finishes the plan -- visibly labelled -- if the model is
down or the loop ends without an accepted submit.
"""

from __future__ import annotations

import datetime as dt
import json
import logging
import os
import re
import time
from collections import Counter

import jsonschema

from backend.agent.plan import PlanRun
from backend.agent.session import Session
from backend.llm import LLMError, ModelOutputError

logger = logging.getLogger("louisville-311.planner")

MAX_TURNS = int(os.environ.get("PLANNER_MAX_TURNS", "16"))
THINK = os.environ.get("PLANNER_THINK", "0") == "1"
TOOL_RESULT_CHARS = 4000
SAMPLING = {"temperature": 0.6, "top_p": 0.95, "top_k": 20, "num_predict": 3000}
# A rule `type` that means "every type". Seen live: {"type": "all", "priority": "P1"}
# was taken literally, matched nothing, and the agent spent 14 turns escalating
# P1s eight at a time instead.
ANY_TYPE = {"", "all", "any", "*", "every", "everything", "all types", "any type", "all requests"}
DEFAULT_ESCALATE_TO = "duty supervisor"
BRIEF_OPTIONS = {"temperature": 0.3, "num_predict": 1800}


def _fn(name, description, properties, required=()):
    return {"type": "function", "function": {"name": name, "description": description, "parameters": {
        "type": "object", "properties": properties, "required": list(required), "additionalProperties": False}}}


REF = {"type": "string", "maxLength": 40}
REASON = {"type": "string", "minLength": 3, "maxLength": 200}
PRI = {"type": "string", "enum": ["P1", "P2", "P3", "P4"]}

TOOLS = [
    _fn("program_brief", "The program's backlog, crews and the current draft plan's numbers.", {}),
    _fn("list_candidates", "List open work, highest priority and soonest due first.", {
        "priority": PRI, "type": {"type": "string", "maxLength": 60},
        "unassigned_only": {"type": "boolean"}, "limit": {"type": "integer", "minimum": 1, "maximum": 30}}),
    _fn("cluster_hotspots", "Hotspots: 3+ reports of a sweep type within ~200 m. Shows which are swept.", {}),
    _fn("adjust", "Change the plan. Every field is optional; give reasons. Re-solve afterwards.", {
        "sweep": {"type": "array", "maxItems": 40, "items": REF},
        "unsweep": {"type": "array", "maxItems": 40, "items": REF},
        "defer": {"type": "array", "maxItems": 30, "items": {"type": "object", "additionalProperties": False,
                  "required": ["ref", "reason"], "properties": {"ref": REF, "reason": REASON}}},
        "defer_rule": {"type": "array", "maxItems": 10, "items": {"type": "object", "additionalProperties": False,
                       "required": ["reason"], "properties": {"type": {"type": "string", "maxLength": 60},
                                                             "priority": PRI, "reason": REASON}}},
        "lock": {"type": "array", "maxItems": 10, "items": {"type": "object", "additionalProperties": False,
                 "required": ["ref", "crew"], "properties": {"ref": REF, "crew": REF}}},
        "escalate_rule": {"type": "array", "maxItems": 10, "items": {"type": "object", "additionalProperties": False,
                          "required": ["reason"], "properties": {"type": {"type": "string", "maxLength": 60},
                                                                      "priority": PRI, "to": {"type": "string", "maxLength": 80},
                                                                      "reason": REASON}}},
        "escalate": {"type": "array", "maxItems": 10, "items": {"type": "object", "additionalProperties": False,
                     "required": ["ref", "to", "reason"], "properties": {"ref": REF, "to": {"type": "string", "maxLength": 80},
                                                                         "reason": REASON}}},
        "overtime": {"type": "array", "maxItems": 10, "items": {"type": "object", "additionalProperties": False,
                     "required": ["crew", "minutes", "reason"], "properties": {"crew": REF, "minutes": {
                         "type": "integer", "minimum": 0, "maximum": 120}, "reason": REASON}}},
    }),
    _fn("solve", "Route the crews for the plan as it stands (OR-Tools, up to 5 s).", {
        "time_limit_s": {"type": "number"}}),
    _fn("compare_baseline", "Compare the solved plan with first-come-first-served on the same crews.", {}),
    _fn("write_briefing", "Write each crew's briefing for the solved plan.", {"focus": {"type": "string", "maxLength": 200}}),
    _fn("submit_plan", "Submit the plan for the supervisor's approval. Refused until everything is done.", {
        "summary": {"type": "string", "minLength": 20, "maxLength": 600}}, ["summary"]),
]
SCHEMAS = {t["function"]["name"]: t["function"]["parameters"] for t in TOOLS}


def system_prompt(plan: PlanRun, crews_label: str, program_name: str) -> str:
    lines = []
    for pb in plan.pins.types.values():
        if pb.program == plan.program:
            sla = "/".join(str(pb.sla_days[p]) for p in ("P1", "P2", "P3", "P4"))
            fu = f", follow-up visit after {pb.follow_up_days} d" if pb.follow_up_days else ""
            lines.append(f"- {pb.service}: {pb.mode}{fu}; {pb.service_min} min on site; SLA days P1/P2/P3/P4 {sla}")
    cap = plan.crews[0].capacity_min if plan.crews else 0
    return f"""You are the planning agent for {program_name}, Louisville Metro 311. You plan the work for
{plan.plan_date.isoformat()} ({plan.plan_date.strftime('%A')}). The requests are real; the crews are SIMULATED:
{len(plan.crews)} {crews_label}s, {cap} minutes of work and travel each.

How each request type in this program is handled (the playbook, version {plan.pins.version}):
{chr(10).join(lines)}

A solver has drafted the routes. Your job is the exceptions:
1. Read the brief below. For sweep types, look at cluster_hotspots and choose which to sweep (a sweep
   sends one crew to several nearby reports at once).
2. Every P1 must be on a route today: lock it to a crew, add overtime (max 120 min, with a reason), or
   escalate it with a reason. Overtime and locks only help a few: when more P1s are off the routes than
   that, use escalate_rule {{"priority": "P1", "reason": ...}} -- it hands every P1 left off the routes to a
   supervisor, now and after any later solve. Locking P1s to full crews does not make them fit.
3. Due or overdue work that cannot fit today needs a reason: defer it or escalate it. A defer_rule with only
   a reason covers EVERY due job left off the routes; add type/priority only to give some a different reason.
   In a rule, `type` is one of the types above (or left out for every type) and the priority goes in
   `priority` -- never "Streets P2" in `type`. Each rule tells you how many jobs it covers; 0 means it
   matched nothing.
4. compare_baseline, then write_briefing, then submit_plan with two plain sentences for the supervisor:
   what the plan does and what it leaves for later. Rules do not change the routes, so they need no new
   solve; sweeps, deferrals of single jobs, locks, escalations of single jobs and overtime do.
submit_plan is refused until all of this is done; every tool result lists what is still `remaining`.
A job is left off the routes for one reason only: the crews' shifts are full. Say exactly that in
reasons; never invent another cause (location, access, materials) -- you have no such information.
The brief already counts the P1s not on a route and the due work that needs a reason -- you do not need
to search for them -- and gives `suggested_first_adjust`: arguments for ONE adjust call that would make
the drafted plan complete. Use it as it is, change it, or do better (overtime or a lock for one or two
P1s, different sweeps, a different reason for some types). A good first turn is that adjust call (plus
solve only if you changed the routes), then write_briefing and submit_plan -- several tools may be called
in one turn. Write in plain English.
{('Supervisor note on the previous version: ' + plan.note) if plan.note else ''}"""


class Planner:
    def __init__(self, session: Session, plan: PlanRun, chat, *, crews_label: str, program_name: str):
        self.s, self.p, self.chat = session, plan, chat
        self.crews_label, self.program_name = crews_label, program_name

    # -- timeline -----------------------------------------------------------------------

    def step(self, kind: str, title: str, **extra) -> tuple[str, float]:
        self.p.steps += 1
        sid = f"{self.p.id}-{self.p.steps}"
        self.s.events.emit("step_started", pid=self.p.id, sid=sid, kind=kind, title=title, **extra)
        return sid, time.monotonic()

    def done(self, sid: str, t0: float, status: str, summary: str, **extra):
        self.s.events.emit("step_finished", pid=self.p.id, sid=sid, status=status, summary=summary,
                           elapsed_s=round(time.monotonic() - t0, 2), **extra)

    async def run_tool(self, name: str, args: dict, *, by: str) -> dict:
        sid, t0 = self.step("tool", name, tool=name, args=_brief(args), by=by)
        result = await self.call(name, args)
        ok = "error" not in result and not (name == "submit_plan" and not result.get("accepted"))
        self.done(sid, t0, "done" if ok else "warn", tool_summary(name, result))
        return result

    # -- tools ------------------------------------------------------------------------------

    async def call(self, name: str, args: dict) -> dict:
        schema = SCHEMAS.get(name)
        if schema is None:
            return {"error": "unknown_tool", "detail": f"no tool named {name}"}
        try:
            jsonschema.validate(args, schema)
        except jsonschema.ValidationError as e:
            return {"error": "invalid_arguments", "detail": e.message[:300], "remaining": self.p.missing()}
        try:
            result = await getattr(self, "t_" + name)(**args)
        except LLMError:
            raise
        except Exception as e:  # noqa: BLE001 -- a tool error is data for the agent, not a crash
            logger.exception("tool %s failed", name)
            result = {"error": type(e).__name__, "detail": str(e)[:300]}
        result.setdefault("version", self.p.version)
        if name != "submit_plan":
            result["remaining"] = self.p.missing() if self.p.solution else ["solve"]
        return result

    async def t_program_brief(self) -> dict:
        return brief(self.p, self.crews_label)

    async def t_list_candidates(self, priority=None, type=None, unassigned_only=True, limit=20) -> dict:
        p = self.p
        done = p.solution.assigned_ids() if p.solution else set()
        rows = []
        for j in sorted(p.jobs.values(), key=lambda j: (j.priority, j.due or dt.date.max)):
            if priority and j.priority != priority or type and j.type != type:
                continue
            if unassigned_only and j.id in done:
                continue
            first = p.items.get((j.members or (j.id,))[0])
            rows.append({"ref": j.id, "type": j.type, "priority": j.priority, "due": j.due.isoformat() if j.due else None,
                         "age_days": (p.plan_date - j.requested).days if j.requested else None,
                         "reports": j.weight, "address": first.address if first else None,
                         "what": (first.desc or "")[:90] if first else ""})
            if len(rows) >= limit:
                break
        return {"items": rows, "shown": len(rows)}

    async def t_cluster_hotspots(self) -> dict:
        p = self.p
        hs = []
        for h in p.hotspots[:25]:
            first = p.items.get(h["members"][0])
            hs.append({"id": h["id"], "type": h["type"], "reports": h["n"], "swept": h["id"] in p.swept,
                       "near": first.address if first else None})
        return {"hotspots": hs, "total": len(p.hotspots), "swept": len(p.swept)}

    def _rule(self, r: dict) -> tuple[dict | None, str | None]:
        """A rule as the agent wrote it -> (normalised rule, None) or (None, error).
        Lenient where the meaning is plain ("all" = every type; "Streets P2" =
        type Streets, priority P2; any case), strict where it is not: an unknown
        type is an error the agent sees, never a rule that silently matches nothing."""
        out = {k: r[k] for k in ("priority", "reason", "to") if r.get(k)}
        t = re.sub(r"\s+", " ", str(r.get("type") or "")).strip()
        m = re.match(r"^(.*?)[\s,/:-]*\b(P[1-4])$", t, re.I)
        if m and (not out.get("priority") or out["priority"] == m.group(2).upper()):
            t, out["priority"] = m.group(1).strip(), m.group(2).upper()
        if t.lower() in ANY_TYPE:
            return out, None
        types = self.p.program_types()
        hit = next((x for x in types if x.lower() == t.lower()), None)
        if hit is None:
            return None, (f"no type '{r.get('type')}' in this program -- use one of: {', '.join(types)}; or leave "
                          "type out to cover every type. The priority goes in `priority`.")
        out["type"] = hit
        return out, None

    async def t_adjust(self, sweep=(), unsweep=(), defer=(), defer_rule=(), lock=(), escalate=(), escalate_rule=(),
                       overtime=()) -> dict:
        p, applied, errors = self.p, [], []
        changed = False   # rules alone do not change the routes, so they need no new solve
        hs = {h["id"] for h in p.hotspots}
        crews = {c.id for c in p.crews}
        for h in sweep:
            if h in hs:
                p.swept.add(h)
                applied.append(f"sweep {h}")
                changed = True
            else:
                errors.append(f"no hotspot {h}")
        for h in unsweep:
            p.swept.discard(h)
            applied.append(f"unsweep {h}")
            changed = True
        for d in defer:
            if d["ref"] in p.items or d["ref"] in p.jobs:
                for r in (p.jobs[d["ref"]].members if d["ref"] in p.jobs and p.jobs[d["ref"]].members else (d["ref"],)):
                    p.deferred[r] = d["reason"]
                applied.append(f"defer {d['ref']}")
                changed = True
            else:
                errors.append(f"no request {d['ref']}")
        for r in defer_rule:
            rule, err = self._rule(r)
            if err:
                errors.append("defer_rule: " + err)
                continue
            p.defer_rules.append(rule)
            applied.append(f"defer rule {rule.get('type', 'any type')}/{rule.get('priority', 'any priority')}: "
                           f"covers {p.covered(rule, 'defer')} due job(s) left off the routes")
        for lk in lock:
            if lk["crew"] not in crews:
                errors.append(f"no crew {lk['crew']} (crews: {', '.join(sorted(crews))})")
            elif lk["ref"] not in p.jobs:
                errors.append(f"{lk['ref']} is not a stop in this plan")
            else:
                p.locks[lk["ref"]] = lk["crew"]
                applied.append(f"lock {lk['ref']} to {lk['crew']}")
                changed = True
        for e in escalate:
            if e["ref"] in p.items or e["ref"] in p.jobs:
                for r in (p.jobs[e["ref"]].members if e["ref"] in p.jobs and p.jobs[e["ref"]].members else (e["ref"],)):
                    p.escalated[r] = {"to": e["to"], "reason": e["reason"]}
                applied.append(f"escalate {e['ref']} to {e['to']}")
                changed = True
            else:
                errors.append(f"no request {e['ref']}")
        for r in escalate_rule:
            # Covers every matching job left off the routes, now and after any later
            # solve: the honest way to hand a supervisor 100 P1s that cannot fit today.
            rule, err = self._rule(r)
            if err:
                errors.append("escalate_rule: " + err)
                continue
            if not rule.get("type") and not rule.get("priority"):
                errors.append("escalate_rule: give a priority or a type -- escalating every job left off the routes "
                              "is not a plan; use defer_rule for the rest")
                continue
            rule.setdefault("to", DEFAULT_ESCALATE_TO)
            p.escalate_rules.append(rule)
            applied.append(f"escalate rule {rule.get('type', 'any type')}/{rule.get('priority', 'any priority')} "
                           f"to {rule['to']}: covers {p.covered(rule, 'escalate')} job(s) left off the routes")
        for o in overtime:
            if o["crew"] in crews:
                p.overtime[o["crew"]] = {"minutes": int(o["minutes"]), "reason": o["reason"]}
                applied.append(f"overtime {o['crew']} +{o['minutes']} min")
                changed = True
            else:
                errors.append(f"no crew {o['crew']}")
        if changed:
            p.rebuild()
        elif applied:
            p.refresh_metrics()
        out = {"applied": applied}
        if errors:
            out["errors"] = errors
        return out

    async def t_solve(self, time_limit_s: float = 3.0) -> dict:
        m = self.p.solve(deterministic=False, time_limit_s=min(5.0, max(1.0, float(time_limit_s))))
        self.s.events.emit("plan_draft", pid=self.p.id, summary=self.p.summary())
        unassigned = self.p.unassigned_jobs()
        open_p1 = [j for j in unassigned if j.priority == "P1" and not self.p._escalation_for(j)]
        return {"metrics": m, "unassigned_p1_total": len(open_p1),
                "unassigned_p1": [{"ref": j.id, "type": j.type, "why": "did not fit in the crews' shifts today"}
                                  for j in open_p1][:10],
                "unassigned_due": sum(1 for j in unassigned if j.due and j.due <= self.p.plan_date),
                "crews": [{"crew": c["crew"], "stops": len(c["stops"]), "end": c["end"]} for c in self.p.crew_view()]}

    async def t_compare_baseline(self) -> dict:
        if self.p.solved_v != self.p.version:
            return {"error": "not_solved", "detail": "solve the current version first"}
        return self.p.compare_baseline()

    async def t_write_briefing(self, focus: str = "") -> dict:
        p = self.p
        if p.solved_v != p.version:
            return {"error": "not_solved", "detail": "solve the current version first"}
        p.briefings = await write_briefings(p, self.chat, self.crews_label, focus)
        p.briefing_v = p.version
        return {"crews_briefed": len(p.briefings)}

    async def t_submit_plan(self, summary: str) -> dict:
        need = self.p.missing()
        if need:
            return {"accepted": False, "missing": need}
        self.p.summary_text = summary.strip()
        return {"accepted": True}

    # -- the loop ---------------------------------------------------------------------------

    async def run(self) -> None:
        p, s = self.p, self.s
        p.status = "planning"
        sid, t0 = self.step("system", "Draft with the solver")
        p.solve(deterministic=True)
        p.compare_baseline()
        self.done(sid, t0, "done", draft_line(p))
        s.events.emit("plan_draft", pid=p.id, summary=p.summary())
        finished = False
        try:
            finished = await self.loop()
        except LLMError as e:
            p.fallback = f"model unavailable ({e})"[:200]
        except Exception as e:  # noqa: BLE001
            logger.exception("planner loop failed")
            p.fallback = f"agent loop error: {type(e).__name__}: {e}"[:200]
        if not finished and not p.fallback and p.solution and not p.missing():
            # The agent did every step but ran out of turns before calling
            # submit_plan: the plan is its own, submitted at the limit, and says so.
            m = p.metrics or {}
            p.fallback = "turn limit reached: the plan was complete and was submitted automatically"
            p.summary_text = p.summary_text or (
                f"{m.get('served', 0)} requests on {len(p.crews)} routes, P1 {m.get('p1_served', 0)}/"
                f"{m.get('p1_total', 0)}; {len(p.escalated)} escalated to a supervisor, the rest deferred with reasons.")
            s.events.emit("agent_note", pid=p.id, sid=f"{p.id}-limit", text=p.fallback)
            finished = True
        if not finished:
            await self.fallback(p.fallback or f"agent did not finish within {MAX_TURNS} turns")
        p.status = "awaiting_approval"

    async def loop(self) -> bool:
        p, s = self.p, self.s
        messages = [{"role": "system", "content": system_prompt(p, self.crews_label, self.program_name)},
                    {"role": "user", "content": "Brief:\n" + json.dumps(brief(p, self.crews_label), default=str)}]
        last_call, repeats, idle, malformed = None, 0, 0, 0
        for turn in range(1, MAX_TURNS + 1):
            s.check_cancel()
            sid, t0 = self.step("agent", "Planner reasoning", turn=turn)
            buf: list[str] = []

            async def on_thinking(piece: str, sid=sid):
                buf.append(piece)
                if sum(len(b) for b in buf) >= 120 or "\n" in piece:
                    s.events.emit("thinking", pid=p.id, sid=sid, text="".join(buf))
                    buf.clear()

            try:
                res = await self.chat(messages, tools=TOOLS, think=THINK, stream=True, on_thinking=on_thinking,
                                      options=SAMPLING)
            except ModelOutputError as e:
                # The model's tool call could not be parsed. Say so and try again;
                # two in a row and the fixed pipeline takes over.
                malformed += 1
                self.done(sid, t0, "warn", f"tool call could not be parsed ({str(e)[:120]})")
                if malformed > 1:
                    raise
                messages.append({"role": "user", "content": "Your last tool call could not be parsed. Call ONE "
                                 "tool, with short, valid JSON arguments. Still needed: "
                                 + ("; ".join(p.missing()) or "submit_plan")})
                continue
            malformed = 0
            if buf:
                s.events.emit("thinking", pid=p.id, sid=sid, text="".join(buf))
            names = [tc.name for tc in res.tool_calls]
            self.done(sid, t0, "done", ("→ " + ", ".join(names)) if names else "no tool call",
                      tokens=res.usage.get("eval_count"))
            if res.content.strip():
                s.events.emit("agent_note", pid=p.id, sid=sid, text=res.content.strip()[:600])
            assistant = {"role": "assistant", "content": res.content or ""}
            if res.tool_calls:
                assistant["tool_calls"] = [tc.raw for tc in res.tool_calls]
            messages.append(assistant)
            if not res.tool_calls:
                idle += 1
                if idle > 1:
                    return False
                messages.append({"role": "user", "content": "Call the next tool. Still needed: "
                                 + ("; ".join(p.missing()) or "submit_plan")})
                continue
            idle = 0
            for tc in res.tool_calls:
                s.check_cancel()
                key = (tc.name, json.dumps(tc.arguments, sort_keys=True))
                repeats = repeats + 1 if key == last_call else 1
                last_call = key
                if repeats > 3:
                    result = {"error": "repeated_call", "detail": "same call three times; try something else"}
                elif "__unparsed__" in tc.arguments:
                    result = {"error": "invalid_arguments", "detail": "arguments were not valid JSON"}
                else:
                    result = await self.run_tool(tc.name, tc.arguments, by="agent")
                messages.append({"role": "tool", "tool_name": tc.name,
                                 "content": json.dumps(result, default=str)[:TOOL_RESULT_CHARS]})
                if tc.name == "submit_plan" and result.get("accepted"):
                    return True
        return False

    async def fallback(self, reason: str) -> None:
        """Finish the plan without the agent, in a fixed order, and say so."""
        p, s = self.p, self.s
        p.fallback, p.by = reason, "fixed pipeline"
        had_briefings = p.briefing_v == p.version and bool(p.briefings)
        s.events.emit("fallback", pid=p.id, reason=reason, missing=p.missing() if p.solution else [])
        sid, t0 = self.step("system", "Fixed pipeline", by="fallback")
        agent_work = bool(p.deferred or p.defer_rules or p.escalated or p.escalate_rules or p.locks or p.overtime)
        if p.solved_v != p.version:
            p.solve(deterministic=True)
        if any(j.priority == "P1" and not p._escalation_for(j) for j in p.unassigned_jobs()):
            p.escalate_rules.append({"priority": "P1", "to": DEFAULT_ESCALATE_TO,
                                     "reason": "P1 did not fit today's routes (fixed pipeline)"})
        due = {(j.type, j.priority) for j in p.unassigned_jobs() if j.due and j.due <= p.plan_date
               and not p._rule_for(j) and not p._escalation_for(j)}
        for t, pr in sorted(due):
            p.defer_rules.append({"type": t, "priority": pr, "reason": "did not fit today's routes (fixed pipeline)"})
        changed = False   # rules only: the routes stand
        p.refresh_metrics()
        if p.baseline_v != p.version:
            p.compare_baseline()
        if not (had_briefings and not changed):
            p.briefings = template_briefings(p, self.crews_label)
        p.briefing_v = p.version
        if not p.summary_text:
            m = p.metrics or {}
            who = "The fixed pipeline finished the agent's plan" if agent_work else "Planned by the fixed pipeline"
            p.summary_text = (f"{who} ({reason}). {m.get('served', 0)} requests on {len(p.crews)} routes, "
                              f"P1 {m.get('p1_served', 0)}/{m.get('p1_total', 0)}; {len(p.escalated)} escalated to a "
                              f"supervisor, the rest deferred for capacity.")
        self.done(sid, t0, "done", p.summary_text[:200])


# -- shared helpers -------------------------------------------------------------------------

def brief(p: PlanRun, crews_label: str) -> dict:
    by_type = Counter((j.type, j.priority) for j in p.base_jobs.values())
    types = {}
    for (t, pr), n in by_type.items():
        types.setdefault(t, {})[pr] = n
    due = sum(1 for j in p.base_jobs.values() if j.due and j.due <= p.plan_date)
    un = p.unassigned_jobs()
    open_p1 = [j for j in un if j.priority == "P1" and not p._escalation_for(j)]
    p1_open = [{"ref": j.id, "type": j.type, "reports": j.weight, "why": "did not fit in the crews' shifts today"}
               for j in open_p1][:10]
    need = [j for j in un if j.due and j.due <= p.plan_date and not p._rule_for(j) and not p._escalation_for(j)]
    need_reason = Counter((j.type, j.priority) for j in need)
    return {"plan_date": p.plan_date.isoformat(), "crews": [c.id for c in p.crews], "crew_label": crews_label,
            "simulated_crews": True, "open_requests_located": len(p.base_jobs), "unlocated": len(p.unlocated),
            "appointments_booked_for_later_days": len(p.booked_later), "due_or_overdue": due,
            "by_type_and_priority": types, "hotspots": len(p.hotspots), "hotspots_swept": len(p.swept),
            "draft": p.metrics, "fifo_baseline": p.baseline,
            "p1_not_on_a_route_total": len(open_p1),
            "p1_not_on_a_route": p1_open,
            "due_work_left_off_routes_needing_a_reason": [{"type": t, "priority": pr, "jobs": n}
                                                          for (t, pr), n in need_reason.most_common(12)],
            "suggested_first_adjust": suggested_adjust(p, open_p1, need),
            "remaining": p.missing() if p.solution else ["solve"]}


def suggested_adjust(p: PlanRun, open_p1: list, need: list) -> dict:
    """The adjust arguments that would make the drafted plan pass the gate:
    hand the P1s that do not fit to a supervisor, and give the due work left
    off the one true reason. Computed, not guessed -- the agent may take it,
    change it, or do better (overtime or a lock for one or two P1s)."""
    out: dict = {}
    if open_p1:
        out["escalate_rule"] = [{"priority": "P1", "to": DEFAULT_ESCALATE_TO,
                                 "reason": "P1 that did not fit in the crews' shifts today"}]
    if any(j.priority != "P1" for j in need):
        out["defer_rule"] = [{"reason": "did not fit in the crews' shifts today; stays in line by priority and age"}]
    return out


def draft_line(p: PlanRun) -> str:
    m = p.metrics or {}
    return (f"{m.get('served', 0)} of {m.get('requests', 0)} requests on {len(p.crews)} SIMULATED crews; "
            f"P1 {m.get('p1_served', 0)}/{m.get('p1_total', 0)}, due {m.get('due_served', 0)}/{m.get('due_total', 0)}, "
            f"{m.get('travel_min', 0)} min driving ({m.get('solver', '')})")


def template_briefings(p: PlanRun, crews_label: str) -> dict[str, str]:
    out = {}
    for c in p.crew_view():
        if not c["stops"]:
            out[c["crew"]] = f"{c['label']}: no stops planned; available for P1 call-outs from {c['depot']['name']}."
            continue
        kinds = Counter(s["type"] for s in c["stops"])
        first = c["stops"][0]
        p1 = sum(1 for s in c["stops"] if s["priority"] == "P1")
        sweeps = sum(1 for s in c["stops"] if s["sweep"])
        out[c["crew"]] = (f"{c['label']}: {len(c['stops'])} stops ({', '.join(f'{n} {k}' for k, n in kinds.most_common(3))})"
                          + (f", {p1} P1 first" if p1 else "") + (f", {sweeps} hotspot sweep(s)" if sweeps else "")
                          + f". First stop {first['arrive']} at {first['address'] or 'the marked point'}; back at "
                          f"{c['depot']['name']} by {c['end']}.")
    return out


async def write_briefings(p: PlanRun, chat, crews_label: str, focus: str = "") -> dict[str, str]:
    """One model call for every crew's briefing, from the route data only --
    never the residents' descriptions (privacy; and the briefing should say
    what to do, not repeat the complaint)."""
    crews = p.crew_view()
    if not crews:
        return {}
    data = [{"crew": c["crew"], "label": c["label"], "depot": c["depot"]["name"], "back_by": c["end"],
             "overtime_min": c["overtime_min"], "stops": [{k: s[k] for k in ("n", "type", "priority", "address", "arrive", "sweep")}
                                                         | {"reports": len(s["refs"])} for s in c["stops"][:40]]}
            for c in crews]
    ids = [c["crew"] for c in crews]
    schema = {"type": "object", "required": ["crews"], "additionalProperties": False, "properties": {"crews": {
        "type": "array", "minItems": len(ids), "maxItems": len(ids), "items": {
            "type": "object", "required": ["crew", "briefing"], "additionalProperties": False, "properties": {
                "crew": {"type": "string", "enum": ids}, "briefing": {"type": "string", "maxLength": 500}}}}}}
    msgs = [{"role": "system", "content": (
        f"You write the morning briefing for each Louisville Metro {crews_label} (SIMULATED crews). Two or three "
        "plain sentences per crew: the area they cover, which stops matter most (P1s, sweeps) and at what time "
        "they reach them, any overtime, when they should be back. Stops are listed in route order (n) -- describe "
        "that order and never tell a crew to start somewhere else. Use only the route data given; do not invent "
        "addresses or numbers. Plain English. "
        "Reply with JSON only, e.g. {\"crews\": [{\"crew\": \"RS-1\", \"briefing\": \"...\"}]}"
        + (f" Emphasis from the planner: {focus}" if focus else ""))},
        {"role": "user", "content": json.dumps({"plan_date": p.plan_date.isoformat(), "routes": data})}]
    res = await chat(msgs, format=schema, think=False, options=BRIEF_OPTIONS)
    got = {c["crew"]: c["briefing"] for c in res.json().get("crews", []) if c.get("crew") in ids}
    fallback = template_briefings(p, crews_label)
    return {cid: got.get(cid) or fallback[cid] for cid in ids}


def _brief(args: dict) -> dict:
    out = {}
    for k, v in args.items():
        out[k] = (f"{len(v)} item(s)" if isinstance(v, list) and len(v) > 3 else v)
    return out


def tool_summary(name: str, r: dict) -> str:
    if "error" in r:
        return f"{r['error']}: {r.get('detail', '')}"[:200]
    if name == "solve":
        m = r["metrics"]
        return (f"{m['served']} served, P1 {m['p1_served']}/{m['p1_total']}, due {m['due_served']}/{m['due_total']}, "
                f"{m['travel_min']} min driving")
    if name == "compare_baseline":
        a, b = r["plan"], r["fifo"]
        return (f"plan: P1 {a['p1_served']}/{a['p1_total']}, breaches left {a['breaches_left']}, "
                f"{a['travel_per_request']} min/request · FIFO: P1 {b['p1_served']}/{b['p1_total']}, "
                f"breaches left {b['breaches_left']}, {b['travel_per_request']} min/request")
    if name == "adjust":
        return "; ".join(r.get("applied", [])[:6]) + (f" ({len(r['errors'])} error(s))" if r.get("errors") else "")
    if name == "cluster_hotspots":
        return f"{r['total']} hotspots, {r['swept']} swept"
    if name == "list_candidates":
        return f"{r['shown']} item(s)"
    if name == "write_briefing":
        return f"{r['crews_briefed']} crew briefing(s)"
    if name == "submit_plan":
        return "accepted" if r.get("accepted") else "refused: " + "; ".join(r.get("missing", []))[:180]
    if name == "program_brief":
        return f"{r['open_requests_located']} open, {r['due_or_overdue']} due"
    return "done"
