"""Mission Continues — the AI dispatcher.

An agent loop over the local model. Each step the model returns
{thought, tool, args}; the app runs the tool against the simulation's
what-if planner and hands back what actually happened. The model never
computes a time or a route. It decides which options to try, which to keep,
and whether a plan is its to apply or the human's to approve.

Trust boundary (graded autonomy): the model may ask to `apply` a plan, but
the APP checks the plan against the autonomy policy (planner._policy). A plan
outside the policy is turned into a request for approval, and the feed says so.

Every step is validated before it is shown: schema, a known tool, plan ids
from this episode only, short text, and every number in the visitor-facing
text must appear in data the model was given. Invalid steps are fed back as
errors; too many, a timeout, or no decision within MAX_STEPS ends in the
deterministic planner's proposal, labelled as a calculated fallback and never
applied without a human.
"""

from __future__ import annotations

import json
import math
import re
import time
from typing import Awaitable, Callable

import httpx

try:  # noqa: E402
    from planner import Planner
    from sim import INF, InvalidAction, Mission
except ImportError:  # pragma: no cover
    from backend.planner import Planner
    from backend.sim import INF, InvalidAction, Mission

MAX_STEPS = 8
MAX_INVALID = 2
NUM_BATCH = 256          # KNOWN-ISSUES.md: qwen3.6:35b crashes at >=1024-token prompts with 512
NUM_CTX = 8192
KEEP_ALIVE = "30m"
TRY_TOOLS = ["try_reroute", "try_resequence", "try_reassign", "try_dispatch_spare", "try_optimize"]
TOOLS = TRY_TOOLS + ["apply", "ask_human"]
THOUGHT_WORDS, MESSAGE_WORDS = 25, 45

SYSTEM_PROMPT = """You are the AI dispatcher for a small delivery fleet, running locally on this computer. You watch the fleet and keep deliveries inside their time windows.

The mission system simulates everything. You never calculate times or routes yourself: you call tools, and each tool returns a plan id with its simulated result.

Tools (call exactly one per step):
- try_reroute {truck}: same stops, fastest roads under current traffic and closures.
- try_resequence {truck}: best order for that truck's remaining stops.
- try_reassign {stop, to_truck}: move one delivery to another truck (it needs enough spare cases).
- try_dispatch_spare {stops}: send the spare truck from the East Yard to these deliveries.
  Each of these accepts optional on_plan: an earlier plan id to build on, to combine changes.
- try_optimize {use_spare}: run the route optimizer; use_spare true or false. Use it when quick fixes are not enough, and compare both ways before spending the spare.
- apply {plan_id}: carry out a plan yourself. Only allowed when that plan's result says auto_ok: true.
- ask_human {plan_id, message}: bring your recommended plan to the dispatcher on duty.

How to decide:
- Priority customers matter most, then no late or undelivered orders, then fewest late minutes, then least extra driving. The spare truck is the fleet's only reserve: use it only when it clearly helps.
- Playbook:
  * One truck running late: try that truck's reroute or re-order first.
  * Orders stranded by a breakdown, or a new order with no truck: run try_optimize with use_spare false, then with use_spare true, and compare the two.
  * Use try_reassign and on_plan to adjust a plan by hand if neither is right.
  * If the optimizer cannot save every delivery, do not keep searching: ask the human with the best plan you have, and say plainly what it costs.
- Every result tells you steps_left. When it reaches 1, your next step must be apply or ask_human.
- Look at what each try actually did before the next step.
- Stop as soon as you have a plan with auto_ok: true and apply it. If the best plan you can find is not auto_ok, ask the human.
- If the human rejected a plan, do not offer it again.
- You have at most 8 steps. Do not repeat a try you already made.

Writing:
- thought: one short sentence a visitor can follow (at most 20 words): what you are checking or what you found.
- message (ask_human only, at most 40 words): your recommendation and what it costs.
- Write for a visitor: refer to trucks and customers by name; never mention plan ids or field names.
- Use only numbers and times that appear in the data, written exactly as given."""


def step_schema(plan_ids: list[str]) -> dict:
    return {
        "type": "object",
        "properties": {
            "thought": {"type": "string"},
            "tool": {"type": "string", "enum": TOOLS},
            "args": {
                "type": "object",
                "properties": {
                    "truck": {"type": "string"}, "stop": {"type": "string"}, "to_truck": {"type": "string"},
                    "stops": {"type": "array", "items": {"type": "string"}},
                    "on_plan": {"type": "string"}, "plan_id": {"type": "string"}, "message": {"type": "string"},
                    "use_spare": {"type": "boolean"},
                },
            },
        },
        "required": ["thought", "tool", "args"],
    }


# ── formatting: the same strings the page shows ─────────────────────────────

def clock(m: Mission, t: float) -> str:
    bh, bm = (int(x) for x in m.sc["clock_base"].split(":"))
    tot = round((bh * 60 + bm + t) * 60)
    return f"{tot // 3600}:{(tot % 3600) // 60:02d}"


def minutes(x: float) -> str:
    return f"{max(1, math.ceil(x))} min"


_WORDS = {w: str(i) for i, w in enumerate(
    "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen "
    "sixteen seventeen eighteen nineteen twenty".split())}


PLAN_ID = re.compile(r"\b(?:plan\s+)?P\d+\b", re.I)


JARGON = [(re.compile(r"\bauto_ok\b(\s*[:=]\s*(true|false))?", re.I), "within my authority"),
          (re.compile(r"\b(on_plan|use_spare|plan_id)\b", re.I), "")]


def visitor_text(t: str) -> str:
    """What the visitor reads: plan ids and field names replaced by plain words."""
    t = PLAN_ID.sub("this plan", t)
    for rx, sub in JARGON:
        t = rx.sub(sub, t)
    t = re.sub(r"\s{2,}", " ", t).strip()
    return t[:1].upper() + t[1:]


def numbers_in(text: str) -> set[str]:
    """Digit runs plus spelled-out numbers; "09" and "9" are the same number."""
    found = {str(int(d)) for d in re.findall(r"\d+", text)}
    found |= {_WORDS[w] for w in re.findall(r"[a-z]+", text.lower()) if w in _WORDS}
    return found


def situation(m: Mission, trigger: str, rejected: list[str]) -> dict:
    t = m.sim_now()
    ss = m.stop_status(t)
    risk = []
    for sid in m.at_risk(t):
        s, st = m.stops[sid], ss[sid]
        risk.append({"customer": s["name"], "truck": m.trucks[st["truck"]]["label"] if st["truck"] else None,
                     "problem": st["state"], "late_by": minutes(st["late_min"]) if st["state"] == "late" else None,
                     "window_closes": clock(m, s["window"][1]), "priority": bool(s.get("priority")),
                     "cases": s["cases"]})
    fleet = []
    for tid, tr in m.trucks.items():
        if tr["spare"]:
            continue
        left = [m.stops[s]["name"] for s in tr["seq"] if not ss[s]["delivered"]]
        fleet.append({"truck": tr["label"], "status": tr["status"], "remaining": left,
                      "spare_cases": m.free_cases(tid) if tr["status"] != "broken down" else 0})
    sp = next((tr for tr in m.trucks.values() if tr["spare"]), None)
    out = {"time": clock(m, t), "what_happened": trigger, "at_risk": risk, "fleet": fleet,
           "spare_truck": {"status": sp["status"], "cases_on_board": sp["load"]} if sp else None}
    if rejected:
        out["rejected_by_human"] = rejected
    return out


def observation(m: Mission, p: dict) -> dict:
    i = p["impacts"]
    late = [{"customer": m.stops[s]["name"], "late_by": minutes(i["stops"][s]["late_min"]),
             "priority": bool(m.stops[s].get("priority"))} for s in i["misses"]]
    res = {"plan_id": p["id"], "changes": p["actions"]}
    if not late and not i["unserved"]:
        res["result"] = "every delivery on time"
    else:
        res["late"] = late
        res["undelivered"] = [m.stops[s]["name"] for s in i["unserved"]]
    extra = round(i["extra_drive_min"])
    res["extra_driving"] = f"{'+' if extra >= 0 else '-'}{abs(extra)} min"
    res["uses_spare_truck"] = i["spare_used"]
    res["auto_ok"] = p["auto_ok"]
    if not p["auto_ok"]:
        res["needs_approval_because"] = p["needs_approval"]
    if late or i["unserved"]:
        res["to_build_on_this"] = f'pass "on_plan": "{p["id"]}" with your next try to add another change to this plan'
    return res


# ── the agent ───────────────────────────────────────────────────────────────

Emit = Callable[[dict], Awaitable[None] | None]


class Agent:
    def __init__(self, ollama_url: str, model: str, timeout_s: float = 15.0,
                 transport: httpx.AsyncBaseTransport | None = None, ledger=None):
        self.url = ollama_url.rstrip("/")
        self.model = model
        self.timeout_s = timeout_s
        self.client = httpx.AsyncClient(timeout=timeout_s, transport=transport)
        self.ledger = ledger
        self.last: dict | None = None        # the latest episode, for the presenter view

    async def aclose(self) -> None:
        await self.client.aclose()

    async def _call(self, messages: list[dict], plan_ids: list[str]) -> tuple[str, dict]:
        body = {"model": self.model, "messages": messages, "stream": False, "think": False,
                "format": step_schema(plan_ids), "keep_alive": KEEP_ALIVE,
                "options": {"temperature": 0, "num_batch": NUM_BATCH, "num_ctx": NUM_CTX, "num_predict": 260}}
        t0 = time.monotonic()
        r = await self.client.post(f"{self.url}/api/chat", json=body)
        if r.status_code != 200:
            raise RuntimeError(f"Ollama HTTP {r.status_code}: {r.text[:200]}")
        raw = r.json()
        if self.ledger is not None:
            self.ledger.record(raw, wall_s=time.monotonic() - t0)
        return (raw.get("message") or {}).get("content", ""), raw

    def _validate(self, content: str, allowed: set[str], plans: dict) -> dict:
        try:
            step = json.loads(content)
        except (json.JSONDecodeError, TypeError):
            raise ValueError("output is not valid JSON")
        if not isinstance(step, dict) or not isinstance(step.get("args"), dict):
            raise ValueError("output must be an object with thought, tool and args")
        tool, args, thought = step.get("tool"), step["args"], step.get("thought")
        if tool not in TOOLS:
            raise ValueError(f"unknown tool {tool!r}")
        if not isinstance(thought, str) or not thought.strip():
            raise ValueError("thought is empty")
        if len(thought.split()) > THOUGHT_WORDS:
            raise ValueError(f"thought is longer than {THOUGHT_WORDS} words")
        texts = [thought]
        if tool in ("apply", "ask_human"):
            if args.get("plan_id") not in plans:
                raise ValueError(f"plan_id {args.get('plan_id')!r} is not a plan from this episode")
        if tool == "ask_human":
            msg = args.get("message")
            if not isinstance(msg, str) or not msg.strip():
                raise ValueError("ask_human needs a message")
            if len(msg.split()) > MESSAGE_WORDS:
                raise ValueError(f"message is longer than {MESSAGE_WORDS} words")
            texts.append(msg)
        if args.get("on_plan") and args["on_plan"] not in plans:
            raise ValueError(f"on_plan {args['on_plan']!r} is not a plan from this episode")
        # Plan ids are internal handles. Rejecting a step for using one made the
        # model loop (it sees them in every result), so they are rewritten for
        # the visitor instead, and do not count as numbers.
        texts = [PLAN_ID.sub("", t) for t in texts]
        invented = numbers_in(" ".join(texts)) - allowed
        if invented:
            raise ValueError(f"unsupported number(s) {sorted(invented)}: use only numbers from the data")
        return step

    def _run_tool(self, P: Planner, tool: str, args: dict) -> dict:
        on = args.get("on_plan") or None
        if tool == "try_reroute":
            return P.try_reroute(args.get("truck", ""), on_plan=on)
        if tool == "try_resequence":
            return P.try_resequence(args.get("truck", ""), on_plan=on)
        if tool == "try_reassign":
            return P.try_reassign(args.get("stop", ""), args.get("to_truck", ""), on_plan=on)
        if tool == "try_dispatch_spare":
            stops = args.get("stops") or ([args["stop"]] if args.get("stop") else [])
            return P.try_dispatch_spare(stops, on_plan=on)
        if tool == "try_optimize":
            return P.try_optimize(bool(args.get("use_spare")))
        raise InvalidAction(f"{tool} is not a planning tool")

    async def episode(self, m: Mission, trigger: str, emit: Emit, rejected: list[str] | None = None,
                      autonomy: bool = True) -> dict:
        """Investigate, then apply (within policy) or propose. Returns the outcome:
        {"kind": "applied" | "proposal" | "fallback" | "nothing", "plan": plan, ...}"""
        P = Planner(m)
        rejected = rejected or []
        rev = m.revision
        sit = situation(m, trigger, rejected)
        msgs = [{"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": json.dumps(sit, ensure_ascii=False)}]
        record = {"at": time.time(), "trigger": trigger, "steps": [], "messages": msgs}
        self.last = record
        allowed = numbers_in(msgs[1]["content"])
        plans: dict[str, dict] = {}
        invalid = 0

        async def say(ev):
            r = emit(ev)
            if hasattr(r, "__await__"):
                await r

        for n in range(1, MAX_STEPS + 1):
            if m.revision != rev:
                return {"kind": "cancelled"}
            t0 = time.monotonic()
            try:
                content, raw = await self._call(msgs, list(plans))
            except httpx.TimeoutException:
                return await self._fallback(m, P, say, record, f"timeout after {self.timeout_s:g} s", rejected)
            except (httpx.HTTPError, RuntimeError, ValueError) as e:
                return await self._fallback(m, P, say, record, f"unavailable: {e}", rejected)
            if m.revision != rev:
                return {"kind": "cancelled"}
            ms = round((time.monotonic() - t0) * 1000)
            st = {"n": n, "ms": ms, "raw": content}
            record["steps"].append(st)
            try:
                step = self._validate(content, allowed, plans)
            except ValueError as e:
                invalid += 1
                st["rejected"] = str(e)
                await say({"type": "rejected_step", "n": n, "why": str(e)})
                if invalid > MAX_INVALID:
                    return await self._fallback(m, P, say, record, f"too many invalid steps ({e})", rejected)
                msgs += [{"role": "assistant", "content": content},
                         {"role": "user", "content": json.dumps({"error": f"Step rejected: {e}. Try again."})}]
                continue
            tool, args = step["tool"], step["args"]
            step["thought"] = visitor_text(step["thought"])
            if isinstance(args.get("message"), str):
                args["message"] = visitor_text(args["message"])
            st.update(tool=tool, args=args, thought=step["thought"])
            msgs.append({"role": "assistant", "content": content})

            if tool in TRY_TOOLS:
                key = json.dumps([tool, args], sort_keys=True)
                seen = record.setdefault("_tries", {})
                if key in seen:
                    obs = {"error": f"You already tried this: see {seen[key]}. Try something different."}
                    await say({"type": "step", "n": n, "thought": step["thought"], "tool": tool, "args": args,
                               "ms": ms, "error": f"Already tried (see {seen[key]})"})
                    st["observation"] = obs
                    msgs.append({"role": "user", "content": json.dumps(obs)})
                    continue
                if tool == "try_optimize" and not args.get("use_spare"):
                    record["_looked_without_spare"] = True
                try:
                    p = self._run_tool(P, tool, args)
                except InvalidAction as e:
                    obs = {"error": str(e)}
                    await say({"type": "step", "n": n, "thought": step["thought"], "tool": tool, "args": args,
                               "ms": ms, "error": str(e)})
                else:
                    plans[p["id"]] = p
                    seen[key] = p["id"]
                    obs = observation(m, p)
                    await say({"type": "step", "n": n, "thought": step["thought"], "tool": tool, "args": args,
                               "ms": ms, "plan": P.public(p)})
                obs["steps_left"] = MAX_STEPS - n
                st["observation"] = obs
                content_obs = json.dumps(obs, ensure_ascii=False)
                allowed |= numbers_in(content_obs)
                msgs.append({"role": "user", "content": content_obs})
                continue

            p = plans[args["plan_id"]]
            # Listening to the human: a plan they rejected is not offered again.
            if " + ".join(p["actions"]) in rejected:
                guidance = ("The dispatcher already rejected that plan. Find a different one: for example "
                            "try_reassign the affected customer to another truck, or try_resequence.")
                st["guided"] = guidance
                await say({"type": "step", "n": n, "thought": step["thought"], "tool": tool, "args": args,
                           "ms": ms, "error": "That plan was rejected; looking for a different one"})
                msgs.append({"role": "user", "content": json.dumps({"error": guidance})})
                continue
            # The human must be shown a real choice: before asking to spend the
            # fleet's only reserve, the agent has to have LOOKED at keeping it.
            # A no-spare attempt that found nothing counts: that is the answer.
            if p["impacts"]["spare_used"] and not record.get("_looked_without_spare") \
                    and not any(not q["impacts"]["spare_used"] for q in plans.values()):
                guidance = ("Before proposing the spare truck, compare it with keeping the spare: "
                            "call try_optimize with use_spare false.")
                st["guided"] = guidance
                await say({"type": "step", "n": n, "thought": step["thought"], "tool": tool, "args": args,
                           "ms": ms, "error": "Needs a comparison first: what if the spare stays in reserve?"})
                msgs.append({"role": "user", "content": json.dumps({"error": guidance})})
                continue
            if tool == "apply":
                if p["auto_ok"] and autonomy:
                    m.commit(p, m.revision)
                    await say({"type": "applied", "n": n, "thought": step["thought"], "ms": ms,
                               "plan": P.public(p), "by": "agent"})
                    record["outcome"] = {"kind": "applied", "plan": p["id"]}
                    return {"kind": "applied", "plan": p}
                why = p["needs_approval"] or ["automatic fixes are switched off"]
                await say({"type": "boundary", "n": n, "thought": step["thought"], "ms": ms,
                           "why": why, "plan": P.public(p)})
                message = f"I'd like to {', then '.join(p['actions'])}. It needs your approval: {'; '.join(why)}."
            else:
                message = args["message"].strip()
                await say({"type": "step", "n": n, "thought": step["thought"], "tool": tool, "args": args, "ms": ms})
            alts = self._alternatives(p, plans, rejected)
            record["outcome"] = {"kind": "proposal", "plan": p["id"]}
            return {"kind": "proposal", "plan": p, "message": message, "alternatives": alts,
                    "planner": P, "source": "model"}

        return await self._fallback(m, P, say, record, f"no decision within {MAX_STEPS} steps", rejected)

    @staticmethod
    def _alternatives(chosen: dict, plans: dict, rejected: list[str]) -> list[dict]:
        """Up to two other plans the agent actually tried, for the human to weigh:
        the best one that keeps the spare, and the best one overall."""
        others = [p for p in plans.values() if p["id"] != chosen["id"] and " + ".join(p["actions"]) not in rejected]
        out = []
        if chosen["impacts"]["spare_used"]:
            keep = [p for p in others if not p["impacts"]["spare_used"]]
            if keep:
                out.append(min(keep, key=Planner.rank))
        rest = [p for p in others if p not in out]
        if rest:
            best = min(rest, key=Planner.rank)
            if Planner.rank(best) < Planner.rank(chosen) or not out:
                out.append(best)
        return out[:2]

    async def _fallback(self, m: Mission, P: Planner, say, record: dict, why: str,
                        rejected: list[str] | None = None) -> dict:
        # Never re-offer what the human rejected: try the optimizer both ways and
        # keep the best plan they have not already turned down.
        rejected = rejected or []
        cands = [q for q in (P.greedy(), P.greedy(use_spare=False), P.greedy(use_spare=True)) if q]
        cands = [q for q in cands if " + ".join(q["actions"]) not in rejected]
        p = min(cands, key=Planner.rank) if cands else None
        record["outcome"] = {"kind": "fallback", "why": why, "plan": p["id"] if p else None}
        await say({"type": "fallback", "why": why, "plan": P.public(p) if p else None})
        if not p:
            return {"kind": "nothing"}
        return {"kind": "fallback", "plan": p, "planner": P, "why": why, "alternatives": [], "source": "fallback",
                "message": "Calculated fallback (rule-based, not AI): " + ", then ".join(p["actions"]) + "."}

    # ── status and warm-up ──
    async def status(self) -> dict:
        try:
            tags = (await self.client.get(f"{self.url}/api/tags", timeout=3.0)).json()
            names = {x.get("name") for x in tags.get("models", [])}
            registered = self.model in names or f"{self.model}:latest" in names
            ps = (await self.client.get(f"{self.url}/api/ps", timeout=3.0)).json()
            loaded = any(x.get("name") in (self.model, f"{self.model}:latest") for x in ps.get("models", []))
            return {"state": "ready" if loaded else ("cold" if registered else "missing"), "model": self.model,
                    "endpoint": self.url, "registered": registered, "loaded": loaded}
        except Exception as e:  # noqa: BLE001
            return {"state": "unreachable", "model": self.model, "endpoint": self.url, "error": str(e)}

    async def warm(self) -> None:
        try:
            await self.client.post(f"{self.url}/api/chat", timeout=180.0, json={
                "model": self.model, "messages": [{"role": "user", "content": "ok"}], "stream": False,
                "think": False, "keep_alive": KEEP_ALIVE,
                "options": {"num_predict": 1, "num_batch": NUM_BATCH, "num_ctx": NUM_CTX}})
        except Exception:  # noqa: BLE001 -- status() reports it
            pass
