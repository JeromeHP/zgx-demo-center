"""
The agent loop: qwen3.6 decides which tool to call next, with its reasoning
streamed to the timeline, until `finish` is accepted.

Guardrails, after grant-machine/app/agent/orchestrator.py:
  - MAX_TURNS caps model calls; three identical calls in a row are refused;
  - a turn with no tool call gets one nudge, a second ends the loop;
  - `finish` is gated (tools.missing), so skipping a step is not an option;
  - if the loop ends without an accepted finish -- model unreachable, turns
    exhausted, anything -- `fallback()` runs the remaining steps in a fixed
    order and the timeline says so. The demo never dead-ends on stage, and
    never pretends a fallback run was the agent's own.

After the loop, `finalize()` is deterministic: apply redactions to the
original format, read the output back for any value that survived, build the
audit report.
"""

from __future__ import annotations

import asyncio
import json
import os
import time

from backend import documents, report
from backend.agent.state import Cancelled, RunState
from backend.agent.tools import Toolbox, missing, schemas, tool_summary
from backend.categories import placeholder
from backend.llm import LLMError
from backend.policies import POLICIES
from backend.spans import REDACT

MAX_TURNS = int(os.getenv("PII_AGENT_MAX_TURNS", "20"))
THINK = os.getenv("PII_AGENT_THINK", "1") != "0"
DOC_CHARS_FOR_AGENT = 24000
TOOL_RESULT_CHARS = 5000
# Qwen3 model card sampling for thinking mode, plus a cap per turn: a turn is
# some reasoning and a tool call, and a runaway one should end, not stall.
SAMPLING = {"temperature": 0.6, "top_p": 0.95, "top_k": 20, "num_predict": 4096}

SYSTEM = """You are the PII redaction agent in a live, on-device demo. You work only through tools. \
Every finding and decision you make appears on screen and in an audit report.

Goal: a correctly redacted copy of the document under the right policy.

Work through these steps (finish is refused until all of them are done):
1. set_plan - say what the document is and choose the policy.{policy_hint}
2. run_rules - deterministic pattern and checksum detectors.
3. run_ner - the GLiNER2 PII model. Add labels that suit this document.
4. contextual_scan - your own read for what detectors miss: relatives, employers, \
quasi-identifiers, special-category data in prose.{visual_hint}
5. list_findings (it shows only what needs judgement), then adjudicate those: low-confidence hits, \
wrong categories, and things the policy does not require removing (propose keep, with the policy \
reason). Hits you agree with need no action. You cannot un-redact on your own authority: a keep on \
a category the policy redacts goes to a human.
6. verify - adversarial re-read of the redacted text. Run it once more if it adds findings.
7. request_review - once, at the end, if anything awaits a human.
8. finish - two plain sentences for the audience.

Every tool result ends with "remaining": the steps still required. contextual_scan also returns the \
items that need judgement, so you can adjudicate straight away. You may call several tools in one turn \
(e.g. run_rules and run_ner together). Be decisive and brief: call tools, do not write prose replies. \
Take ids only from tool results."""


def _brief_args(args: dict) -> dict:
    out = {}
    for k, v in args.items():
        if isinstance(v, list) and len(v) > 6:
            out[k] = v[:6] + [f"... {len(v) - 6} more"]
        elif isinstance(v, str) and len(v) > 200:
            out[k] = v[:200] + "..."
        else:
            out[k] = v
    return out


class Agent:
    def __init__(self, state: RunState, chat, ner, ledger=None, model_info: dict | None = None):
        self.s = state
        self.chat = chat
        self.ner = ner
        self.ledger = ledger
        self.model_info = model_info or {}
        self.tools = Toolbox(state, chat, ner, self.emit_spans)

    # -- events --------------------------------------------------------------

    async def emit_spans(self):
        sp = [s.to_dict() for s in self.s.spans]
        self.s.events.emit("spans", spans=sp, version=self.s.spans.version,
                           pending_review=len(self.s.pending_review))

    def step(self, kind: str, title: str, **extra) -> tuple[str, float]:
        sid = self.s.next_step_id()
        self.s.events.emit("step_started", sid=sid, kind=kind, title=title, **extra)
        return sid, time.monotonic()

    def done(self, sid: str, t0: float, status: str, summary: str, **extra):
        self.s.events.emit("step_finished", sid=sid, status=status, summary=summary,
                           elapsed_s=round(time.monotonic() - t0, 2), **extra)

    async def run_tool(self, name: str, args: dict, *, by: str) -> dict:
        sid, t0 = self.step("tool", name, tool=name, args=_brief_args(args), by=by)
        result = await self.tools.call(name, args)
        ok = "error" not in result and not (name == "finish" and not result.get("accepted"))
        self.done(sid, t0, "done" if ok else "warn", tool_summary(name, result))
        return result

    # -- the run ---------------------------------------------------------------

    async def run(self):
        s = self.s
        s.status, s.started = "running", time.time()
        if self.ledger is not None:
            s.tokens_before = self.ledger.snapshot()
        s.events.emit("run_started", run_id=s.id, document=s.doc.summary(), requested_policy=s.requested_policy,
                      review_mode=s.review_mode, label_mode=s.label_mode, model=self.model_info,
                      detector=self.ner.status())
        try:
            sid, t0 = self.step("system", "Read document")
            d = s.doc
            how = f"{d.kind.upper()}, {len(d.pages) or 1} page(s), {len(d.text):,} characters"
            if d.scanned_pages:
                how += f"; OCR on page(s) {', '.join(str(p + 1) for p in d.scanned_pages)}"
            self.done(sid, t0, "done", how)
            await self.emit_spans()

            finished = False
            try:
                finished = await self.loop()
            except LLMError as e:
                s.fallback = f"model unavailable ({e})"[:200]
            except Cancelled:
                raise
            except Exception as e:  # anything else in the loop: fall back, and say why
                s.fallback = f"agent loop error: {type(e).__name__}: {e}"[:200]
            if not finished:
                await self.fallback(s.fallback or f"agent did not finish within {MAX_TURNS} turns")
            await self.finalize()
            s.status = "done"
        except (Cancelled, asyncio.CancelledError):
            # The cancel button sets a flag and also cancels the task, so an
            # in-flight model call stops too. Swallowed here so the finally
            # still tells the browser the run is over.
            s.status = "cancelled"
        except Exception as e:
            s.status, s.error = "failed", f"{type(e).__name__}: {e}"
            s.events.emit("run_error", message=s.error)
        finally:
            s.finished = time.time()
            if self.ledger is not None:
                s.tokens_after = self.ledger.snapshot()
            snap = s.snapshot()
            s.events.emit("run_finished", status=s.status, summary=s.summary, fallback=s.fallback,
                          error=s.error, elapsed_s=snap["elapsed_s"], tokens=snap["tokens"],
                          residual=s.residual, agreement=s.agreement,
                          counts={k: len(s.spans.with_status(k)) for k in ("redact", "review", "keep")})

    async def loop(self) -> bool:
        s = self.s
        d = s.doc
        if s.requested_policy == "auto":
            policy_hint = " The operator chose Auto: pick the policy that fits."
        else:
            policy_hint = f" The operator chose {POLICIES[s.requested_policy].name} (policy_id {s.requested_policy})."
        visual_hint = ""
        if d.has_pages and (d.scanned_pages or d.kind == "image"):
            pages = d.scanned_pages or [0]
            visual_hint = (f"\n4b. inspect_page_visual - required for scanned page(s) "
                           f"{', '.join(str(p) for p in pages)} (0-based).")
        messages = [
            {"role": "system", "content": SYSTEM.format(policy_hint=policy_hint, visual_hint=visual_hint)},
            {"role": "user", "content": (
                f"Document: {d.filename} ({d.kind}, {len(d.pages) or 1} page(s); "
                f"{'scanned and OCR-read' if d.scanned_pages else 'text layer'}). "
                f"Review mode: {'hands-free' if s.review_mode == 'auto' else 'a human reviewer is present'}.\n\n"
                f"TEXT:\n{d.text[:DOC_CHARS_FOR_AGENT]}"
                + ("\n[... truncated ...]" if len(d.text) > DOC_CHARS_FOR_AGENT else ""))},
        ]
        tools = schemas(s)
        last_call, repeats, idle = None, 0, 0
        for turn in range(1, MAX_TURNS + 1):
            s.check_cancel()
            sid, t0 = self.step("agent", "Agent reasoning", turn=turn)
            buf: list[str] = []

            async def on_thinking(piece: str, sid=sid):
                buf.append(piece)
                if sum(len(b) for b in buf) >= 120 or "\n" in piece:
                    s.events.emit("thinking", sid=sid, text="".join(buf))
                    buf.clear()

            res = await self.chat(messages, tools=tools, think=THINK, stream=True,
                                  on_thinking=on_thinking, options=SAMPLING)
            if buf:
                s.events.emit("thinking", sid=sid, text="".join(buf))
            names = [tc.name for tc in res.tool_calls]
            self.done(sid, t0, "done", ("→ " + ", ".join(names)) if names else "no tool call",
                      tokens=res.usage.get("eval_count"))
            if res.content.strip():
                s.events.emit("agent_note", sid=sid, text=res.content.strip()[:600])

            assistant = {"role": "assistant", "content": res.content or ""}
            if res.tool_calls:
                assistant["tool_calls"] = [tc.raw for tc in res.tool_calls]
            messages.append(assistant)

            if not res.tool_calls:
                idle += 1
                if idle > 1:
                    return False
                messages.append({"role": "user", "content": "Call the next tool. Still needed: "
                                 + ("; ".join(missing(s)) or "finish")})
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
                if tc.name == "finish" and result.get("accepted"):
                    return True
        return False

    async def fallback(self, reason: str):
        """Finish the job without the agent, in a fixed order. Each LLM step is
        attempted and skipped (visibly) if the model is down; rules and NER do
        not need it."""
        s = self.s
        s.fallback = reason
        s.events.emit("fallback", reason=reason, missing=missing(s))
        if s.policy is None:
            pid = s.requested_policy if s.requested_policy != "auto" else "general"
            await self.run_tool("set_plan", {"doc_type": "document", "policy_id": pid,
                                             "rationale": "Fallback: operator's policy, or General PII."}, by="fallback")
        if not s.rules_done:
            await self.run_tool("run_rules", {}, by="fallback")
        if s.ner_labels is None:
            await self.run_tool("run_ner", {}, by="fallback")
        llm_ok = True
        if s.context_scans == 0:
            r = await self.run_tool("contextual_scan", {"focus": "anything the detectors missed"}, by="fallback")
            llm_ok = "error" not in r
        if s.doc.has_pages and llm_ok:
            for p in (s.doc.scanned_pages or ([0] if s.doc.kind == "image" else [])):
                if p not in s.visual_pages_done:
                    await self.run_tool("inspect_page_visual", {"page": p}, by="fallback")
        if llm_ok and not s.verified:
            await self.run_tool("verify", {}, by="fallback")
        if s.pending_review:
            sid, t0 = self.step("tool", "request_review", tool="request_review", args={}, by="fallback")
            r = await self.tools.review("The agent could not finish on its own; please confirm these.")
            self.done(sid, t0, "done", tool_summary("request_review", r))
        if not s.summary:
            n = len(s.spans.with_status(REDACT))
            s.summary = f"Completed by the fixed pipeline ({reason}). {n} item(s) redacted."

    async def finalize(self):
        s = self.s
        s.status = "finishing"
        for sp in s.pending_review:
            # Nothing leaves this function undecided: an item still awaiting
            # review is redacted, never released by default.
            s.spans.set_status(sp.id, REDACT, "fail-closed", note="unresolved at finish; redacted by default")
        sid, t0 = self.step("system", "Apply redactions")
        targets = {sp.text: placeholder(sp.category) for sp in s.spans if sp.status == REDACT and not sp.visual}
        visual = [b for sp in s.spans if sp.status == REDACT and sp.visual for b in sp.boxes]
        s.output = await asyncio.to_thread(documents.redact, s.doc, targets, visual, s.label_mode)
        extra = f"; {len(visual)} visual region(s)" if visual else ""
        meta = "; metadata scrubbed" if s.output.metadata_scrubbed else ""
        self.done(sid, t0, "done", f"{len(targets)} distinct value(s) removed{extra}{meta} → {s.output.filename}")

        sid, t0 = self.step("system", "Output check")
        s.residual = await asyncio.to_thread(documents.residual, s.doc, s.output, list(targets))
        if s.residual:
            self.done(sid, t0, "error", f"{len(s.residual)} value(s) still readable in the output -- do not release",
                      residual=[report.mask(r) for r in s.residual])
        else:
            self.done(sid, t0, "done", "re-read the redacted file: none of the removed values remain")

        if self.ledger is not None:
            s.tokens_after = self.ledger.snapshot()
        s.finished = time.time()
        s.report = report.build(s, self.model_info, self.ner.status())
        s.events.emit("artifacts_ready", output=s.output.filename, media_type=s.output.media_type,
                      residual=len(s.residual), report=s.report["counts"])
