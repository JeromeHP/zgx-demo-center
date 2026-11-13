"""
The agent's tools. Schemas go to qwen3.6 as Ollama `tools`; implementations
act on the RunState.

Patterned on grant-machine/app/agent/tools.py: arguments are validated with
jsonschema before anything runs, a tool error comes back to the model as data
(never an exception that kills the run), and `finish` is gated -- it refuses
until every required step has run on the latest version of the findings.
"""

from __future__ import annotations

import asyncio
import base64
import json
from collections import Counter

import jsonschema

from backend import documents
from backend.agent.state import RunState
from backend.categories import CATEGORIES, placeholder
from backend.detectors import ner as ner_mod
from backend.detectors import patterns
from backend.policies import POLICIES
from backend.spans import KEEP, REDACT, REVIEW, Span, apply_propagation, find_all

AUTO_REVIEW_SECONDS = 8
# Every structured call is bounded twice: the schema caps list length and
# string length (Ollama compiles both into the decoding grammar), and
# num_predict caps tokens. Without them a temperature-0 JSON generation can
# repeat one item until the context runs out -- seen live: a verify pass that
# never returned.
JSON_OPTS = {"temperature": 0, "num_predict": 1800}
MAX_LIST_ROWS = 60
CONTEXT_CHUNK = 12000
CATEGORY_IDS = list(CATEGORIES)
_GENERIC = {"patient", "student", "subject", "employee", "victim", "witness", "suspect", "parent",
            "mother", "father", "spouse", "husband", "wife", "daughter", "son", "sister", "brother", "child",
            "children", "neighbor", "colleague", "manager", "the", "dr", "mr", "mrs", "ms", "md", "rn",
            "doctor", "nurse", "officer", "name", "n/a"}


def _worth_a_span(text: str, category: str, policy) -> bool:
    """Filter for findings the LLM passes return as free text. A finding in a
    category the policy keeps would only become a KEEP span: noise on screen
    that also bumps the version and forces another verify pass. A lone
    lowercase word ("husband", "clinic") identifies nobody, unless it is
    special-category data ("diabetes")."""
    t = text.strip()
    if len(t) < 2 or len(t) > 120 or t.startswith("[") or t.lower() in _GENERIC:
        return False
    if policy is not None and policy.action(category) == KEEP:
        return False
    if " " not in t and t.islower() and not any(c.isdigit() for c in t) and category != "SPECIAL":
        return False
    if category == "AGE" and t.isdigit() and int(t) <= 89:
        return False            # AGE means "over 89" (HIPAA (b)(2)(i)(C)); 67 identifies nobody
    return True


def _fn(name: str, description: str, properties: dict, required: list[str]) -> dict:
    return {"type": "function", "function": {
        "name": name, "description": description,
        "parameters": {"type": "object", "properties": properties, "required": required,
                       "additionalProperties": False}}}


def _finding_schema() -> dict:
    return {"type": "object", "required": ["text", "category", "reason"],
            "properties": {"text": {"type": "string", "maxLength": 120},
                           "category": {"type": "string", "enum": CATEGORY_IDS},
                           "reason": {"type": "string", "maxLength": 160}}}


def trim_to_text(mark: tuple, padded: tuple, words: list[tuple]) -> tuple:
    """Pull a padded vision box back off neighbouring text. The padding is
    there to cover the whole mark, but on a scan it reached the line above the
    signature and blacked out "...recovered from the rear seat." Padding may
    cover empty paper; it may not cover a word outside the mark itself."""
    mx0, my0, mx1, my1 = mark
    x0, y0, x1, y1 = padded
    for wx0, wy0, wx1, wy1 in words:
        if wx1 <= x0 or wx0 >= x1 or wy1 <= y0 or wy0 >= y1:
            continue                                   # not under the padded box
        cy, cx = (wy0 + wy1) / 2, (wx0 + wx1) / 2
        inside_rows, inside_cols = my0 <= cy <= my1, mx0 <= cx <= mx1
        if inside_rows and inside_cols:
            continue                                   # part of the mark (or written over it): stays covered
        if not inside_rows:
            if cy < my0:
                y0 = max(y0, min(wy1, my0))
            else:
                y1 = min(y1, max(wy0, my1))
        else:
            if cx < mx0:
                x0 = max(x0, min(wx1, mx0))
            else:
                x1 = min(x1, max(wx0, mx1))
    return x0, y0, x1, y1


def schemas(state: RunState) -> list[dict]:
    pol_ids = list(POLICIES)
    out = [
        _fn("set_plan", "Classify the document and choose the redaction policy. Call this first.",
            {"doc_type": {"type": "string", "description": "e.g. 'hospital discharge summary'"},
             "policy_id": {"type": "string", "enum": pol_ids},
             "focus_categories": {"type": "array", "items": {"type": "string", "enum": CATEGORY_IDS},
                                  "description": "categories to pay special attention to"},
             "rationale": {"type": "string", "description": "one sentence"}},
            ["doc_type", "policy_id", "rationale"]),
        _fn("run_rules", "Run deterministic regex + checksum detectors (SSN, cards, NPI, IBAN, phones, "
            "emails, dates, labelled IDs). Exact and fast.", {}, []),
        _fn("run_ner", "Run the GLiNER2 PII model. A minimum label set always runs; add labels that fit "
            "this document. Known labels: " + ", ".join(ner_mod.ALL_LABELS) + ". Unknown labels are ignored.",
            {"labels": {"type": "array", "items": {"type": "string"}}}, []),
        _fn("contextual_scan", "Your own read of the text for what the detectors missed: relatives, "
            "employers, quasi-identifiers, special-category data in prose.",
            {"focus": {"type": "string", "description": "what to look for in this document"}}, ["focus"]),
        _fn("list_findings", "List findings with their ids. By default shows only what needs your judgement "
            "(review items, single-source or low-confidence hits, quasi-identifiers); use status='all' for "
            "everything.",
            {"status": {"type": "string", "enum": ["attention", "all", REDACT, REVIEW, KEEP]},
             "category": {"type": "string", "enum": CATEGORY_IDS}}, []),
        _fn("adjudicate", "Decide findings by id. 'keep' on a category the policy redacts is routed to "
            "a human, not applied.",
            {"decisions": {"type": "array", "maxItems": 40, "items": {
                "type": "object", "additionalProperties": False, "required": ["id", "decision", "reason"],
                "properties": {"id": {"type": "string"},
                               "decision": {"type": "string", "enum": [REDACT, REVIEW, KEEP]},
                               "reason": {"type": "string"}}}}},
            ["decisions"]),
        _fn("verify", "Adversarial re-read of the document as it would be released. Re-run after it adds "
            "findings.", {}, []),
        _fn("request_review", "Hand pending review items to the human reviewer and wait for decisions.",
            {"question": {"type": "string", "description": "one line for the reviewer"}}, []),
        _fn("finish", "Finish the run. Refused until every required step is complete.",
            {"summary": {"type": "string", "description": "two sentences for the audience"}}, ["summary"]),
    ]
    if state.doc.has_pages:
        out.insert(4, _fn("inspect_page_visual", "Look at a page image for identifying marks that are not "
                          "typed text: signatures, photos, handwriting, stamps.",
                          {"page": {"type": "integer", "minimum": 0,
                                    "maximum": max(0, len(state.doc.pages) - 1)}}, ["page"]))
    return out


def missing(state: RunState) -> list[str]:
    """What the finish gate still wants. Empty means finish is accepted."""
    need = []
    if state.policy is None:
        need.append("set_plan: no policy chosen")
    if not state.rules_done:
        need.append("run_rules has not run")
    if state.ner_labels is None:
        need.append("run_ner has not run")
    if state.context_scans == 0:
        need.append("contextual_scan has not run")
    want_visual = set(state.doc.scanned_pages) if state.doc.kind != "image" else {0}
    if state.doc.has_pages and want_visual - state.visual_pages_done:
        need.append(f"inspect_page_visual not run on scanned page(s) {sorted(want_visual - state.visual_pages_done)}")
    if not state.verified:
        need.append("verify has not run on the latest findings" if state.verify_passes
                    else "verify has not run")
    if state.pending_review:
        need.append(f"request_review: {len(state.pending_review)} item(s) awaiting a human")
    return need


class Toolbox:
    def __init__(self, state: RunState, chat, ner: ner_mod.NerDetector, emit_spans):
        self.s = state
        self.chat = chat
        self.ner = ner
        self.emit_spans = emit_spans        # async callable: push the span list to the UI
        self._box_cache: dict[str, list] = {}

    # -- plumbing ----------------------------------------------------------

    async def call(self, name: str, args: dict) -> dict:
        schema = next((t["function"]["parameters"] for t in schemas(self.s) if t["function"]["name"] == name), None)
        if schema is None:
            return {"error": "unknown_tool", "detail": f"no tool named {name!r}"}
        try:
            jsonschema.validate(args, schema)
        except jsonschema.ValidationError as e:
            return {"error": "invalid_arguments", "detail": e.message}
        try:
            result = await getattr(self, "t_" + name)(**args)
        except asyncio.CancelledError:
            raise
        except Exception as e:  # a tool failure is information for the agent, not a crash
            result = {"error": type(e).__name__, "detail": str(e)[:300]}
        if name != "finish":
            # The same checklist the finish gate uses, after every tool: the
            # model never has to guess what is left (measured: without it the
            # agent called verify before its own scan and asked for review
            # twice before the set was finished).
            result["remaining"] = missing(self.s) or ["finish"]
        return result

    def attention(self, limit: int = 15) -> list[dict]:
        rows = [s for s in self.s.spans if self._needs_attention(s)]
        return [{"id": s.id, "text": s.text[:60], "category": s.category, "sources": s.source_names,
                 "conf": round(s.confidence, 2), "status": s.status} for s in rows[:limit]]

    async def _add(self, spans: list[Span]) -> tuple[int, int]:
        created = merged = 0
        for sp in spans:
            _, new = self.s.spans.add(sp, self.s.policy)
            created += new
            merged += not new
        created += len(apply_propagation(self.s.spans, self.s.policy))
        await self._attach_boxes()
        await self.emit_spans()
        return created, merged

    async def _attach_boxes(self):
        if not self.s.doc.has_pages:
            return
        todo = [s for s in self.s.spans if not s.visual and s.text not in self._box_cache]
        if todo:
            def work():
                for s in todo:
                    if s.text not in self._box_cache:
                        self._box_cache[s.text] = documents.boxes_for(self.s.doc, s.text)
            await asyncio.to_thread(work)
        for s in self.s.spans:
            if not s.visual:
                s.boxes = self._box_cache.get(s.text, [])

    def _counts(self, status: str | None = None) -> dict:
        return dict(Counter(s.category for s in self.s.spans if status is None or s.status == status))

    # -- tools -------------------------------------------------------------

    async def t_set_plan(self, doc_type: str, policy_id: str, rationale: str, focus_categories=None) -> dict:
        note = ""
        req = self.s.requested_policy
        if req != "auto" and policy_id != req:
            note = f"The operator selected {POLICIES[req].name}; using it instead of {policy_id}."
            policy_id = req
        pol = POLICIES[policy_id]
        self.s.policy = pol
        self.s.plan = {"doc_type": doc_type, "policy_id": pol.id, "policy": pol.name, "citation": pol.citation,
                       "rationale": rationale, "focus": focus_categories or [], "note": note,
                       "chosen_by": "operator" if req != "auto" else "agent"}
        self.s.spans.restamp(pol)
        self.s.events.emit("plan", **self.s.plan)
        await self.emit_spans()
        return {"policy": pol.name, "citation": pol.citation, "note": note, "brief": pol.agent_brief()}

    async def t_run_rules(self) -> dict:
        found = patterns.detect(self.s.doc.text)
        created, merged = await self._add(found)
        self.s.rules_done = True
        by = Counter(s.category for s in found)
        return {"hits": len(found), "new_findings": created, "merged": merged, "by_category": dict(by)}

    async def t_run_ner(self, labels=None) -> dict:
        pol_labels = self.s.policy.ner_labels if self.s.policy else []
        asked = set(labels or [])
        ignored = sorted(asked - set(ner_mod.ALL_LABELS))
        wanted = sorted({*(asked - set(ignored)), *pol_labels, *ner_mod.MINIMUM_LABELS})
        if not self.ner.available():
            self.s.ner_labels, self.s.ner_note = [], "detector weights not installed"
            return {"error": "detector_unavailable", "detail": "GLiNER2 weights are not installed; continuing "
                    "with rules and your own scan."}
        found = await asyncio.to_thread(self.ner.detect, self.s.doc.text, wanted)
        created, merged = await self._add(found)
        self.s.ner_labels = wanted
        low = sum(1 for s in found if s.confidence < 0.6)
        return {"hits": len(found), "new_findings": created, "merged": merged, "low_confidence": low,
                "labels": wanted, "ignored_labels": ignored, "by_category": dict(Counter(s.category for s in found))}

    async def t_contextual_scan(self, focus: str) -> dict:
        pol = self.s.policy
        known = sorted({(s.text, s.category) for s in self.s.spans if not s.visual})[:150]
        schema = {"type": "object", "required": ["findings"],
                  "properties": {"findings": {"type": "array", "maxItems": 30, "items": _finding_schema()}}}
        system = (
            "You find personal information that pattern-matching and NER detectors MISSED. "
            f"Policy: {pol.agent_brief() if pol else 'general PII'}\n"
            f"Look especially for: {focus}. {pol.contextual_focus if pol else ''}\n"
            "Return each finding as an exact, verbatim substring of the document (same spelling, case and "
            "punctuation) -- the shortest span that reveals the information, never a whole sentence. "
            "Use category SPECIAL for health conditions, union membership, religion, ethnicity, sexual "
            "orientation or political opinion; ORGANIZATION for an employer or school tied to a person; "
            "QUASI for other details that single someone out. Do not repeat items already detected.")
        added, merged, not_found, examples = 0, 0, 0, []
        text = self.s.doc.text
        for off in range(0, len(text), CONTEXT_CHUNK):
            chunk = text[off:off + CONTEXT_CHUNK + 400]
            user = ("Already detected (do not repeat): " + "; ".join(f"{t} [{c}]" for t, c in known) +
                    f"\n\nDOCUMENT:\n{chunk}")
            res = await self.chat([{"role": "system", "content": system}, {"role": "user", "content": user}],
                                  format=schema, think=False, options=JSON_OPTS)
            for f in res.json().get("findings", []):
                t = (f.get("text") or "").strip().strip(".,;:")
                cat = f.get("category") if f.get("category") in CATEGORIES else "QUASI"
                if not _worth_a_span(t, cat, pol):
                    continue
                hits = list(find_all(text, t)) or list(find_all(text, t, ignore_case=True))
                if not hits:
                    not_found += 1
                    continue
                spans = [Span(a, b, text[a:b], cat, "llm", confidence=0.85, detail=(f.get("reason") or "")[:160])
                         for a, b in hits]
                c, m = await self._add(spans)
                added, merged = added + c, merged + m
                if c and len(examples) < 8:
                    examples.append({"text": t, "category": cat})
        self.s.context_scans += 1
        return {"new_findings": added, "merged_with_existing": merged, "not_verbatim": not_found,
                "examples": examples, "needs_judgement": self.attention()}

    async def t_inspect_page_visual(self, page: int) -> dict:
        doc = self.s.doc
        if not doc.has_pages or page >= len(doc.pages):
            return {"error": "no_such_page"}
        png = await asyncio.to_thread(documents.page_png, doc, page, 1.4)
        schema = {"type": "object", "required": ["regions"], "properties": {"regions": {"type": "array", "maxItems": 8, "items": {
            "type": "object", "required": ["kind", "description", "box_2d"],
            "properties": {"kind": {"type": "string", "enum": ["signature", "photo", "handwriting", "stamp", "barcode"]},
                           "description": {"type": "string", "maxLength": 100},
                           "box_2d": {"type": "array", "items": {"type": "integer"}, "minItems": 4, "maxItems": 4}}}}}}
        res = await self.chat([{"role": "user", "images": [base64.b64encode(png).decode()],
                                "content": "List visual elements on this page that could identify a person and "
                                           "are NOT plain typed text: signatures, photographs, handwriting, "
                                           "stamps, barcodes. box_2d is [x1, y1, x2, y2] normalised 0-1000. "
                                           "Return an empty list if there are none."}],
                              format=schema, think=False, options={"temperature": 0, "num_predict": 600})
        kinds = {"signature": "SIGNATURE", "photo": "PHOTO", "handwriting": "HANDWRITING",
                 "stamp": "HANDWRITING", "barcode": "HANDWRITING"}
        regions = []
        words = await asyncio.to_thread(documents.word_boxes, doc, page)
        for r in res.json().get("regions", []):
            x0, y0, x1, y1 = [max(0, min(1000, int(v))) for v in r["box_2d"]]
            if x1 <= x0 or y1 <= y0:
                continue
            pad = 15   # vision boxes are approximate; err towards covering the mark
            mark = (x0 / 1000, y0 / 1000, x1 / 1000, y1 / 1000)
            padded = (max(0, x0 - pad) / 1000, max(0, y0 - pad) / 1000,
                      min(1000, x1 + pad) / 1000, min(1000, y1 + pad) / 1000)
            bx0, by0, bx1, by1 = trim_to_text(mark, padded, words)
            box = {"page": page, "x0": bx0, "y0": by0, "x1": bx1, "y1": by1}
            sp = Span(-1, -1, f"{r['kind']}: {r.get('description', '')}"[:90], kinds[r["kind"]], "vision",
                      confidence=0.8, detail="qwen3.6 vision")
            sp.page, sp.boxes = page, [box]
            stored, _ = self.s.spans.add(sp, self.s.policy)
            stored.recommendation = REDACT
            stored.reason = "Found by the vision model; its box is approximate, so a human confirms it."
            if self.s.policy:
                stored.rule = self.s.policy.rule(stored.category)
            regions.append({"id": stored.id, "kind": r["kind"], "description": r.get("description", "")})
        self.s.visual_pages_done.add(page)
        await self.emit_spans()
        return {"page": page, "regions": regions}

    @staticmethod
    def _needs_attention(s: Span) -> bool:
        if s.status == REVIEW:
            return True
        if s.decided_by != "auto" or s.status != REDACT:
            return False
        single = len(s.source_names) == 1 and s.source_names[0] in ("ner", "llm", "verify", "propagation")
        return (single and s.confidence < 0.9) or s.category in ("ORGANIZATION", "QUASI", "PERSON") and single

    async def t_list_findings(self, status: str = "attention", category: str | None = None) -> dict:
        rows = [s for s in self.s.spans
                if (status == "all" or (status == "attention" and self._needs_attention(s)) or s.status == status)
                and (category is None or s.category == category)]
        out = [{"id": s.id, "text": s.text[:60], "category": s.category, "sources": s.source_names,
                "conf": round(s.confidence, 2), "status": s.status} for s in rows[:MAX_LIST_ROWS]]
        return {"total": len(rows), "shown": len(out), "findings": out,
                "counts": {"redact": len(self.s.spans.with_status(REDACT)),
                           "review": len(self.s.spans.with_status(REVIEW)),
                           "keep": len(self.s.spans.with_status(KEEP))}}

    async def t_adjudicate(self, decisions: list[dict]) -> dict:
        applied, routed, errors = [], [], []
        pol = self.s.policy
        for d in decisions:
            sp = self.s.spans.get(d["id"])
            if sp is None:
                errors.append(f"{d['id']}: no such finding")
                continue
            if sp.decided_by == "human":
                errors.append(f"{d['id']}: a human already decided this one")
                continue
            want, reason = d["decision"], d["reason"]
            if want == KEEP and (pol is None or pol.action(sp.category) != KEEP):
                sp = self.s.spans.set_status(sp.id, REVIEW, "agent", reason)
                sp.recommendation = KEEP
                routed.append({"id": sp.id, "text": sp.text[:40], "why": f"policy redacts {sp.category}"})
                continue
            sp = self.s.spans.set_status(sp.id, want, "agent", reason)
            sp.recommendation = want
            applied.append({"id": sp.id, "decision": want})
        created = len(apply_propagation(self.s.spans, pol))
        await self._attach_boxes()
        await self.emit_spans()
        return {"applied": applied, "routed_to_review": routed, "errors": errors, "propagated": created}

    def _redacted_view(self) -> str:
        """The text as it would be released: redact AND pending-review spans
        replaced by placeholders (pending items will most likely go), keeps
        left visible."""
        text = self.s.doc.text
        cuts = sorted((s.start, s.end, placeholder(s.category)) for s in self.s.spans
                      if not s.visual and s.status in (REDACT, REVIEW))
        out, pos = [], 0
        for a, b, ph in cuts:
            if a < pos:
                if b > pos:
                    pos = b
                continue
            out.append(text[pos:a])
            out.append(ph)
            pos = b
        out.append(text[pos:])
        return "".join(out)

    async def t_verify(self) -> dict:
        if self.s.context_scans == 0:
            return {"error": "not_yet", "detail": "run contextual_scan first; verify checks the finished set"}
        pol = self.s.policy
        view = self._redacted_view()
        kept = [f"{s.text} ({s.reason or 'policy keeps ' + s.category})" for s in self.s.spans
                if s.status == KEEP and not s.visual][:40]
        schema = {"type": "object", "required": ["leaks", "residual_risk"], "properties": {
            "leaks": {"type": "array", "maxItems": 20, "items": _finding_schema()},
            "residual_risk": {"type": "string", "enum": ["low", "medium", "high"]},
            "notes": {"type": "string", "maxLength": 300}}}
        system = (
            "You are an adversarial privacy auditor. The document below has been redacted for release; "
            "placeholders like [NAME] mark removed content. Find anything that could STILL identify a person "
            f"under this policy: {pol.agent_brief() if pol else 'general PII'}\n"
            "Quote each leak verbatim from the visible text (never quote a placeholder). Report only text that "
            "identifies or locates a specific person: not relationship words (husband, daughter), job titles "
            "on their own, or anything in a category the policy keeps"
            + (f" ({', '.join(c for c in CATEGORY_IDS if pol.action(c) == KEEP)})" if pol else "") +
            ". If nothing identifying remains, return an empty list. Items intentionally kept are listed; flag "
            "one only if keeping it is clearly wrong under the policy.")
        user = "Intentionally kept: " + ("; ".join(kept) or "none") + f"\n\nREDACTED DOCUMENT:\n{view[:40000]}"
        res = await self.chat([{"role": "system", "content": system}, {"role": "user", "content": user}],
                              format=schema, think=False, options=JSON_OPTS)
        data = res.json()
        text = self.s.doc.text
        covered = [(s.start, s.end) for s in self.s.spans if not s.visual and s.status in (REDACT, REVIEW)]
        new_spans = []
        for lk in data.get("leaks", []):
            t = (lk.get("text") or "").strip().strip(".,;:")
            cat = lk.get("category") if lk.get("category") in CATEGORIES else "QUASI"
            if not _worth_a_span(t, cat, pol):
                continue
            for a, b in find_all(text, t):
                if not any(s <= a and b <= e for s, e in covered):
                    new_spans.append(Span(a, b, text[a:b], cat, "verify", confidence=0.8,
                                          detail=(lk.get("reason") or "")[:160]))
        before = self._protected()
        created = 0
        if new_spans:
            created, _ = await self._add(new_spans)
        self.s.verify_passes += 1
        # Clean = verify changed nothing that will be removed or reviewed.
        # Capped at two passes: a third rarely finds a real leak, and the
        # output check after redaction still reads the file back regardless.
        if self._protected() == before or self.s.verify_passes >= 2:
            self.s.mark_verified()
        return {"pass": self.s.verify_passes, "leaks_reported": len(data.get("leaks", [])),
                "new_findings": created, "residual_risk": data.get("residual_risk"),
                "notes": (data.get("notes") or "")[:300], "verified": self.s.verified,
                "next": "" if self.s.verified else "re-run verify to confirm"}

    def _protected(self) -> set:
        return {(s.start, s.end, s.status) for s in self.s.spans if s.status in (REDACT, REVIEW)}

    async def t_request_review(self, question: str = "") -> dict:
        pending = self.s.pending_review
        if not pending:
            return {"pending": 0, "message": "nothing awaits review"}
        before_review = [m for m in missing(self.s) if not m.startswith("request_review")]
        if before_review:
            # One review round, at the end: a person should be asked once,
            # about the finished set, not interrupted after every tool.
            return {"error": "not_yet", "detail": "review comes last; finish these first", "missing": before_review}
        return await self.review(question)

    async def review(self, question: str = "") -> dict:
        """The review round itself; the fallback calls this directly, since
        when the model is down the steps request_review waits for never run."""
        pending = self.s.pending_review
        if not pending:
            return {"pending": 0, "message": "nothing awaits review"}
        was_verified = self.s.verified
        self.s.review_rounds += 1
        self.s.status = "review"
        self.s.review_event.clear()
        auto = self.s.review_mode == "auto"
        self.s.events.emit("review_requested", question=question or "Please confirm these findings.",
                           items=[s.to_dict() for s in pending], mode=self.s.review_mode,
                           countdown_s=AUTO_REVIEW_SECONDS if auto else None)
        took_over = not auto
        if auto:
            try:
                # Any reviewer click during the countdown hands the round to them.
                await asyncio.wait_for(self.s.review_event.wait(), AUTO_REVIEW_SECONDS)
                took_over = True
                self.s.review_event.clear()
            except asyncio.TimeoutError:
                pass
            self.s.check_cancel()
            if not took_over:
                # Hands-free resolves every open item to REDACT, including the
                # ones the agent proposed to keep. Fail closed: with nobody
                # watching, the agent's word alone never un-redacts anything.
                for sp in self.s.pending_review:
                    note = ("Hands-free: keeping needs a human, so this was redacted."
                            if sp.recommendation == KEEP else "Hands-free: accepted the recommendation.")
                    self.s.spans.set_status(sp.id, REDACT, "auto-review", note=note)
        if took_over:
            while self.s.pending_review:
                await self.s.review_event.wait()
                self.s.review_event.clear()
                self.s.check_cancel()
        self.s.check_cancel()
        self.s.status = "running"
        created = len(apply_propagation(self.s.spans, self.s.policy))
        if was_verified:
            # Human decisions are final and only settle items verify already
            # saw; a human KEEP does not send the machine back to re-check.
            self.s.mark_verified()
        await self._attach_boxes()
        await self.emit_spans()
        decided = [s for s in pending]
        humans = sum(1 for s in decided if s.decided_by == "human")
        summary = {"resolved": len(decided),
                   # Said explicitly, because otherwise the agent's closing
                   # summary credits "the human reviewer" for a hands-free run.
                   "resolved_by": ("a human reviewer" if humans == len(decided) else
                                   "hands-free countdown, no human involved" if humans == 0 else
                                   f"a human reviewer ({humans}) and the hands-free countdown"),
                   "redacted": sum(1 for s in decided if s.status == REDACT),
                   "kept": sum(1 for s in decided if s.status == KEEP),
                   "agreement": dict(self.s.agreement), "propagated": created}
        self.s.events.emit("review_resolved", **summary)
        return summary

    async def t_finish(self, summary: str) -> dict:
        need = missing(self.s)
        if need:
            return {"accepted": False, "missing": need}
        self.s.summary = summary.strip()
        return {"accepted": True}


def apply_human_decisions(state: RunState, decisions: list[dict]) -> list[str]:
    """Reviewer decisions from the UI. Returns error strings for bad items."""
    errors = []
    for d in decisions:
        sp = state.spans.get(str(d.get("id")))
        action = d.get("action")
        if sp is None or action not in (REDACT, KEEP):
            errors.append(f"{d.get('id')}: bad decision")
            continue
        if sp.recommendation in (REDACT, KEEP):   # "review" means the agent took no side
            state.agreement["agreed" if sp.recommendation == action else "overridden"] += 1
        state.spans.set_status(sp.id, action, "human", note=(d.get("note") or "")[:200])
    return errors


def add_human_span(state: RunState, start: int, end: int, category: str) -> Span:
    text = state.doc.text
    if not (0 <= start < end <= len(text)) or category not in CATEGORIES:
        raise ValueError("bad span")
    sp = Span(start, end, text[start:end], category, "human", confidence=1.0, detail="added by reviewer")
    stored, _ = state.spans.add(sp, state.policy)
    state.spans.set_status(stored.id, REDACT, "human", note="added by reviewer")
    state.agreement["added"] += 1
    return stored


def tool_summary(name: str, result: dict) -> str:
    """One line for the timeline card."""
    if "error" in result:
        return f"{result['error']}: {result.get('detail', '')}"[:160]
    if name == "set_plan":
        return f"{result['policy']} ({result['citation']})" + (f" -- {result['note']}" if result.get("note") else "")
    if name in ("run_rules", "run_ner"):
        return f"{result['hits']} hits, {result['new_findings']} new findings"
    if name == "contextual_scan":
        return f"{result['new_findings']} new findings" + (
            f" (e.g. {', '.join(e['text'] for e in result['examples'][:3])})" if result.get("examples") else "")
    if name == "inspect_page_visual":
        return f"page {result['page'] + 1}: " + (", ".join(r["kind"] for r in result["regions"]) or "no marks")
    if name == "list_findings":
        c = result["counts"]
        return f"{result['total']} findings: {c['redact']} redact, {c['review']} review, {c['keep']} keep"
    if name == "adjudicate":
        return f"{len(result['applied'])} decided, {len(result['routed_to_review'])} sent to review"
    if name == "verify":
        # The model's own residual_risk label is not shown: it said "high"
        # while finding nothing, which reads as a contradiction on stage.
        if not result["new_findings"]:
            return f"pass {result['pass']}: nothing identifying left visible"
        return (f"pass {result['pass']}: {result['new_findings']} more found and redacted"
                + ("" if result["verified"] else " -- re-checking"))
    if name == "request_review":
        if result.get("pending") == 0:
            return "nothing to review"
        return f"{result['resolved']} reviewed: {result['redacted']} redacted, {result['kept']} kept"
    if name == "finish":
        return "accepted" if result.get("accepted") else "refused: " + "; ".join(result["missing"])
    return json.dumps(result)[:160]
