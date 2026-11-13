"""PII agent: the orchestrator driven end to end by a scripted fake model.

No Ollama, no GLiNER weights: the chat function and the NER detector are
injected (same approach as test_vehicle_lane.py's fake inference). What is
real: the tool loop, the finish gate, span routing, review, fallback, the
redaction of the output and the audit report.
"""

from __future__ import annotations

import asyncio
import json
import sys

import pytest

from _pii_import import load

documents, tools_mod, orchestrator, state_mod, llm, spans = load(
    "backend.documents", "backend.agent.tools", "backend.agent.orchestrator", "backend.agent.state",
    "backend.llm", "backend.spans")
Agent, RunState, apply_human_decisions = orchestrator.Agent, state_mod.RunState, tools_mod.apply_human_decisions
ChatResult, LLMError, ToolCall = llm.ChatResult, llm.LLMError, llm.ToolCall
KEEP, REDACT, REVIEW, Span = spans.KEEP, spans.REDACT, spans.REVIEW, spans.Span

TEXT = ("Discharge note. Patient: Josephine Adele Marchetti, DOB 05/18/1957, SSN 551-32-8847. "
        "Attending: Dr. Rajesh Krishnamurthy. Her husband Anthony Marchetti works at Sutter Roseville. "
        "Diagnosis: acute myocardial infarction. Mrs. Marchetti was discharged home.")
SECRETS = ["Josephine Adele Marchetti", "551-32-8847", "05/18/1957", "Anthony Marchetti", "Marchetti",
           "Sutter Roseville"]


class FakeNer:
    names = ["Josephine Adele Marchetti", "Rajesh Krishnamurthy", "Anthony Marchetti"]

    def available(self):
        return True

    def detect(self, text, labels=None):
        out = []
        for n in self.names:
            i = text.find(n)
            if i >= 0:
                out.append(Span(i, i + len(n), n, "PERSON", "ner", 0.95, detail="person"))
        return out

    def status(self):
        return {"name": "fake-ner", "available": True, "loaded": True}


class FakeChat:
    """turns: list of [ (tool, args) | callable(state) -> [(tool, args)] ]"""

    def __init__(self, turns, *, context=None, leaks=None, fail=False):
        self.turns = list(turns)
        self.context = context or {"findings": []}
        self.leaks = list(leaks or [])
        self.fail = fail
        self.state = None
        self.agent_turns = 0

    async def __call__(self, messages, *, tools=None, format=None, think=False, stream=False,
                       on_thinking=None, on_content=None, options=None):
        if self.fail:
            raise LLMError("Ollama unavailable at test: ConnectError")
        if tools:
            self.agent_turns += 1
            if on_thinking:
                await on_thinking("Considering the next step.\n")
            turn = self.turns.pop(0) if self.turns else [("finish", {"summary": "Done."})]
            calls = turn(self.state) if callable(turn) else turn
            return ChatResult(tool_calls=[ToolCall(n, a, {"function": {"name": n, "arguments": a}})
                                          for n, a in calls], usage={"eval_count": 10})
        system = messages[0]["content"]
        if "adversarial" in system:
            payload = {"leaks": self.leaks.pop(0) if self.leaks else [], "residual_risk": "low"}
        else:
            payload = self.context
        return ChatResult(content=json.dumps(payload))


def make_state(review_mode="auto", policy="hipaa"):
    doc = documents.load("note.txt", TEXT.encode())
    return RunState(doc=doc, requested_policy=policy, review_mode=review_mode)


def run(state, chat):
    chat.state = state
    asyncio.run(Agent(state, chat, FakeNer()).run())
    return state


def output_text(state):
    return documents.output_text(state.doc, state.output)


def tool_steps(state):
    started = {e["data"]["sid"]: e["data"] for e in state.events.history if e["type"] == "step_started"}
    return [(started[e["data"]["sid"]]["title"], e["data"]["status"]) for e in state.events.history
            if e["type"] == "step_finished" and started[e["data"]["sid"]]["kind"] == "tool"]


@pytest.fixture(autouse=True)
def fast_review(monkeypatch):
    monkeypatch.setattr(tools_mod, "AUTO_REVIEW_SECONDS", 0.05)


PLAN = [("set_plan", {"doc_type": "discharge note", "policy_id": "hipaa", "rationale": "clinical record"})]
DETECT = [("run_rules", {}), ("run_ner", {"labels": ["person"]})]
SCAN = [("contextual_scan", {"focus": "relatives and employers"})]
EMPLOYER = {"findings": [{"text": "Sutter Roseville", "category": "ORGANIZATION", "reason": "husband's employer"}]}


def test_happy_path_with_gated_finish():
    chat = FakeChat([PLAN, DETECT, SCAN, [("finish", {"summary": "x"})], [("verify", {})],
                     [("request_review", {"question": "ok?"})], [("verify", {})],
                     [("finish", {"summary": "Redacted the patient and family."})]], context=EMPLOYER)
    st = run(make_state(), chat)
    assert st.status == "done" and not st.fallback, st.error
    steps = tool_steps(st)
    assert ("finish", "warn") in steps                     # refused: verify had not run
    assert steps[-1] == ("finish", "done")
    out = output_text(st)
    for s in SECRETS:
        assert s not in out, s
    assert "acute myocardial infarction" in out             # clinical content stays under HIPAA
    assert not st.residual
    # The employer came from the agent's own scan and needed review; hands-free fails closed.
    emp = next(s for s in st.spans if s.text == "Sutter Roseville")
    assert emp.source_names == ["llm"] and emp.status == REDACT and emp.decided_by == "auto-review"


def test_agent_keep_goes_to_review_and_hands_free_redacts_it():
    def keep_doctor(state):
        sid = next(s.id for s in state.spans if "Krishnamurthy" in s.text)
        return [("adjudicate", {"decisions": [{"id": sid, "decision": "keep", "reason": "treating clinician"}]})]
    chat = FakeChat([PLAN, DETECT, SCAN, keep_doctor, [("verify", {})], [("request_review", {})],
                     [("verify", {})], [("finish", {"summary": "done"})]])
    st = run(make_state(review_mode="auto"), chat)
    doc_span = next(s for s in st.spans if s.text == "Rajesh Krishnamurthy")
    assert doc_span.recommendation == KEEP
    assert doc_span.status == REDACT and doc_span.decided_by == "auto-review"   # nobody watching: fail closed
    assert "Krishnamurthy" not in output_text(st)


def test_human_review_can_keep_what_the_agent_proposed():
    def keep_doctor(state):
        sid = next(s.id for s in state.spans if "Krishnamurthy" in s.text)
        return [("adjudicate", {"decisions": [{"id": sid, "decision": "keep", "reason": "treating clinician"}]})]
    chat = FakeChat([PLAN, DETECT, SCAN, keep_doctor, [("verify", {})], [("request_review", {})],
                     [("verify", {})], [("finish", {"summary": "done"})]])
    st = make_state(review_mode="pause")
    chat.state = st

    async def scenario():
        task = asyncio.create_task(Agent(st, chat, FakeNer()).run())
        for _ in range(200):
            if any(e["type"] == "review_requested" for e in st.events.history):
                break
            await asyncio.sleep(0.01)
        pending = st.pending_review
        assert [s.text for s in pending] == ["Rajesh Krishnamurthy"]
        assert st.status == "review"
        apply_human_decisions(st, [{"id": pending[0].id, "action": "keep", "note": "clinician, not patient"}])
        st.review_event.set()
        await asyncio.wait_for(task, 5)

    asyncio.run(scenario())
    sp = next(s for s in st.spans if s.text == "Rajesh Krishnamurthy")
    assert (sp.status, sp.decided_by) == (KEEP, "human")
    assert st.agreement["agreed"] == 1
    out = output_text(st)
    assert "Rajesh Krishnamurthy" in out and "551-32-8847" not in out


def test_model_down_falls_back_and_still_redacts_with_rules_and_ner():
    st = run(make_state(policy="hipaa"), FakeChat([], fail=True))
    assert st.status == "done"
    assert "model unavailable" in st.fallback
    assert any(e["type"] == "fallback" for e in st.events.history)
    out = output_text(st)
    for s in ("Josephine Adele Marchetti", "551-32-8847", "05/18/1957", "Marchetti"):
        assert s not in out, s


def test_verify_findings_force_a_second_verify():
    leak = [{"text": "Sutter Roseville", "category": "ORGANIZATION", "reason": "employer"}]
    chat = FakeChat([PLAN, DETECT, SCAN, [("verify", {})], [("finish", {"summary": "x"})], [("verify", {})],
                     [("request_review", {})], [("verify", {})], [("finish", {"summary": "done"})]],
                    leaks=[leak])
    st = run(make_state(), chat)
    assert st.status == "done" and not st.fallback
    v = [e for e in st.events.history if e["type"] == "step_finished" and "pass 1" in e["data"]["summary"]]
    assert v and "re-checking" in v[0]["data"]["summary"]
    assert st.verify_passes >= 2
    assert "Sutter Roseville" not in output_text(st)


def test_report_never_contains_raw_values():
    def keep_with_chatty_reason(state):
        sid = next(s.id for s in state.spans if s.text == "Josephine Adele Marchetti")
        return [("adjudicate", {"decisions": [{"id": sid, "decision": "redact",
                                               "reason": "Josephine Adele Marchetti is the patient"}]})]
    chat = FakeChat([PLAN, DETECT, SCAN, keep_with_chatty_reason, [("verify", {})], [("request_review", {})],
                     [("verify", {})], [("finish", {"summary": "Removed Josephine Adele Marchetti's details."})]])
    st = run(make_state(), chat)
    blob = json.dumps(st.report)
    for s in ("Josephine", "551-32-8847", "05/18/1957", "Anthony Marchetti"):
        assert s not in blob, s
    assert st.report["counts"]["redacted"] >= 5


def test_runaway_agent_is_capped_and_finished_by_fallback(monkeypatch):
    monkeypatch.setattr(orchestrator, "MAX_TURNS", 4)
    chat = FakeChat([[("list_findings", {})]] * 10)
    st = run(make_state(), chat)
    assert chat.agent_turns == 4
    assert st.status == "done" and "did not finish" in st.fallback
    assert "551-32-8847" not in output_text(st)


def test_tool_arguments_are_validated():
    chat = FakeChat([[("set_plan", {"doc_type": "x", "policy_id": "not-a-policy", "rationale": "y"})]])
    st = run(make_state(), chat)
    first = next(e for e in st.events.history if e["type"] == "step_finished"
                 and e["data"]["summary"].startswith("invalid_arguments"))
    assert first


class ShakyNer(FakeNer):
    """Adds one low-confidence hit, which routes to REVIEW."""
    def detect(self, text, labels=None):
        out = super().detect(text, labels)
        i = text.find("Sutter Roseville")
        out.append(Span(i, i + 16, "Sutter Roseville", "LOCATION", "ner", 0.45, detail="city"))
        return out


def test_model_down_with_review_items_still_resolves_them():
    # With the model down the fallback must still run the review round
    # (request_review's ordering rule would refuse: contextual_scan never ran).
    st = make_state(policy="hipaa")
    chat = FakeChat([], fail=True)
    chat.state = st
    asyncio.run(Agent(st, chat, ShakyNer()).run())
    assert st.status == "done" and st.fallback
    sp = next(s for s in st.spans if s.text == "Sutter Roseville")
    assert sp.status == REDACT and sp.decided_by == "auto-review"
    assert "Sutter Roseville" not in output_text(st)
    assert any(e["type"] == "review_requested" for e in st.events.history)


def test_review_waits_until_the_end():
    def early_review(state):
        return [("request_review", {"question": "now?"})]
    chat = FakeChat([PLAN, DETECT, early_review, SCAN, [("verify", {})],
                     [("request_review", {})], [("finish", {"summary": "done"})]])
    st = make_state()
    chat.state = st
    asyncio.run(Agent(st, chat, ShakyNer()).run())
    refused = [e for e in st.events.history if e["type"] == "step_finished" and e["data"]["summary"].startswith("not_yet")]
    assert refused, "an early review request must be refused"
    assert st.status == "done" and not st.fallback
