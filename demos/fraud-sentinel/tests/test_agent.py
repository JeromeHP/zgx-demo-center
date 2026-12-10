"""The AI brief: what the model is shown, how its stream is relayed, and the labelled fallback."""
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app import orchestrator as orch  # noqa: E402
from app.llm_client import LLMClient  # noqa: E402
from app.settings import Settings  # noqa: E402


@pytest.fixture(autouse=True)
def _isolated_runs(tmp_path, monkeypatch):
    monkeypatch.setattr(orch, "RUNS_DIR", tmp_path / "runs")


class FakeStreamLLM:
    def __init__(self, pieces, fail=False):
        self.pieces, self.fail, self.calls = pieces, fail, []

    def stream_chat(self, messages, **kw):
        self.calls.append(messages)
        if self.fail:
            raise RuntimeError("connection refused")
        for p in self.pieces:
            yield {"type": "content", "text": p}
        yield {"type": "done", "usage": {"prompt_tokens": 120, "completion_tokens": 30}}


def _run():
    st = orch.RunState(run_id="run_test", patterns=orch.build_patterns())
    orch.save_state(st)
    return st


def _events(run_id):
    q, _ = orch.BUS.subscribe(run_id)
    return [e["type"] for e in q]


def test_brief_streams_deltas_then_done_and_is_cached():
    st = _run()
    cid = st.patterns[0]["cluster_id"]
    llm = FakeStreamLLM(["Three new accounts ", "share one phone."])
    usage = []
    brief = orch.stream_brief(st.run_id, cid, llm, "qwen3.6:35b", lambda u, t, w: usage.append(u))
    assert brief == {"text": "Three new accounts share one phone.", "source": "model", "model": "qwen3.6:35b"}
    assert orch.load_state(st.run_id).briefs[cid]["source"] == "model"
    types = _events(st.run_id)
    assert types.count("ai_delta") >= 2 and types[-1] == "ai_done"
    assert usage == [{"prompt_tokens": 120, "completion_tokens": 30}]


def test_model_sees_tokens_and_bands_never_raw_identifiers():
    st = _run()
    llm = FakeStreamLLM(["ok"])
    for p in st.patterns:
        orch.stream_brief(st.run_id, p["cluster_id"], llm, "m")
    prompts = " ".join(m["content"] for call in llm.calls for m in call)
    for raw in orch._DATA["raw"].values():
        for v in (raw["account_id"], raw["merchant"], raw["device_id"], raw["ip"], raw["beneficiary"]):
            assert not v or v not in prompts, v
    assert "travel notice" in prompts  # counter-evidence reaches the model


def test_model_failure_falls_back_and_says_so():
    st = _run()
    cid = st.patterns[0]["cluster_id"]
    brief = orch.stream_brief(st.run_id, cid, FakeStreamLLM([], fail=True), "m")
    assert brief["source"] == "rules" and brief["model"] is None and brief["text"]
    assert "ai_error" in _events(st.run_id)


def test_no_model_configured_is_rules_only():
    st = _run()
    brief = orch.stream_brief(st.run_id, st.patterns[1]["cluster_id"], None, "m")
    assert brief["source"] == "rules"


def test_llm_client_stream_chat_relays_content_and_usage():
    """stream_chat against a fake OpenAI client: content deltas, reasoning kept apart, usage last."""
    client = LLMClient(Settings.load())

    def chunk(content=None, reasoning=None, usage=None, choices=True):
        delta = SimpleNamespace(content=content, reasoning=reasoning)
        return SimpleNamespace(model="qwen3.6:35b", usage=usage,
                               choices=[SimpleNamespace(delta=delta)] if choices else [])

    sent = {}

    def create(**params):
        sent.update(params)
        return iter([chunk(reasoning="hmm"), chunk("Hello "), chunk("there."),
                     chunk(choices=False, usage=SimpleNamespace(prompt_tokens=9, completion_tokens=3))])

    client._client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    out = list(client.stream_chat([{"role": "user", "content": "x"}], thinking=False))
    assert [o["text"] for o in out if o["type"] == "content"] == ["Hello ", "there."]
    assert out[-1] == {"type": "done", "usage": {"prompt_tokens": 9, "completion_tokens": 3}, "model": "qwen3.6:35b"}
    assert sent["stream"] is True and sent["stream_options"] == {"include_usage": True}
    assert sent["extra_body"] == {"reasoning_effort": "none"}
