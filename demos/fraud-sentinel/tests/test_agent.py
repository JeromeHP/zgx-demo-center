import sys

sys.path.insert(0, ".")

from app.orchestrator import build_patterns, open_cluster


class FakeLLM:
    def __init__(self, text):
        self.text = text
        self.calls = []

    def chat(self, messages, thinking=False, **kwargs):
        self.calls.append(messages)
        return FakeResult(self.text)


class FakeResult:
    def __init__(self, content):
        self.content = content
        self.reasoning = ""
        self.tool_calls = []
        self.usage = None
        self.timings = None
        self.model = "test"


def test_build_patterns():
    patterns = build_patterns()
    assert isinstance(patterns, list)
    assert len(patterns) > 0
    kinds = {p["kind"] for p in patterns}
    assert "device_ring" in kinds
    assert "beneficiary_ring" in kinds
    assert "velocity" in kinds


def test_open_cluster_with_llm_summary():
    patterns = build_patterns()
    target = patterns[0]
    llm = FakeLLM("Three accounts share one device, classic ring pattern.")
    detail = open_cluster(target["cluster_id"], llm)
    assert detail is not None
    assert detail["ai_summary"] == "Three accounts share one device, classic ring pattern."
    assert len(detail["members"]) == target["member_count"]
    assert llm.calls, "LLM should have been called"
    prompt = llm.calls[0][-1]["content"]
    assert target["description"] in prompt


def test_open_cluster_fallback_without_llm():
    patterns = build_patterns()
    target = patterns[0]
    detail = open_cluster(target["cluster_id"], None)
    assert detail is not None
    assert detail["ai_summary"] is not None
    assert target["description"] in detail["ai_summary"]
