"""Full graph runs, offline and with a fake LLM."""

from langchain_core.messages import AIMessage

import agent.graph as graph
from agent.graph import amounts_match, build_graph


class FakeLLM:
    """Returns canned replies in order, like a scripted ChatAnthropic."""

    def __init__(self, *replies):
        self.replies = list(replies)

    def invoke(self, prompt):
        return AIMessage(content=self.replies.pop(0))


def run(text):
    return build_graph().invoke({"request_text": text})


def test_end_to_end_offline():
    out = run("Verify member id 884521, payer NWD001, D1110 on 2026-07-10.")
    assert out["verdict"]["eligible"] is True
    assert out["summary"].startswith("ELIGIBLE")
    assert out["summary_source"] == "template"


def test_missing_fields_path():
    out = run("Can you check a cleaning for Jordan?")
    assert "missing" in out["summary"]
    assert "verdict" not in out


def test_no_date_is_stated_in_note():
    out = run("Verify member 884521 with NWD001 for a D0120 exam")
    assert "No service date was given" in out["summary"]


def test_tooth_number_is_extracted():
    out = run("Member 884521, NWD001, crown D2740 on tooth #14, 2026-07-10")
    assert out["verdict"]["tooth"] == "14"
    assert out["verdict"]["eligible"] is False


def test_bad_llm_json_falls_back_to_regex(monkeypatch):
    fake = FakeLLM("Sure! The member is 884521.", "unused")
    monkeypatch.setattr(graph, "_llm", lambda: fake)
    out = run("Verify member id 884521, payer NWD001, D1110 on 2026-07-10.")
    assert out["verdict"]["eligible"] is True


def test_llm_note_used_when_numbers_match(monkeypatch):
    fields = '{"payer_id": "NWD001", "member_id": "884521", "procedure_code": "D1110", "service_date": "2026-07-10", "tooth": null}'
    note = "Jordan is covered at 100% for a cleaning. $1180.00 of the annual maximum remains and the $0.00 deductible is met."
    fake = FakeLLM(fields, note)
    monkeypatch.setattr(graph, "_llm", lambda: fake)
    out = run("anything")
    assert out["summary_source"] == "llm"
    assert out["summary"] == note


def test_llm_note_rejected_when_a_number_changes(monkeypatch):
    fields = '{"payer_id": "NWD001", "member_id": "884521", "procedure_code": "D1110", "service_date": "2026-07-10", "tooth": null}'
    wrong = "Jordan is covered at 80% with $1,400.00 remaining."
    fake = FakeLLM(fields, wrong)
    monkeypatch.setattr(graph, "_llm", lambda: fake)
    out = run("anything")
    assert out["summary_source"] == "template"
    assert "$1180.00" in out["summary"]


def test_amounts_match_handles_commas():
    verdict = {"annual_maximum": 1500.0, "annual_maximum_remaining": 1180.0,
               "deductible_remaining": 0.0, "coverage_percent": 100}
    assert amounts_match("$1,180.00 left, covered at 100%", verdict)
    assert not amounts_match("$1,200 left", verdict)
