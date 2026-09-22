"""LangGraph workflow for dental insurance eligibility verification.

Graph shape:

    extract_request --> verify_eligibility --> summarize --> END
          |
          +--- (missing info) --> request_info --> END

The LLM handles language: parsing the front-desk request and phrasing the
final note. Deterministic Python in tools.py makes every eligibility decision
and does all benefit math. The LLM's note is only used if every dollar amount
and percentage in it matches the verdict; otherwise the template note is used.
"""

from __future__ import annotations

import json
import logging
import os
import re
from datetime import date, timedelta
from typing import Any, Literal, TypedDict

from langgraph.graph import END, StateGraph

from agent.tools import check_eligibility

log = logging.getLogger(__name__)

MODEL = "claude-sonnet-5"
REQUIRED_FIELDS = ("payer_id", "member_id", "procedure_code")


class EligibilityState(TypedDict, total=False):
    request_text: str          # raw free-text request from front-desk staff
    payer_id: str
    member_id: str
    procedure_code: str
    service_date: str | None
    tooth: str | None
    missing_fields: list[str]
    verdict: dict[str, Any]    # structured output of check_eligibility
    summary: str               # note shown to staff
    summary_source: str        # "llm" or "template"


# --------------------------------------------------------------------------
# LLM access is optional. With ANTHROPIC_API_KEY set, extraction and the note
# use Claude; without it, a regex extractor and template note keep the whole
# pipeline runnable offline (tests and demos).
# --------------------------------------------------------------------------

def _llm():
    if not os.environ.get("ANTHROPIC_API_KEY"):
        return None
    from langchain_anthropic import ChatAnthropic

    return ChatAnthropic(model=MODEL, max_tokens=16000)


EXTRACTION_PROMPT = """Extract eligibility-check fields from this front-desk request.
Today's date is {today}. Resolve relative dates ("tomorrow", "next Tuesday")
against it. If the request says something vague like "next week" with no
specific day, use null.

Respond with ONLY a JSON object with keys: payer_id, member_id,
procedure_code, service_date (YYYY-MM-DD or null), tooth (tooth number as a
string, or null). Use null for anything not stated.

Request: {request}"""


def _regex_extract(text: str) -> dict[str, Any]:
    """Offline extractor. Understands ISO dates plus "today" and "tomorrow"."""
    payer = re.search(r"\b([A-Z]{3}\d{3})\b", text)
    member = re.search(r"\bmember\s*(?:id)?\s*[:#]?\s*(\d{6})\b", text, re.I)
    proc = re.search(r"\b(D\d{4})\b", text, re.I)
    tooth = re.search(r"\btooth\s*#?\s*(\d{1,2})\b", text, re.I)
    iso = re.search(r"\b(\d{4}-\d{2}-\d{2})\b", text)
    if iso:
        svc = iso.group(1)
    elif re.search(r"\btomorrow\b", text, re.I):
        svc = (date.today() + timedelta(days=1)).isoformat()
    elif re.search(r"\btoday\b", text, re.I):
        svc = date.today().isoformat()
    else:
        svc = None
    return {
        "payer_id": payer.group(1) if payer else None,
        "member_id": member.group(1) if member else None,
        "procedure_code": proc.group(1).upper() if proc else None,
        "service_date": svc,
        "tooth": tooth.group(1) if tooth else None,
    }


def _llm_extract(llm, text: str) -> dict[str, Any] | None:
    """Ask Claude for the fields. Returns None if the reply isn't usable JSON."""
    reply = llm.invoke(
        EXTRACTION_PROMPT.format(today=date.today().isoformat(), request=text)
    ).text
    raw = re.sub(r"```(?:json)?", "", reply).strip()
    try:
        fields = json.loads(raw)
    except json.JSONDecodeError:
        log.warning("LLM extraction was not valid JSON; using regex extractor")
        return None
    if not isinstance(fields, dict):
        return None
    return {k: (str(fields[k]) if fields.get(k) is not None else None)
            for k in ("payer_id", "member_id", "procedure_code", "service_date", "tooth")}


# ----------------------------- Graph nodes -------------------------------

def extract_request(state: EligibilityState) -> EligibilityState:
    llm = _llm()
    fields = _llm_extract(llm, state["request_text"]) if llm else None
    if fields is None:
        fields = _regex_extract(state["request_text"])

    missing = [k for k in REQUIRED_FIELDS if not fields.get(k)]
    return {**{k: v for k, v in fields.items() if v}, "missing_fields": missing}


def request_info(state: EligibilityState) -> EligibilityState:
    fields = ", ".join(state["missing_fields"])
    return {
        "summary": (
            "Cannot verify eligibility yet. The request is missing: "
            f"{fields}. Please provide it and resubmit."
        ),
        "summary_source": "template",
    }


def verify_eligibility(state: EligibilityState) -> EligibilityState:
    verdict = check_eligibility(
        payer_id=state["payer_id"],
        member_id=state["member_id"],
        procedure_code=state["procedure_code"],
        service_date=state.get("service_date"),
        tooth=state.get("tooth"),
    )
    return {"verdict": verdict}


REASONS = {
    "member_not_found": "no member with that ID was found for this payer",
    "coverage_inactive": "coverage was not active on the service date",
    "before_effective_date": "the service date is before coverage starts",
    "unknown_procedure_code": "the procedure code is not recognised",
    "plan_not_found": "the member's plan could not be found",
}


def template_note(verdict: dict[str, Any]) -> str:
    date_note = (
        f" No service date was given, so this was checked for today ({verdict['service_date']})."
        if verdict.get("service_date_assumed") else ""
    )
    if "reason" in verdict:
        return f"NOT ELIGIBLE: {REASONS[verdict['reason']]}.{date_note}"

    proc = verdict["procedure"]
    tooth = f" on tooth {verdict['tooth']}" if verdict.get("tooth") else ""
    head = "ELIGIBLE" if verdict["eligible"] else "NOT ELIGIBLE"
    note = (
        f"{head}: {verdict['member_name']}, {verdict['plan_name']}, "
        f"{proc['description']} ({proc['procedure_code']}){tooth} on {verdict['service_date']}. "
        f"Coverage {verdict['coverage_percent']}%. "
        f"Annual maximum remaining ${verdict['annual_maximum_remaining']:.2f}; "
        f"deductible remaining ${verdict['deductible_remaining']:.2f}."
    )
    if verdict["issues"]:
        note += " Issues: " + "; ".join(verdict["issues"]) + "."
    return note + date_note


SUMMARY_PROMPT = """Rewrite this dental eligibility note for front-desk staff in
3-5 plain sentences. Keep every fact. Do not add, change, or round any dollar
amount or percentage, and do not add information that is not in the note.

Note: {note}"""

_MONEY = re.compile(r"\$\s?([\d,]+(?:\.\d+)?)")
_PERCENT = re.compile(r"(\d+(?:\.\d+)?)\s?%")


def amounts_match(text: str, verdict: dict[str, Any]) -> bool:
    """True if every $ amount and % in `text` is a number from the verdict."""
    money = {round(float(verdict.get(k, -1)), 2) for k in
             ("annual_maximum", "annual_maximum_remaining", "deductible_remaining")}
    percents = {float(verdict.get("coverage_percent", -1))}
    for m in _MONEY.findall(text):
        if round(float(m.replace(",", "")), 2) not in money:
            return False
    return all(float(p) in percents for p in _PERCENT.findall(text))


def summarize(state: EligibilityState) -> EligibilityState:
    verdict = state["verdict"]
    note = template_note(verdict)
    llm = _llm()
    if llm is None:
        return {"summary": note, "summary_source": "template"}

    text = llm.invoke(SUMMARY_PROMPT.format(note=note)).text.strip()
    if text and amounts_match(text, verdict):
        return {"summary": text, "summary_source": "llm"}
    log.warning("LLM note changed a number; using the template note")
    return {"summary": note, "summary_source": "template"}


def _route_after_extract(
    state: EligibilityState,
) -> Literal["request_info", "verify_eligibility"]:
    return "request_info" if state["missing_fields"] else "verify_eligibility"


def build_graph():
    g = StateGraph(EligibilityState)
    g.add_node("extract_request", extract_request)
    g.add_node("request_info", request_info)
    g.add_node("verify_eligibility", verify_eligibility)
    g.add_node("summarize", summarize)

    g.set_entry_point("extract_request")
    g.add_conditional_edges("extract_request", _route_after_extract)
    g.add_edge("verify_eligibility", "summarize")
    g.add_edge("request_info", END)
    g.add_edge("summarize", END)
    return g.compile()
