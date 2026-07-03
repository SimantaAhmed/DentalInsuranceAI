"""LangGraph workflow for dental insurance eligibility verification.

Graph shape:

    extract_request --> verify_eligibility --> summarize
          |                                       ^
          +--- (missing info) --> request_info ---+

Design principle: the LLM handles language (parsing a free-text request
from front-desk staff, writing the final summary); deterministic Python
in tools.py handles all eligibility logic and benefit math. The LLM never
decides whether someone is covered — it only explains the verdict.
"""

from __future__ import annotations

import json
import os
import re
from typing import Any, Literal, TypedDict

from langgraph.graph import END, StateGraph

from agent.tools import check_eligibility


class EligibilityState(TypedDict, total=False):
    request_text: str          # raw free-text request from front-desk staff
    payer_id: str
    member_id: str
    procedure_code: str
    service_date: str | None
    missing_fields: list[str]
    verdict: dict[str, Any]    # structured output of check_eligibility
    summary: str               # human-readable verification note


# --------------------------------------------------------------------------
# LLM access — optional. With ANTHROPIC_API_KEY set, extraction and summary
# use Claude; without it, a regex extractor and template summary keep the
# whole pipeline runnable offline (useful for tests and demos).
# --------------------------------------------------------------------------

def _llm():
    if not os.environ.get("ANTHROPIC_API_KEY"):
        return None
    from langchain_anthropic import ChatAnthropic

    return ChatAnthropic(model="claude-sonnet-4-6", max_tokens=800)


EXTRACTION_PROMPT = """Extract eligibility-check fields from this front-desk request.
Respond with ONLY a JSON object, no prose, with keys:
payer_id, member_id, procedure_code, service_date (YYYY-MM-DD or null).
Use null for anything not stated.

Request: {request}"""


def _regex_extract(text: str) -> dict[str, Any]:
    """Offline fallback extractor for the demo/test path."""
    payer = re.search(r"\b(BCD001|DSL002)\b", text)
    member = re.search(r"\bmember\s*(?:id)?\s*[:#]?\s*(\d{6})\b", text, re.I)
    proc = re.search(r"\b(D\d{4})\b", text, re.I)
    svc = re.search(r"\b(\d{4}-\d{2}-\d{2})\b", text)
    return {
        "payer_id": payer.group(1) if payer else None,
        "member_id": member.group(1) if member else None,
        "procedure_code": proc.group(1).upper() if proc else None,
        "service_date": svc.group(1) if svc else None,
    }


# ----------------------------- Graph nodes -------------------------------

def extract_request(state: EligibilityState) -> EligibilityState:
    llm = _llm()
    if llm is not None:
        raw = llm.invoke(
            EXTRACTION_PROMPT.format(request=state["request_text"])
        ).content
        raw = re.sub(r"```json|```", "", raw).strip()
        fields = json.loads(raw)
    else:
        fields = _regex_extract(state["request_text"])

    missing = [
        k for k in ("payer_id", "member_id", "procedure_code") if not fields.get(k)
    ]
    return {**{k: v for k, v in fields.items() if v}, "missing_fields": missing}


def request_info(state: EligibilityState) -> EligibilityState:
    fields = ", ".join(state["missing_fields"])
    return {
        "summary": (
            "Cannot verify eligibility yet — the following required "
            f"information is missing from the request: {fields}. "
            "Please provide it and resubmit."
        )
    }


def verify_eligibility(state: EligibilityState) -> EligibilityState:
    verdict = check_eligibility(
        payer_id=state["payer_id"],
        member_id=state["member_id"],
        procedure_code=state["procedure_code"],
        service_date=state.get("service_date"),
    )
    return {"verdict": verdict}


SUMMARY_PROMPT = """You are writing an eligibility verification note for dental
front-desk staff. Summarize this structured verdict in 3-5 clear sentences.
State plainly whether the procedure is covered, the coverage percent, remaining
annual maximum, deductible remaining, and any issues. Do not invent numbers.

Verdict JSON: {verdict}"""


def summarize(state: EligibilityState) -> EligibilityState:
    verdict = state["verdict"]
    llm = _llm()
    if llm is not None:
        text = llm.invoke(SUMMARY_PROMPT.format(verdict=json.dumps(verdict))).content
        return {"summary": text}

    # Offline template summary
    if not verdict.get("eligible"):
        reason = verdict.get("reason") or "; ".join(verdict.get("issues", []))
        return {"summary": f"NOT ELIGIBLE — {reason}. Details: {json.dumps(verdict)}"}
    return {
        "summary": (
            f"ELIGIBLE — {verdict['member_name']} is covered under "
            f"{verdict['plan_name']} for {verdict['procedure']['description']} "
            f"({verdict['procedure']['procedure_code']}) at "
            f"{verdict['coverage_percent']}% coinsurance. "
            f"Annual maximum remaining: ${verdict['annual_maximum_remaining']:.2f}; "
            f"deductible remaining: ${verdict['deductible_remaining']:.2f}."
            + (f" Notes: {'; '.join(verdict['issues'])}" if verdict["issues"] else "")
        )
    }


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
