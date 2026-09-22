"""Deterministic tools for eligibility verification.

Everything the LLM should NOT be trusted to invent (member lookups, benefit
math, waiting periods, frequency limits) lives here as plain Python so the
agent's answers stay grounded in the payer data.

In production these functions would call a real-time eligibility
clearinghouse (e.g. an X12 270/271 transaction) instead of a JSON file.
"""

from __future__ import annotations

import calendar
import json
from datetime import date, datetime
from pathlib import Path
from typing import Any

DB_PATH = Path(__file__).resolve().parent.parent / "data" / "mock_payer_db.json"


def _load_db() -> dict[str, Any]:
    with open(DB_PATH) as f:
        return json.load(f)


def _parse(d: str) -> date:
    return datetime.strptime(d, "%Y-%m-%d").date()


def lookup_member(payer_id: str, member_id: str) -> dict[str, Any]:
    """Fetch a member record. Returns {"found": False} if unknown."""
    member = _load_db()["members"].get(f"{payer_id}-{member_id}")
    if member is None:
        return {"found": False, "payer_id": payer_id, "member_id": member_id}
    return {"found": True, **member}


def get_plan(payer_id: str, plan_code: str) -> dict[str, Any] | None:
    payer = _load_db()["payers"].get(payer_id)
    return payer["plans"].get(plan_code) if payer else None


def classify_procedure(procedure_code: str) -> dict[str, Any]:
    info = _load_db()["procedure_categories"].get(procedure_code.upper())
    if info is None:
        return {"known": False, "procedure_code": procedure_code}
    return {"known": True, "procedure_code": procedure_code.upper(), **info}


def add_months(d: date, months: int) -> date:
    """Shift a date by whole months, clamping to the end of shorter months."""
    total = d.year * 12 + (d.month - 1) + months
    year, month = divmod(total, 12)
    month += 1
    return date(year, month, min(d.day, calendar.monthrange(year, month)[1]))


def months_enrolled(effective: date, on: date) -> int:
    """Whole months of coverage completed between two dates."""
    months = (on.year - effective.year) * 12 + (on.month - effective.month)
    if on.day < effective.day:
        months -= 1
    return max(months, 0)


def describe_rule(rule: dict[str, Any]) -> str:
    tooth = " per tooth" if rule.get("per_tooth") else ""
    if rule["per"] == "calendar_year":
        return f"{rule['max']}{tooth} per calendar year"
    return f"{rule['max']}{tooth} per {rule['months']} months"


def check_frequency(
    rule: dict[str, Any],
    history: list[dict[str, Any]],
    procedure_code: str,
    service_date: date,
    tooth: str | None,
) -> str | None:
    """Return an issue string if the limit blocks this service, else None."""
    if rule.get("per_tooth") and not tooth:
        return f"Tooth number needed to check the {describe_rule(rule)} limit"

    def in_window(d: date) -> bool:
        if d > service_date:
            return False
        if rule["per"] == "calendar_year":
            return d.year == service_date.year
        # A service `months` or more after the last one is allowed again.
        return d > add_months(service_date, -rule["months"])

    prior = [
        h for h in history
        if h["code"] == procedure_code
        and in_window(_parse(h["date"]))
        and (not rule.get("per_tooth") or h.get("tooth") == tooth)
    ]
    if len(prior) >= rule["max"]:
        last = max(_parse(h["date"]) for h in prior)
        return (
            f"Frequency limit reached: {describe_rule(rule)} "
            f"(last on file {last.isoformat()})"
        )
    return None


def check_eligibility(
    payer_id: str,
    member_id: str,
    procedure_code: str,
    service_date: str | None = None,
    tooth: str | None = None,
) -> dict[str, Any]:
    """Run the full deterministic eligibility check for one procedure.

    Returns a structured verdict the LLM may rephrase but cannot change:
    coverage status, coinsurance, remaining annual maximum, deductible
    position, waiting-period and frequency-limit issues.
    """
    date_assumed = service_date is None
    svc_date = date.today() if date_assumed else _parse(service_date)
    base = {"service_date": svc_date.isoformat(), "service_date_assumed": date_assumed}

    member = lookup_member(payer_id, member_id)
    if not member["found"]:
        return {**base, "eligible": False, "reason": "member_not_found", "member": member}

    # Coverage window, judged on the service date (not today's status), so a
    # visit before the termination date still checks as covered.
    effective = _parse(member["effective_date"])
    termination = _parse(member["termination_date"]) if member["termination_date"] else None
    if svc_date < effective:
        return {**base, "eligible": False, "reason": "before_effective_date",
                "effective_date": member["effective_date"]}
    if (termination and svc_date > termination) or (
        member["status"] != "active" and termination is None
    ):
        return {**base, "eligible": False, "reason": "coverage_inactive",
                "status": member["status"], "termination_date": member["termination_date"]}

    proc = classify_procedure(procedure_code)
    if not proc["known"]:
        return {**base, "eligible": False, "reason": "unknown_procedure_code", "procedure": proc}
    category = proc["category"]

    plan = get_plan(payer_id, member["plan_code"])
    if plan is None:
        return {**base, "eligible": False, "reason": "plan_not_found"}

    issues: list[str] = []

    waiting = plan["waiting_periods_months"].get(category, 0)
    enrolled = months_enrolled(effective, svc_date)
    if enrolled < waiting:
        issues.append(
            f"{waiting}-month waiting period for {category} services not met "
            f"(enrolled {enrolled} months)"
        )

    rule = plan["frequency_limits"].get(proc["procedure_code"])
    if rule:
        issue = check_frequency(rule, member["history"], proc["procedure_code"], svc_date, tooth)
        if issue:
            issues.append(issue)

    coinsurance_pct = plan["coverage"].get(category)
    if not coinsurance_pct:
        issues.append(f"Plan does not cover {category} services")
        coinsurance_pct = 0

    return {
        **base,
        "eligible": not issues,
        "member_name": f'{member["first_name"]} {member["last_name"]}',
        "plan_name": plan["plan_name"],
        "procedure": proc,
        "tooth": tooth,
        "coverage_percent": coinsurance_pct,
        "annual_maximum": plan["annual_maximum"],
        "annual_maximum_remaining": round(max(plan["annual_maximum"] - member["annual_maximum_used"], 0.0), 2),
        "deductible_remaining": round(max(plan["deductible"] - member["deductible_met"], 0.0), 2),
        "frequency_rule": describe_rule(rule) if rule else None,
        "issues": issues,
    }
