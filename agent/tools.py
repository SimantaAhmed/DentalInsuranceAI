"""Deterministic tools for eligibility verification.

Everything the LLM should NOT be trusted to invent — member lookups,
benefit math, waiting-period checks — lives here as plain Python so the
agent's answers stay grounded in the payer data.

In production these functions would call a real-time eligibility
clearinghouse (e.g. an X12 270/271 transaction) instead of a JSON file.
"""

from __future__ import annotations

import json
from datetime import date, datetime
from pathlib import Path
from typing import Any

DB_PATH = Path(__file__).resolve().parent.parent / "data" / "mock_payer_db.json"


def _load_db() -> dict[str, Any]:
    with open(DB_PATH) as f:
        return json.load(f)


def lookup_member(payer_id: str, member_id: str) -> dict[str, Any]:
    """Fetch a member record. Returns {"found": False} if unknown."""
    db = _load_db()
    member = db["members"].get(f"{payer_id}-{member_id}")
    if member is None:
        return {"found": False, "payer_id": payer_id, "member_id": member_id}
    return {"found": True, **member}


def get_plan(payer_id: str, plan_code: str) -> dict[str, Any] | None:
    db = _load_db()
    for payer in db["payers"].values():
        if payer["payer_id"] == payer_id:
            return payer["plans"].get(plan_code)
    return None


def classify_procedure(procedure_code: str) -> dict[str, Any]:
    db = _load_db()
    info = db["procedure_categories"].get(procedure_code.upper())
    if info is None:
        return {"known": False, "procedure_code": procedure_code}
    return {"known": True, "procedure_code": procedure_code.upper(), **info}


def _months_between(start: date, end: date) -> int:
    return (end.year - start.year) * 12 + (end.month - start.month)


def check_eligibility(
    payer_id: str,
    member_id: str,
    procedure_code: str,
    service_date: str | None = None,
) -> dict[str, Any]:
    """Run the full deterministic eligibility check for one procedure.

    Returns a structured verdict the LLM summarizes but cannot alter:
    coverage status, estimated coinsurance, remaining annual maximum,
    deductible position, waiting-period and frequency-limit flags.
    """
    svc_date = (
        datetime.strptime(service_date, "%Y-%m-%d").date()
        if service_date
        else date.today()
    )

    member = lookup_member(payer_id, member_id)
    if not member["found"]:
        return {"eligible": False, "reason": "member_not_found", "member": member}

    issues: list[str] = []

    # Coverage window
    effective = datetime.strptime(member["effective_date"], "%Y-%m-%d").date()
    termination = (
        datetime.strptime(member["termination_date"], "%Y-%m-%d").date()
        if member["termination_date"]
        else None
    )
    if member["status"] != "active" or (termination and svc_date > termination):
        return {
            "eligible": False,
            "reason": "coverage_inactive",
            "status": member["status"],
            "termination_date": member["termination_date"],
        }
    if svc_date < effective:
        return {
            "eligible": False,
            "reason": "before_effective_date",
            "effective_date": member["effective_date"],
        }

    # Procedure classification
    proc = classify_procedure(procedure_code)
    if not proc["known"]:
        return {"eligible": False, "reason": "unknown_procedure_code", "procedure": proc}
    category = proc["category"]

    plan = get_plan(payer_id, member["plan_code"])
    if plan is None:
        return {"eligible": False, "reason": "plan_not_found"}

    # Waiting period
    waiting = plan["waiting_periods_months"].get(category, 0)
    months_enrolled = _months_between(effective, svc_date)
    waiting_satisfied = months_enrolled >= waiting
    if not waiting_satisfied:
        issues.append(
            f"{waiting}-month waiting period for {category} services not met "
            f"(enrolled {months_enrolled} months)"
        )

    # Frequency limit (informational flag based on history)
    freq_rule = plan["frequency_limits"].get(proc["procedure_code"])
    prior_this_year = [
        h
        for h in member["history"]
        if h["code"] == proc["procedure_code"]
        and datetime.strptime(h["date"], "%Y-%m-%d").year == svc_date.year
    ]
    if freq_rule and "per calendar year" in freq_rule:
        allowed = int(freq_rule.split(" ")[0])
        if len(prior_this_year) >= allowed:
            issues.append(
                f"Frequency limit reached: {freq_rule} "
                f"({len(prior_this_year)} already on file this year)"
            )

    coinsurance_pct = plan["coverage"].get(category, 0)
    remaining_max = plan["annual_maximum"] - member["annual_maximum_used"]
    deductible_remaining = max(plan["deductible"] - member["deductible_met"], 0.0)

    return {
        "eligible": waiting_satisfied and not issues,
        "member_name": f'{member["first_name"]} {member["last_name"]}',
        "plan_name": plan["plan_name"],
        "procedure": proc,
        "coverage_percent": coinsurance_pct,
        "annual_maximum": plan["annual_maximum"],
        "annual_maximum_remaining": round(remaining_max, 2),
        "deductible_remaining": round(deductible_remaining, 2),
        "frequency_rule": freq_rule,
        "issues": issues,
        "service_date": svc_date.isoformat(),
    }
