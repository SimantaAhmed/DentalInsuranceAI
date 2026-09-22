"""Deterministic eligibility rules."""

from agent.tools import add_months, check_eligibility, months_enrolled
from datetime import date


# ---- coverage window ------------------------------------------------------

def test_active_member_preventive_covered():
    v = check_eligibility("HBV002", "115090", "D0120", "2026-07-01")
    assert v["eligible"] is True
    assert v["coverage_percent"] == 100
    assert v["annual_maximum_remaining"] == 1000.0


def test_terminated_member_rejected_after_termination():
    v = check_eligibility("NWD001", "772301", "D1110", "2026-07-01")
    assert v["eligible"] is False
    assert v["reason"] == "coverage_inactive"


def test_terminated_member_covered_before_termination():
    # Coverage ended 2026-03-31; a February visit was still covered.
    v = check_eligibility("NWD001", "772301", "D1110", "2026-02-01")
    assert v["eligible"] is True


def test_before_effective_date():
    v = check_eligibility("HBV002", "115090", "D0120", "2026-04-15")
    assert v["reason"] == "before_effective_date"


def test_unknown_member():
    v = check_eligibility("NWD001", "000000", "D0120")
    assert v["eligible"] is False
    assert v["reason"] == "member_not_found"


def test_missing_service_date_is_flagged():
    v = check_eligibility("NWD001", "884521", "D0120")
    assert v["service_date_assumed"] is True
    assert v["service_date"] == date.today().isoformat()


# ---- waiting periods ------------------------------------------------------

def test_waiting_period_blocks_major():
    # Enrolled 2026-05-01; 12-month major waiting period not met.
    v = check_eligibility("HBV002", "115090", "D2740", "2026-07-01", tooth="3")
    assert v["eligible"] is False
    assert any("waiting period" in i for i in v["issues"])


def test_months_enrolled_counts_whole_months():
    assert months_enrolled(date(2026, 1, 31), date(2026, 2, 1)) == 0
    assert months_enrolled(date(2026, 1, 15), date(2027, 1, 15)) == 12


# ---- frequency limits -----------------------------------------------------

def test_calendar_year_limit_allows_second_cleaning():
    # 2 per calendar year, 1 already on file in 2026.
    v = check_eligibility("NWD001", "884521", "D1110", "2026-07-10")
    assert v["eligible"] is True


def test_calendar_year_limit_reached(monkeypatch):
    import agent.tools as tools
    db = tools._load_db()
    db["members"]["NWD001-884521"]["history"].append({"code": "D1110", "date": "2026-06-01"})
    monkeypatch.setattr(tools, "_load_db", lambda: db)
    v = check_eligibility("NWD001", "884521", "D1110", "2026-07-10")
    assert v["eligible"] is False
    assert any("2 per calendar year" in i for i in v["issues"])


def test_calendar_year_limit_resets_in_new_year(monkeypatch):
    import agent.tools as tools
    db = tools._load_db()
    db["members"]["NWD001-884521"]["history"].append({"code": "D1110", "date": "2026-06-01"})
    monkeypatch.setattr(tools, "_load_db", lambda: db)
    assert check_eligibility("NWD001", "884521", "D1110", "2027-01-02")["eligible"] is True


def test_six_month_limit_blocks_early_cleaning():
    # Cleaning on file 2026-06-01; plan allows 1 per 6 months.
    v = check_eligibility("HBV002", "115090", "D1110", "2026-07-01")
    assert v["eligible"] is False
    assert any("1 per 6 months" in i for i in v["issues"])


def test_six_month_limit_allows_cleaning_after_window():
    v = check_eligibility("HBV002", "115090", "D1110", "2026-12-01")
    assert v["eligible"] is True


def test_per_tooth_limit_blocks_same_tooth():
    # Crown on tooth 14 in 2025-06; 1 per tooth per 60 months.
    v = check_eligibility("NWD001", "884521", "D2740", "2026-07-10", tooth="14")
    assert v["eligible"] is False
    assert any("per tooth" in i for i in v["issues"])


def test_per_tooth_limit_allows_other_tooth():
    v = check_eligibility("NWD001", "884521", "D2740", "2026-07-10", tooth="3")
    assert v["eligible"] is True
    assert v["coverage_percent"] == 50


def test_per_tooth_limit_needs_tooth_number():
    v = check_eligibility("NWD001", "884521", "D2740", "2026-07-10")
    assert v["eligible"] is False
    assert any("Tooth number needed" in i for i in v["issues"])


def test_add_months_clamps_month_end():
    assert add_months(date(2026, 8, 31), -6) == date(2026, 2, 28)
