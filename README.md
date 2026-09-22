# Dental Insurance Eligibility Verification Agent

[![CI](https://github.com/SimantaAhmed/DentalInsuranceAI/actions/workflows/ci.yml/badge.svg)](https://github.com/SimantaAhmed/DentalInsuranceAI/actions/workflows/ci.yml)

An agent that checks dental insurance eligibility from a free-text request by
front-desk staff, such as "verify member 884521 with NWD001 for a D1110
cleaning on 2026-07-10". It extracts the fields, runs a rule-based eligibility
check against payer data, and writes a short verification note.

Built with LangGraph (workflow) and LangChain with Claude (language steps).

## Design

```
extract_request --> verify_eligibility --> summarize --> END
       |
       +-- (missing info) --> request_info --> END
```

The LLM never decides coverage. It does two language jobs:

1. **Extract** the payer, member, procedure code, service date and tooth
   number from the request. If its reply isn't valid JSON, the regex
   extractor is used instead.
2. **Rephrase** the verification note. The note is first built from the
   verdict by code; the LLM's rewrite is only used if every dollar amount and
   percentage in it matches the verdict. Otherwise the code-built note is
   shown.

All eligibility logic is plain Python in `agent/tools.py`.

## What it checks

- Member exists and coverage is active **on the service date** (a visit before
  a termination date still counts as covered)
- Procedure category (preventive / basic / major) from the CDT code
- Waiting periods by category, counted in whole months
- Frequency limits from the member's history: per calendar year
  ("2 per calendar year"), rolling windows ("1 per 6 months"), and per tooth
  ("1 per tooth per 60 months"; asks for the tooth number if it's missing)
- Coinsurance, remaining annual maximum, remaining deductible

If no service date is given, it checks for today and says so in the note.

## Run it

```bash
pip install -r requirements.txt
```

```bash
python main.py "Verify member id 884521 with NWD001 for a D1110 cleaning on 2026-07-10"
```

With `ANTHROPIC_API_KEY` set, extraction and the note use Claude
(`claude-sonnet-5`). Without it, a regex extractor (ISO dates, "today",
"tomorrow") and the code-built note are used, so everything runs offline.

```bash
pytest -q
```

Tests always run offline, even if an API key is set, and cover each rule plus
the LLM fallbacks (using a scripted fake model).

## Data

`data/mock_payer_db.json` stands in for a real-time eligibility service (in
production, an X12 270/271 transaction or a payer API). Everything in it is
fictional: two payers (Northwind Dental and Harbourview Dental), two plans and
three members covering an active member with claim history, a new member
inside a waiting period, and a terminated member.

## Limitations

- One procedure per request.
- Deductible is reported, not applied to a cost estimate.
- The regex fallback only understands ISO dates, "today" and "tomorrow";
  vaguer dates need the LLM path.

## License

MIT. See [LICENSE](LICENSE).
