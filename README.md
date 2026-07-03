# Dental Insurance Eligibility Verification Agent

An AI agent that automates dental insurance eligibility verification: it takes a free-text request from front-desk staff ("verify member 884521 with BCD001 for a D1110 cleaning next week"), extracts the structured fields, runs a deterministic eligibility check against payer data, and produces a plain-language verification note.

Built with LangGraph for workflow orchestration and LangChain for LLM integration.

## Architecture

```
extract_request ──► verify_eligibility ──► summarize ──► END
       │
       └── (missing info) ──► request_info ──► END
```

The core design decision: **the LLM never decides whether someone is covered.** Language tasks (parsing the free-text request, writing the summary) go to the LLM; all eligibility logic — coverage windows, waiting periods, frequency limits, coinsurance, deductible and annual-maximum math — is deterministic Python in `agent/tools.py`, checked against payer data. The LLM explains the verdict; it cannot alter it. In an insurance context, hallucinated benefit numbers are not an acceptable failure mode.

## What it checks

- Member exists and coverage is active on the service date (effective/termination window)
- Procedure code classification (preventive / basic / major, from CDT codes)
- Plan waiting periods by category (e.g. 12 months for major services)
- Frequency limits against the member's claim history (e.g. 2 cleanings per calendar year)
- Coinsurance percent, remaining annual maximum, and remaining deductible

## Running it

```bash
pip install langgraph langchain-core langchain-anthropic
python main.py "Verify member id 884521 with BCD001 for a D1110 cleaning on 2026-07-10"
```

With `ANTHROPIC_API_KEY` set, extraction and summarization use Claude. Without it, the pipeline falls back to a regex extractor and template summaries, so the full graph runs offline — which is also how the tests run in CI.

```bash
pytest tests/ -q
```

## Data

`data/mock_payer_db.json` stands in for a real-time eligibility clearinghouse (in production, an X12 270/271 transaction or a payer API). It contains two payers, two plans, and three members covering the interesting cases: an active member with claim history, a newly enrolled member inside a waiting period, and a terminated member.

## Possible next steps

- Swap the JSON store for a real clearinghouse/API integration
- Multi-procedure treatment-plan estimates in one request
- Human-in-the-loop confirmation step before writing results to a practice management system
