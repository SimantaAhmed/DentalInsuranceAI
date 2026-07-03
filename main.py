"""CLI entrypoint: python main.py "<free-text eligibility request>" """

import sys

from agent.graph import build_graph


def run(request_text: str) -> str:
    app = build_graph()
    result = app.invoke({"request_text": request_text})
    return result["summary"]


if __name__ == "__main__":
    text = " ".join(sys.argv[1:]) or (
        "Please verify eligibility for member id 884521 with BCD001 "
        "for a D1110 cleaning on 2026-07-10."
    )
    print(run(text))
