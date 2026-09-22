import pytest


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    """Never call the real API from tests, even if a key is set in the shell."""
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
