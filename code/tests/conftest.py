# tests/conftest.py
import os

import pytest
from pydantic_ai import models

models.ALLOW_MODEL_REQUESTS = False  # a test must never reach a provider
os.environ.setdefault("PYDANTIC_AI_NO_BANNER", "1")


@pytest.fixture(autouse=True)
def no_real_keys(monkeypatch):
    """Tests are hermetic: a developer's .env must not leak in."""
    for name in ("ANTHROPIC_API_KEY", "VOYAGE_API_KEY", "GITHUB_TOKEN",
                 "LOGFIRE_TOKEN"):
        monkeypatch.delenv(name, raising=False)
