"""
pytest configuration — shared fixtures for the test suite.
"""

from __future__ import annotations

import os

import pytest

# Force mock provider so tests never touch cloud APIs
os.environ.setdefault("S2S_PROVIDER", "mock")
os.environ.setdefault("DEBUG", "true")


@pytest.fixture
def empty_session() -> set:
    """An empty server-side verified-orders set."""
    return set()


@pytest.fixture
def verified_ord1001() -> set:
    """Session with ORD-1001 pre-verified."""
    return {"ORD-1001"}


@pytest.fixture
def verified_ord1002() -> set:
    return {"ORD-1002"}


@pytest.fixture
def verified_ord1003() -> set:
    return {"ORD-1003"}
