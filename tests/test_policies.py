"""
Unit tests for all pure business-logic policy functions.
No I/O, no S2S providers, no network calls.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest

from src.domain.policies import (
    can_cancel_order,
    can_return_order,
    normalize_order_id,
    normalize_spoken_digits,
    should_escalate,
    verify_identity,
)


# ── normalize_spoken_digits ───────────────────────────────────────────────────

@pytest.mark.parametrize("raw,expected", [
    ("one zero zero one",   "1001"),
    ("1 0 0 1",             "1001"),
    ("ORD-1001",            "1001"),
    ("1234",                "1234"),
    ("nine eight seven six","9876"),
    ("oh oh one two",       "0012"),
    ("zero",                "0"),
    ("",                    ""),
])
def test_normalize_digits(raw, expected):
    assert normalize_spoken_digits(raw) == expected


def test_normalize_order_id():
    assert normalize_order_id("one zero zero one") == "ORD-1001"
    assert normalize_order_id("ORD-1001") == "ORD-1001"


# ── verify_identity ───────────────────────────────────────────────────────────

def test_verify_identity_pass():
    result = verify_identity(order_id="ORD-1001", phone_last4="1234", stored_phone_last4="1234")
    assert result.allowed

def test_verify_identity_fail_wrong_digits():
    result = verify_identity(order_id="ORD-1001", phone_last4="9999", stored_phone_last4="1234")
    assert not result.allowed

def test_verify_identity_spoken_digits():
    result = verify_identity(
        order_id="ORD-1001",
        phone_last4="one two three four",
        stored_phone_last4="1234",
    )
    assert result.allowed

def test_verify_identity_bad_length():
    result = verify_identity(order_id="ORD-1001", phone_last4="12", stored_phone_last4="1234")
    assert not result.allowed


# ── can_return_order ──────────────────────────────────────────────────────────

_NOW = datetime.now(timezone.utc)
_RECENT_DELIVERY = _NOW - timedelta(days=3)
_OLD_DELIVERY    = _NOW - timedelta(days=10)

def test_return_eligible():
    r = can_return_order(
        order_status="delivered",
        delivered_at=_RECENT_DELIVERY,
        product_category="electronics",
        already_return_requested=False,
    )
    assert r.allowed

def test_return_outside_window():
    r = can_return_order(
        order_status="delivered",
        delivered_at=_OLD_DELIVERY,
        product_category="electronics",
        already_return_requested=False,
    )
    assert not r.allowed
    assert "closed" in r.reason

def test_return_non_returnable_category():
    r = can_return_order(
        order_status="delivered",
        delivered_at=_RECENT_DELIVERY,
        product_category="consumables",
        already_return_requested=False,
    )
    assert not r.allowed

def test_return_already_requested():
    r = can_return_order(
        order_status="delivered",
        delivered_at=_RECENT_DELIVERY,
        product_category="electronics",
        already_return_requested=True,
    )
    assert not r.allowed

def test_return_not_delivered():
    r = can_return_order(
        order_status="shipped",
        delivered_at=None,
        product_category="electronics",
        already_return_requested=False,
    )
    assert not r.allowed


# ── can_cancel_order ──────────────────────────────────────────────────────────

def test_cancel_processing():
    r = can_cancel_order(order_status="processing")
    assert r.allowed

def test_cancel_shipped_denied():
    r = can_cancel_order(order_status="shipped")
    assert not r.allowed

def test_cancel_delivered_denied():
    r = can_cancel_order(order_status="delivered")
    assert not r.allowed


# ── should_escalate ───────────────────────────────────────────────────────────

def test_escalate_explicit_request():
    r = should_escalate(sentiment="neutral", unresolved_turns=0, explicit_request=True)
    assert r.allowed

def test_escalate_angry_sentiment():
    r = should_escalate(sentiment="angry", unresolved_turns=1, explicit_request=False)
    assert r.allowed

def test_escalate_too_many_turns():
    r = should_escalate(sentiment="neutral", unresolved_turns=5, explicit_request=False)
    assert r.allowed

def test_no_escalate():
    r = should_escalate(sentiment="neutral", unresolved_turns=1, explicit_request=False)
    assert not r.allowed
