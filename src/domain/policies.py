"""
Pure e-commerce business rules — zero dependency on audio, S2S, or HTTP.
All policy decisions are deterministic functions of data only.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from enum import Enum
from typing import Optional


class OrderStatus(str, Enum):
    PROCESSING = "processing"
    SHIPPED = "shipped"
    OUT_FOR_DELIVERY = "out_for_delivery"
    DELIVERED = "delivered"
    CANCELLED = "cancelled"
    RETURNED = "returned"
    RETURN_REQUESTED = "return_requested"


class PolicyResult:
    __slots__ = ("allowed", "reason")

    def __init__(self, allowed: bool, reason: str = "") -> None:
        self.allowed = allowed
        self.reason = reason

    def __bool__(self) -> bool:
        return self.allowed

    def __repr__(self) -> str:
        return f"PolicyResult(allowed={self.allowed}, reason={self.reason!r})"


# ── Return Policy ─────────────────────────────────────────────────────────────

RETURN_WINDOW_DAYS = 7          # days after delivery
NON_RETURNABLE_CATEGORIES = {"consumables", "digital", "perishables", "intimate_apparel"}


def can_return_order(
    *,
    order_status: str,
    delivered_at: Optional[datetime],
    product_category: str,
    already_return_requested: bool,
) -> PolicyResult:
    """Return True iff an order is eligible for a return/refund request."""
    if order_status != OrderStatus.DELIVERED:
        return PolicyResult(False, f"Order is {order_status}, not yet delivered.")
    if already_return_requested:
        return PolicyResult(False, "A return has already been requested for this order.")
    if product_category.lower() in NON_RETURNABLE_CATEGORIES:
        return PolicyResult(False, f"'{product_category}' items are non-returnable per policy.")
    if delivered_at is None:
        return PolicyResult(False, "Delivery date unknown; cannot verify return window.")
    cutoff = delivered_at + timedelta(days=RETURN_WINDOW_DAYS)
    now = datetime.now(timezone.utc)
    if now > cutoff:
        days_late = (now - cutoff).days
        return PolicyResult(
            False,
            f"Return window closed {days_late} day(s) ago (window: {RETURN_WINDOW_DAYS} days after delivery).",
        )
    days_left = (cutoff - now).days
    return PolicyResult(True, f"Eligible. {days_left} day(s) remaining in return window.")


# ── Cancellation Policy ───────────────────────────────────────────────────────

CANCELLABLE_STATUSES = {OrderStatus.PROCESSING}


def can_cancel_order(*, order_status: str) -> PolicyResult:
    """Return True iff an unshipped order may be cancelled."""
    if order_status in CANCELLABLE_STATUSES:
        return PolicyResult(True, "Order is unshipped and eligible for cancellation.")
    return PolicyResult(
        False,
        f"Order cannot be cancelled; current status is '{order_status}'. "
        "Contact support if the item was already shipped.",
    )


# ── Identity Verification ─────────────────────────────────────────────────────

def normalize_spoken_digits(raw: str) -> str:
    """
    Convert spoken digit words / mixed strings to a pure digit string.
    Examples:
        "one zero zero one"  → "1001"
        "ORD-1001"           → "1001"
        "1 0 0 1"            → "1001"
    """
    word_map = {
        "zero": "0", "oh": "0",
        "one": "1", "two": "2", "three": "3", "four": "4", "five": "5",
        "six": "6", "seven": "7", "eight": "8", "nine": "9",
    }
    # Strip common order-ID prefixes (ORD-, #) with a regex so we don't
    # accidentally eat leading characters of spoken words like "one".
    import re as _re
    cleaned = _re.sub(r"^(ORD[-\s]*|#\s*)", "", raw.strip(), flags=_re.IGNORECASE)
    tokens = cleaned.lower().replace("-", " ").split()
    digits: list[str] = []
    for tok in tokens:
        if tok in word_map:
            digits.append(word_map[tok])
        else:
            # Handle pure digit tokens (single or multi-character)
            for ch in tok:
                if ch.isdigit():
                    digits.append(ch)
    return "".join(digits)


def normalize_order_id(raw: str) -> str:
    """Return canonical ORD-XXXX format."""
    digits = normalize_spoken_digits(raw)
    return f"ORD-{digits}" if digits else raw


def verify_identity(
    *,
    order_id: str,
    phone_last4: str,
    stored_phone_last4: str,
) -> PolicyResult:
    """
    Basic verification: Order ID on file + last 4 digits of registered phone.
    In production this should be replaced or augmented with SMS OTP.
    """
    given_digits = normalize_spoken_digits(phone_last4)
    expected_digits = normalize_spoken_digits(stored_phone_last4)
    if len(given_digits) != 4:
        return PolicyResult(False, "Please provide exactly the last 4 digits of your registered phone number.")
    if given_digits != expected_digits:
        return PolicyResult(False, "The phone digits provided do not match our records.")
    return PolicyResult(True, f"Identity verified for order {order_id}.")


# ── Escalation Triggers ───────────────────────────────────────────────────────

ESCALATION_SENTIMENT_THRESHOLD = "frustrated"   # agent passes sentiment string
MAX_UNRESOLVED_TURNS = 4


def should_escalate(
    *,
    sentiment: str,
    unresolved_turns: int,
    explicit_request: bool,
) -> PolicyResult:
    if explicit_request:
        return PolicyResult(True, "Caller explicitly requested human agent.")
    if sentiment.lower() in {"angry", "frustrated", "very_frustrated"}:
        return PolicyResult(True, f"Caller sentiment detected as '{sentiment}'. Escalating.")
    if unresolved_turns >= MAX_UNRESOLVED_TURNS:
        return PolicyResult(True, f"Query unresolved after {unresolved_turns} turns.")
    return PolicyResult(False, "No escalation trigger met.")
