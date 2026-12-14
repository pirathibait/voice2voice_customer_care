"""
Order Management System (OMS) adapter.
POC: Reads from mock_data.json (in-process, zero latency).
Production: Replace with real HTTP client targeting your OMS REST API.
"""

from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from typing import Any, Optional

from ..policies import (
    OrderStatus,
    can_cancel_order,
    can_return_order,
    normalize_order_id,
    normalize_spoken_digits,
    verify_identity,
)


def _load_mock_db() -> dict:
    here = os.path.dirname(__file__)
    path = os.path.join(here, "mock_data.json")
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


# In-memory mutable state for POC (simulates DB mutations)
_db: dict = _load_mock_db()


# ── Internal helpers ──────────────────────────────────────────────────────────

def _get_order(order_id: str) -> Optional[dict]:
    canonical = normalize_order_id(order_id)
    return _db["orders"].get(canonical)


def _fmt_amount(amount: int, currency: str = "INR") -> str:
    return f"{amount:,} rupees"


def _fmt_date(iso: Optional[str]) -> Optional[str]:
    if not iso:
        return None
    dt = datetime.fromisoformat(iso.rstrip("Z")).replace(tzinfo=timezone.utc)
    # %-d is Linux-only; use lstrip("0") for cross-platform day without leading zero
    return f"{dt.day} {dt.strftime('%B %Y')}"   # e.g. "18 November 2026"


# ── Public API surface (called from tools.py) ─────────────────────────────────

def verify_customer(order_id: str, phone_last4: str) -> dict[str, Any]:
    """
    Verify caller identity. Returns {verified: bool, message: str}.
    Never returns the customer's phone number or personal details.
    """
    canonical = normalize_order_id(order_id)
    given_digits = normalize_spoken_digits(phone_last4)
    order = _get_order(canonical)

    if not order:
        # Generic failure — prevents order enumeration
        return {"verified": False, "message": "We could not find that order. Please double-check the order number."}

    result = verify_identity(
        order_id=canonical,
        phone_last4=given_digits,
        stored_phone_last4=order["phone_last4"],
    )
    if result.allowed:
        return {"verified": True, "message": f"Identity verified for {canonical}."}
    return {"verified": False, "message": "The details provided do not match our records. Please try again."}


def get_order_status(order_id: str) -> dict[str, Any]:
    """Return order status, shipping info and ETA. Caller must be verified first."""
    order = _get_order(order_id)
    if not order:
        return {"found": False, "message": "Order not found."}

    response: dict[str, Any] = {
        "found": True,
        "order_id": order["order_id"],
        "product_name": order["product_name"],
        "quantity": order["quantity"],
        "total_amount": _fmt_amount(order["total_amount"]),
        "status": order["status"],
        "placed_at": _fmt_date(order["placed_at"]),
    }

    if order.get("shipped_at"):
        response["shipped_at"] = _fmt_date(order["shipped_at"])
        response["courier"] = order.get("courier")
        response["tracking_number"] = order.get("tracking_number")

    if order["status"] == OrderStatus.DELIVERED:
        response["delivered_at"] = _fmt_date(order.get("delivered_at"))
    elif order.get("delivery_eta"):
        response["delivery_eta"] = _fmt_date(order["delivery_eta"])

    return response


def initiate_return(order_id: str, reason: str, customer_confirmed: bool) -> dict[str, Any]:
    """Initiate a return/refund after policy check and explicit confirmation."""
    if not customer_confirmed:
        return {"success": False, "message": "Return not initiated — awaiting customer confirmation."}

    canonical = normalize_order_id(order_id)
    order = _get_order(canonical)
    if not order:
        return {"success": False, "message": "Order not found."}

    delivered_at = None
    if order.get("delivered_at"):
        delivered_at = datetime.fromisoformat(order["delivered_at"].rstrip("Z")).replace(tzinfo=timezone.utc)

    result = can_return_order(
        order_status=order["status"],
        delivered_at=delivered_at,
        product_category=order.get("product_category", ""),
        already_return_requested=order.get("return_requested", False),
    )
    if not result.allowed:
        return {"success": False, "message": result.reason}

    # Apply mutation
    _db["orders"][canonical]["return_requested"] = True
    _db["orders"][canonical]["status"] = OrderStatus.RETURN_REQUESTED

    return {
        "success": True,
        "message": (
            f"Return for {canonical} ({order['product_name']}) has been initiated. "
            f"Reason: {reason}. "
            "You will receive a pickup confirmation SMS within 24 hours. "
            f"Refund of {_fmt_amount(order['total_amount'])} will be processed within 5-7 business days."
        ),
        "return_id": f"RET-{canonical.replace('ORD-', '')}",
    }


def cancel_order(order_id: str, customer_confirmed: bool) -> dict[str, Any]:
    """Cancel an unshipped order after policy check and explicit confirmation."""
    if not customer_confirmed:
        return {"success": False, "message": "Cancellation not initiated — awaiting customer confirmation."}

    canonical = normalize_order_id(order_id)
    order = _get_order(canonical)
    if not order:
        return {"success": False, "message": "Order not found."}

    result = can_cancel_order(order_status=order["status"])
    if not result.allowed:
        return {"success": False, "message": result.reason}

    _db["orders"][canonical]["status"] = OrderStatus.CANCELLED

    return {
        "success": True,
        "message": (
            f"Order {canonical} ({order['product_name']}) has been cancelled. "
            f"Refund of {_fmt_amount(order['total_amount'])} will be processed within 3-5 business days "
            "to your original payment method."
        ),
        "cancellation_id": f"CAN-{canonical.replace('ORD-', '')}",
    }


def search_policy(query: str) -> dict[str, Any]:
    """Retrieve policy information from approved knowledge base."""
    q = query.lower()
    policies = _db.get("policies", {})

    # Simple keyword match — replace with vector RAG in production
    scored: list[tuple[int, str, str]] = []
    keyword_map = {
        "return_policy": ["return", "refund", "send back", "exchange"],
        "shipping_policy": ["shipping", "delivery", "ship", "fast", "express", "standard"],
        "payment_policy": ["payment", "pay", "upi", "card", "net banking", "wallet"],
        "cod_policy": ["cod", "cash on delivery", "cash"],
        "warranty_policy": ["warranty", "defective", "repair", "replace", "service center"],
        "cancellation_policy": ["cancel", "cancellation"],
    }
    for key, keywords in keyword_map.items():
        score = sum(1 for kw in keywords if kw in q)
        if score > 0 and key in policies:
            scored.append((score, key, policies[key]))

    if not scored:
        return {
            "found": False,
            "message": "I couldn't find specific information on that. Let me connect you with a human agent.",
        }

    scored.sort(reverse=True)
    top_key, top_text = scored[0][1], scored[0][2]
    return {"found": True, "policy_type": top_key, "content": top_text}


def escalate_to_human(reason: str, sentiment: str, summary: str) -> dict[str, Any]:
    """Create escalation ticket and trigger warm transfer."""
    ticket_id = f"ESC-{int(datetime.now().timestamp()) % 100000:05d}"
    return {
        "success": True,
        "ticket_id": ticket_id,
        "message": "Escalation ticket created. Connecting you to a senior support agent.",
        "estimated_wait_s": 45,
        "summary_captured": bool(summary),
    }
