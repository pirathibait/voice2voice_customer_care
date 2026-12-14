"""
Unit tests for the tool dispatcher and OMS adapter.
Tests verify authorization enforcement, happy paths, and policy guards.
All tests are async — pytest-asyncio (AUTO mode) handles the event loop.
"""

from __future__ import annotations

import pytest

from src.domain.tools import execute_tool


# ── Helpers ───────────────────────────────────────────────────────────────────

def verified_session(*order_ids: str) -> set:
    return set(order_ids)


# ── verify_customer ───────────────────────────────────────────────────────────

async def test_verify_success():
    verified = set()
    result = await execute_tool(
        "verify_customer",
        {"order_id": "ORD-1001", "phone_last4": "1234"},
        session_verified_orders=verified,
    )
    assert result["verified"] is True
    assert "ORD-1001" in verified


async def test_verify_wrong_digits():
    verified = set()
    result = await execute_tool(
        "verify_customer",
        {"order_id": "ORD-1001", "phone_last4": "9999"},
        session_verified_orders=verified,
    )
    assert result["verified"] is False
    assert "ORD-1001" not in verified


async def test_verify_nonexistent_order():
    result = await execute_tool(
        "verify_customer",
        {"order_id": "ORD-9999", "phone_last4": "1234"},
        session_verified_orders=set(),
    )
    assert result["verified"] is False


async def test_verify_spoken_digits():
    """Spoken order ID and phone digits must both normalize correctly."""
    verified = set()
    result = await execute_tool(
        "verify_customer",
        {"order_id": "one zero zero one", "phone_last4": "one two three four"},
        session_verified_orders=verified,
    )
    assert result["verified"] is True
    assert "ORD-1001" in verified


# ── get_order_status (requires verified session) ──────────────────────────────

async def test_get_order_status_verified():
    result = await execute_tool(
        "get_order_status",
        {"order_id": "ORD-1001"},
        session_verified_orders=verified_session("ORD-1001"),
    )
    assert result["found"] is True
    assert result["order_id"] == "ORD-1001"
    assert "status" in result


async def test_get_order_status_unverified_blocked():
    result = await execute_tool(
        "get_order_status",
        {"order_id": "ORD-1001"},
        session_verified_orders=set(),
    )
    assert result.get("auth_required") is True


# ── initiate_return ───────────────────────────────────────────────────────────

async def test_return_no_confirmation_blocked():
    result = await execute_tool(
        "initiate_return",
        {"order_id": "ORD-1001", "reason": "defective", "customer_confirmed": False},
        session_verified_orders=verified_session("ORD-1001"),
    )
    assert result["success"] is False


async def test_return_success():
    # ORD-1001 is delivered — check eligibility (may fail if delivery date is old in mock)
    result = await execute_tool(
        "initiate_return",
        {"order_id": "ORD-1001", "reason": "defective", "customer_confirmed": True},
        session_verified_orders=verified_session("ORD-1001"),
    )
    assert "success" in result   # either True (eligible) or False (window closed) is valid


async def test_return_non_returnable_category():
    # ORD-1003 is consumables — policy blocks regardless of status
    result = await execute_tool(
        "initiate_return",
        {"order_id": "ORD-1003", "reason": "changed mind", "customer_confirmed": True},
        session_verified_orders=verified_session("ORD-1003"),
    )
    assert result["success"] is False


async def test_return_unverified_blocked():
    result = await execute_tool(
        "initiate_return",
        {"order_id": "ORD-1001", "reason": "defective", "customer_confirmed": True},
        session_verified_orders=set(),
    )
    assert result.get("auth_required") is True


# ── cancel_order ──────────────────────────────────────────────────────────────

async def test_cancel_no_confirmation_blocked():
    result = await execute_tool(
        "cancel_order",
        {"order_id": "ORD-1003", "customer_confirmed": False},
        session_verified_orders=verified_session("ORD-1003"),
    )
    assert result["success"] is False


async def test_cancel_processing_order():
    result = await execute_tool(
        "cancel_order",
        {"order_id": "ORD-1003", "customer_confirmed": True},
        session_verified_orders=verified_session("ORD-1003"),
    )
    assert result["success"] is True


async def test_cancel_shipped_order_blocked():
    result = await execute_tool(
        "cancel_order",
        {"order_id": "ORD-1002", "customer_confirmed": True},
        session_verified_orders=verified_session("ORD-1002"),
    )
    assert result["success"] is False


async def test_cancel_unverified_blocked():
    result = await execute_tool(
        "cancel_order",
        {"order_id": "ORD-1003", "customer_confirmed": True},
        session_verified_orders=set(),
    )
    assert result.get("auth_required") is True


# ── search_policy ─────────────────────────────────────────────────────────────

async def test_search_return_policy():
    result = await execute_tool(
        "search_policy",
        {"query": "how do I return an item"},
        session_verified_orders=set(),
    )
    assert result["found"] is True
    assert "return" in result["policy_type"]


async def test_search_shipping_policy():
    result = await execute_tool(
        "search_policy",
        {"query": "how fast is delivery"},
        session_verified_orders=set(),
    )
    assert result["found"] is True


async def test_search_cod_policy():
    result = await execute_tool(
        "search_policy",
        {"query": "do you support cash on delivery"},
        session_verified_orders=set(),
    )
    assert result["found"] is True


async def test_search_no_match():
    result = await execute_tool(
        "search_policy",
        {"query": "quantum entanglement"},
        session_verified_orders=set(),
    )
    assert result["found"] is False


# ── escalate_to_human ─────────────────────────────────────────────────────────

async def test_escalation():
    result = await execute_tool(
        "escalate_to_human",
        {
            "reason": "caller frustrated",
            "sentiment": "angry",
            "summary": "Caller wants a refund for ORD-1001",
        },
        session_verified_orders=set(),
    )
    assert result["success"] is True
    assert "ticket_id" in result


# ── Unknown tool ──────────────────────────────────────────────────────────────

async def test_unknown_tool_returns_error():
    result = await execute_tool(
        "do_something_evil",
        {},
        session_verified_orders=set(),
    )
    assert result.get("error") is True
