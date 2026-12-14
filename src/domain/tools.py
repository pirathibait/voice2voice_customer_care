"""
Tool registry — JSON schemas sent to the S2S provider + server-side execution dispatcher.

The S2S model REQUESTS a tool call; the server ALWAYS executes it here, applying
all authorization checks before touching any data. The model never accesses
the OMS or any backend directly.
"""

from __future__ import annotations

import asyncio
import logging
import time
from typing import Any

from .adapters import oms_client

logger = logging.getLogger(__name__)

# ── Tool JSON Schemas (OpenAI Realtime function_call format) ──────────────────

TOOL_SCHEMAS: list[dict] = [
    {
        "type": "function",
        "name": "verify_customer",
        "description": (
            "Verify the caller's identity using their order ID and the last 4 digits "
            "of their registered phone number. MUST be called before any order action."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "order_id": {
                    "type": "string",
                    "description": "The order ID spoken by the caller, e.g. 'ORD-1001' or 'one zero zero one'.",
                },
                "phone_last4": {
                    "type": "string",
                    "description": "Last 4 digits of the caller's registered phone, spoken aloud.",
                },
            },
            "required": ["order_id", "phone_last4"],
        },
    },
    {
        "type": "function",
        "name": "get_order_status",
        "description": (
            "Get the current status, tracking info, courier name, and delivery ETA "
            "for a verified order. Identity must be verified first."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "order_id": {
                    "type": "string",
                    "description": "The verified order ID.",
                },
            },
            "required": ["order_id"],
        },
    },
    {
        "type": "function",
        "name": "initiate_return",
        "description": (
            "Initiate a return and refund for a delivered order within the return window. "
            "MUST have customer_confirmed=true after the agent reads back the order ID."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "order_id": {"type": "string", "description": "Verified order ID."},
                "reason": {
                    "type": "string",
                    "description": "Reason for return as stated by the caller.",
                },
                "customer_confirmed": {
                    "type": "boolean",
                    "description": "True only after the caller explicitly confirmed the return action.",
                },
            },
            "required": ["order_id", "reason", "customer_confirmed"],
        },
    },
    {
        "type": "function",
        "name": "cancel_order",
        "description": (
            "Cancel an unshipped order. Only works when order status is 'processing'. "
            "MUST have customer_confirmed=true after agent reads back the order ID."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "order_id": {"type": "string", "description": "Verified order ID."},
                "customer_confirmed": {
                    "type": "boolean",
                    "description": "True only after the caller confirmed cancellation.",
                },
            },
            "required": ["order_id", "customer_confirmed"],
        },
    },
    {
        "type": "function",
        "name": "search_policy",
        "description": (
            "Search the approved company FAQ and policy knowledge base. "
            "Use for shipping, payment, warranty, COD, return, and cancellation policy questions."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "Natural language policy question from the caller.",
                },
            },
            "required": ["query"],
        },
    },
    {
        "type": "function",
        "name": "escalate_to_human",
        "description": (
            "Escalate the call to a live human support agent. "
            "Use when: caller is angry/frustrated, issue is unresolvable, or caller asks for a human."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "reason": {
                    "type": "string",
                    "description": "Brief reason for escalation (e.g., 'caller frustrated', 'complex refund claim').",
                },
                "sentiment": {
                    "type": "string",
                    "enum": ["neutral", "frustrated", "angry", "very_frustrated"],
                    "description": "Detected caller sentiment.",
                },
                "summary": {
                    "type": "string",
                    "description": "1-2 sentence call summary to pass to the human agent.",
                },
            },
            "required": ["reason", "sentiment", "summary"],
        },
    },
]


# ── Dispatcher ────────────────────────────────────────────────────────────────

class ToolExecutionError(Exception):
    pass


async def execute_tool(
    name: str,
    arguments: dict[str, Any],
    *,
    session_verified_orders: set[str],
) -> dict[str, Any]:
    """
    Execute a tool request from the S2S model.

    Authorization rules are enforced here, not in the model prompt.
    `session_verified_orders` is the server-side set of order IDs the
    caller has successfully verified in this session.
    """
    t0 = time.monotonic()
    logger.info("tool_start name=%s args=%s", name, arguments)

    try:
        result = await _dispatch(name, arguments, session_verified_orders=session_verified_orders)
    except Exception as exc:
        logger.exception("tool_error name=%s", name)
        result = {
            "error": True,
            "message": "An internal error occurred. Please try again or ask to speak to a human agent.",
            "detail": str(exc),
        }

    elapsed_ms = int((time.monotonic() - t0) * 1000)
    logger.info("tool_done name=%s latency_ms=%d result_keys=%s", name, elapsed_ms, list(result.keys()))
    result["_latency_ms"] = elapsed_ms
    return result


async def _dispatch(
    name: str,
    args: dict[str, Any],
    *,
    session_verified_orders: set[str],
) -> dict[str, Any]:
    loop = asyncio.get_event_loop()

    if name == "verify_customer":
        result = await loop.run_in_executor(
            None, oms_client.verify_customer, args["order_id"], args["phone_last4"]
        )
        if result.get("verified"):
            # Register the verified order in server session state
            from .policies import normalize_order_id
            session_verified_orders.add(normalize_order_id(args["order_id"]))
        return result

    # All tools below require a verified order ─────────────────────────────
    if name in {"get_order_status", "initiate_return", "cancel_order"}:
        from .policies import normalize_order_id
        canonical = normalize_order_id(args.get("order_id", ""))
        if canonical not in session_verified_orders:
            return {
                "error": True,
                "auth_required": True,
                "message": (
                    "I need to verify your identity before accessing order details. "
                    "Could you please provide your order ID and the last 4 digits of your registered phone?"
                ),
            }

    if name == "get_order_status":
        return await loop.run_in_executor(None, oms_client.get_order_status, args["order_id"])

    if name == "initiate_return":
        return await loop.run_in_executor(
            None,
            oms_client.initiate_return,
            args["order_id"],
            args.get("reason", ""),
            args.get("customer_confirmed", False),
        )

    if name == "cancel_order":
        return await loop.run_in_executor(
            None,
            oms_client.cancel_order,
            args["order_id"],
            args.get("customer_confirmed", False),
        )

    if name == "search_policy":
        return await loop.run_in_executor(None, oms_client.search_policy, args["query"])

    if name == "escalate_to_human":
        return await loop.run_in_executor(
            None,
            oms_client.escalate_to_human,
            args.get("reason", ""),
            args.get("sentiment", "neutral"),
            args.get("summary", ""),
        )

    raise ToolExecutionError(f"Unknown tool: {name!r}")
