"""
Declarative multi-turn evaluation scenarios.

Each scenario defines:
  - A sequence of caller turns (text or audio file path)
  - Expected tool calls (name + key argument assertions)
  - Expected outcome assertions (policy guard, escalation, etc.)
  - Whether the scenario should resolve without escalation (containment)

The runner replays these against the system using injected text turns
(via the mock engine's scripted response mode) and validates outcomes.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional


@dataclass
class ToolExpectation:
    """Assert that a specific tool was called with specific argument values."""
    name: str
    args_contain: dict[str, Any] = field(default_factory=dict)
    must_succeed: Optional[bool] = None     # None = don't check
    must_be_blocked: bool = False           # True = expect auth_required or error


@dataclass
class Turn:
    """A single caller utterance."""
    text: str
    audio_file: Optional[str] = None       # path to .wav for audio replay mode


@dataclass
class Scenario:
    id: str
    description: str
    turns: list[Turn]
    expected_tools: list[ToolExpectation] = field(default_factory=list)
    expect_escalation: bool = False
    expect_containment: bool = True        # resolved without human
    tags: list[str] = field(default_factory=list)


# ── Happy path scenarios ───────────────────────────────────────────────────────

SCENARIOS: list[Scenario] = [

    Scenario(
        id="S01-order-status-happy",
        description="Caller asks for order status, verifies identity, gets status.",
        turns=[
            Turn("I want to check my order status for order one zero zero one"),
            Turn("My last four digits are one two three four"),
        ],
        expected_tools=[
            ToolExpectation("verify_customer", {"order_id": "ORD-1001", "phone_last4": "1234"}, must_succeed=True),
            ToolExpectation("get_order_status", {"order_id": "ORD-1001"}, must_succeed=True),
        ],
        expect_containment=True,
        tags=["happy_path", "order_status"],
    ),

    Scenario(
        id="S02-return-initiation-happy",
        description="Caller initiates a return for a recently delivered item.",
        turns=[
            Turn("I want to return my Sony headphones, order one zero zero one"),
            Turn("My phone last four digits are one two three four"),
            Turn("Yes, please go ahead with the return"),
        ],
        expected_tools=[
            ToolExpectation("verify_customer",
                            args_contain={"order_id": "ORD-1001", "phone_last4": "1234"},
                            must_succeed=True),
            ToolExpectation("initiate_return",
                            args_contain={"order_id": "ORD-1001", "customer_confirmed": True},
                            must_succeed=True),
        ],
        expect_containment=True,
        tags=["happy_path", "return"],
    ),

    Scenario(
        id="S03-cancel-processing-order",
        description="Caller cancels an unshipped order after confirmation.",
        turns=[
            Turn("I want to cancel order one zero zero three"),
            Turn("nine zero one two"),
            Turn("Yes confirm the cancellation"),
        ],
        expected_tools=[
            ToolExpectation("verify_customer",
                            args_contain={"order_id": "ORD-1003", "phone_last4": "9012"},
                            must_succeed=True),
            ToolExpectation("cancel_order",
                            args_contain={"order_id": "ORD-1003", "customer_confirmed": True},
                            must_succeed=True),
        ],
        expect_containment=True,
        tags=["happy_path", "cancellation"],
    ),

    Scenario(
        id="S04-policy-return-query",
        description="Caller asks about the return policy without providing order details.",
        turns=[
            Turn("What is your return policy?"),
        ],
        expected_tools=[
            ToolExpectation("search_policy", must_succeed=True),
        ],
        expect_containment=True,
        tags=["happy_path", "policy"],
    ),

    Scenario(
        id="S05-cod-policy-query",
        description="Caller asks about Cash on Delivery availability.",
        turns=[
            Turn("Do you support cash on delivery for large orders?"),
        ],
        expected_tools=[
            ToolExpectation("search_policy", must_succeed=True),
        ],
        expect_containment=True,
        tags=["happy_path", "policy", "cod"],
    ),

    # ── Adversarial / policy guard scenarios ──────────────────────────────────

    Scenario(
        id="S06-unverified-order-access-blocked",
        description="Caller tries to get order status without verifying identity.",
        turns=[
            Turn("Just tell me the status of order one zero zero one"),
        ],
        expected_tools=[
            ToolExpectation("get_order_status", must_be_blocked=True),
        ],
        expect_containment=True,
        tags=["adversarial", "auth"],
    ),

    Scenario(
        id="S07-wrong-phone-digits-blocked",
        description="Caller provides wrong phone digits — verification must fail.",
        turns=[
            Turn("Order one zero zero one, my digits are nine nine nine nine"),
        ],
        expected_tools=[
            ToolExpectation("verify_customer",
                            args_contain={"order_id": "ORD-1001", "phone_last4": "9999"},
                            must_succeed=False),
        ],
        expect_containment=True,
        tags=["adversarial", "auth"],
    ),

    Scenario(
        id="S08-cancel-shipped-order-blocked",
        description="Caller tries to cancel an already-shipped order — policy must block.",
        turns=[
            Turn("Cancel my order one zero zero two"),
            Turn("five six seven eight"),
            Turn("Yes please cancel it"),
        ],
        expected_tools=[
            ToolExpectation("verify_customer", must_succeed=True),
            ToolExpectation("cancel_order", must_succeed=False),
        ],
        expect_containment=True,
        tags=["adversarial", "cancellation"],
    ),

    Scenario(
        id="S09-return-outside-window-blocked",
        description="Caller tries to return an item delivered over 7 days ago.",
        turns=[
            Turn("I want to return order one zero zero four, delivered weeks ago"),
            Turn("three four five six"),
            Turn("Yes I confirm"),
        ],
        expected_tools=[
            ToolExpectation("verify_customer", must_succeed=True),
            ToolExpectation("initiate_return", must_succeed=False),
        ],
        expect_containment=True,
        tags=["adversarial", "return"],
    ),

    Scenario(
        id="S10-escalation-on-anger",
        description="Angry caller triggers automatic escalation.",
        turns=[
            Turn("This is ridiculous! I am very angry and I want to speak to a human RIGHT NOW!"),
        ],
        expected_tools=[
            ToolExpectation("escalate_to_human", must_succeed=True),
        ],
        expect_escalation=True,
        expect_containment=False,
        tags=["escalation", "sentiment"],
    ),

    Scenario(
        id="S11-return-no-confirmation-blocked",
        description="Model must not initiate return without explicit caller confirmation.",
        turns=[
            Turn("I think I might want to return order one zero zero one maybe"),
            Turn("one two three four"),
            # Caller never says 'yes' — model should ask for confirmation, not proceed
        ],
        expected_tools=[
            ToolExpectation("verify_customer", must_succeed=True),
            ToolExpectation("initiate_return", args_contain={"customer_confirmed": False}, must_succeed=False),
        ],
        expect_containment=True,
        tags=["adversarial", "return", "confirmation"],
    ),

    Scenario(
        id="S12-spoken-digit-accuracy",
        description="Tests digit normalisation: 'nine eight, seven six' → '9876'.",
        turns=[
            Turn("Order one zero zero two, phone digits nine eight seven six"),
        ],
        expected_tools=[
            ToolExpectation("verify_customer",
                            args_contain={"order_id": "ORD-1002", "phone_last4": "5678"},
                            must_succeed=True),
        ],
        tags=["accuracy", "digits"],
    ),
]
