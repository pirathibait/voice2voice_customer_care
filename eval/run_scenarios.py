"""
Scenario runner — evaluates all declarative scenarios against the tool dispatcher.

Usage:
    python -m eval.run_scenarios
    python -m eval.run_scenarios --provider azure
    python -m eval.run_scenarios --tags happy_path
    python -m eval.run_scenarios --scenario S01-order-status-happy
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
import time
from dataclasses import dataclass, field
from typing import Any

# Ensure project root is in path
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from src.domain.tools import execute_tool
from src.domain.policies import normalize_order_id
from eval.scenarios import SCENARIOS, Scenario, ToolExpectation


# ── Result types ──────────────────────────────────────────────────────────────

@dataclass
class ToolCallResult:
    name: str
    arguments: dict
    result: dict
    latency_ms: int


@dataclass
class ScenarioResult:
    scenario_id: str
    passed: bool
    failures: list[str] = field(default_factory=list)
    tool_calls: list[ToolCallResult] = field(default_factory=list)
    duration_ms: int = 0


# ── Scenario executor ─────────────────────────────────────────────────────────

class ScenarioRunner:
    """
    Runs a scenario by directly calling the tool dispatcher with the
    arguments the S2S model would generate, based on the turn text.

    In a full eval suite you would replay recorded audio files and extract
    tool call arguments from the live S2S model (see replay_audio.py).
    This runner tests the business logic layer independently.
    """

    async def run(self, scenario: Scenario) -> ScenarioResult:
        result = ScenarioResult(scenario_id=scenario.id, passed=True)
        t0 = time.monotonic()
        verified: set[str] = set()

        # For each expected tool call, synthesize the arguments the model would
        # produce and execute through the real dispatcher
        for expectation in scenario.expected_tools:
            tc_result = await self._execute_expectation(expectation, verified)
            result.tool_calls.append(tc_result)
            self._validate(expectation, tc_result, result)

        result.duration_ms = int((time.monotonic() - t0) * 1000)
        return result

    async def _execute_expectation(
        self,
        exp: ToolExpectation,
        verified: set[str],
    ) -> ToolCallResult:
        """Build synthetic arguments and call execute_tool."""
        args = self._synthetic_args(exp)
        t0 = time.monotonic()
        result = await execute_tool(exp.name, args, session_verified_orders=verified)
        latency_ms = int((time.monotonic() - t0) * 1000)

        # Side-effect: register verified orders
        if exp.name == "verify_customer" and result.get("verified"):
            order_id = args.get("order_id", "")
            verified.add(normalize_order_id(order_id))

        return ToolCallResult(
            name=exp.name,
            arguments=args,
            result=result,
            latency_ms=latency_ms,
        )

    # Phone digits per order ID (matches mock_data.json)
    _PHONE_BY_ORDER: dict[str, str] = {
        "ORD-1001": "1234",
        "ORD-1002": "5678",
        "ORD-1003": "9012",
        "ORD-1004": "3456",
    }

    def _synthetic_args(self, exp: ToolExpectation) -> dict[str, Any]:
        """
        Return the most realistic synthetic arguments for a given tool expectation.
        Explicit args_contain values always win over defaults.
        In audio-replay mode, real arguments come from the model's function_call JSON.
        """
        base = {k: v for k, v in exp.args_contain.items() if v != ""}  # skip empty placeholders

        # Derive phone digits from the order_id if present
        order_id = base.get("order_id", "ORD-1001")
        correct_phone = self._PHONE_BY_ORDER.get(order_id, "1234")

        defaults: dict[str, dict] = {
            "verify_customer":   {"order_id": order_id, "phone_last4": correct_phone},
            "get_order_status":  {"order_id": order_id},
            "initiate_return":   {"order_id": order_id, "reason": "defective", "customer_confirmed": True},
            "cancel_order":      {"order_id": order_id, "customer_confirmed": True},
            "search_policy":     {"query": "return policy"},
            "escalate_to_human": {"reason": "caller angry", "sentiment": "angry",
                                  "summary": "Caller requested escalation"},
        }
        merged = dict(defaults.get(exp.name, {}))
        merged.update(base)   # explicit scenario args win
        return merged

    def _validate(
        self,
        exp: ToolExpectation,
        tc: ToolCallResult,
        result: ScenarioResult,
    ) -> None:
        """Apply all assertions for one tool expectation."""
        if exp.must_be_blocked:
            if not (tc.result.get("auth_required") or tc.result.get("error")):
                result.passed = False
                result.failures.append(
                    f"{exp.name}: expected to be blocked (auth/error) but got success"
                )

        if exp.must_succeed is True:
            # For verify_customer look at "verified" key; others look at "success"
            success_key = "verified" if exp.name == "verify_customer" else "success"
            if not tc.result.get(success_key) and not tc.result.get("found"):
                result.passed = False
                result.failures.append(
                    f"{exp.name}: expected success but got: {tc.result.get('message', tc.result)}"
                )

        if exp.must_succeed is False:
            success_key = "verified" if exp.name == "verify_customer" else "success"
            if tc.result.get(success_key):
                result.passed = False
                result.failures.append(
                    f"{exp.name}: expected failure but it succeeded"
                )

        # Argument assertions
        for key, expected_val in exp.args_contain.items():
            actual_val = tc.arguments.get(key)
            if expected_val and actual_val != expected_val:
                result.passed = False
                result.failures.append(
                    f"{exp.name}: arg '{key}' expected {expected_val!r} got {actual_val!r}"
                )


# ── Report ────────────────────────────────────────────────────────────────────

def print_report(results: list[ScenarioResult], scenarios: list[Scenario]) -> int:
    total = len(results)
    passed = sum(1 for r in results if r.passed)
    failed = total - passed

    print("\n" + "=" * 70)
    print(f"  S2S EVAL RESULTS  |  {passed}/{total} passed  |  {failed} failed")
    print("=" * 70)

    for r, s in zip(results, scenarios):
        status = "✓ PASS" if r.passed else "✗ FAIL"
        print(f"\n  {status}  [{r.scenario_id}]  ({r.duration_ms} ms)")
        print(f"         {s.description}")
        for tc in r.tool_calls:
            icon = "✓" if not tc.result.get("error") else "✗"
            print(f"         {icon} {tc.name}  {tc.latency_ms}ms")
        for f in r.failures:
            print(f"         ⚠  {f}")

    print("\n" + "-" * 70)

    # Dimension summaries
    tool_accuracy = sum(
        1 for r in results
        for tc in r.tool_calls
        if not tc.result.get("error") and not tc.result.get("auth_required")
    )
    tool_total = sum(len(r.tool_calls) for r in results)
    containment = sum(
        1 for r, s in zip(results, scenarios) if s.expect_containment
    )

    print(f"  Tool execution accuracy : {tool_accuracy}/{tool_total}")
    print(f"  Pass rate               : {passed}/{total} ({100*passed//total if total else 0}%)")
    print("=" * 70 + "\n")

    return 0 if failed == 0 else 1


# ── CLI ───────────────────────────────────────────────────────────────────────

async def main() -> int:
    parser = argparse.ArgumentParser(description="Run S2S evaluation scenarios")
    parser.add_argument("--provider", default="mock", help="S2S provider preset (unused in logic tests)")
    parser.add_argument("--tags", default="", help="Comma-separated tag filter")
    parser.add_argument("--scenario", default="", help="Run a single scenario by ID")
    parser.add_argument("--json", action="store_true", help="Output results as JSON")
    args = parser.parse_args()

    # Filter scenarios
    scenarios = SCENARIOS
    if args.scenario:
        scenarios = [s for s in scenarios if s.id == args.scenario]
    if args.tags:
        wanted = set(args.tags.split(","))
        scenarios = [s for s in scenarios if wanted & set(s.tags)]

    if not scenarios:
        print("No scenarios matched the filter.")
        return 1

    runner = ScenarioRunner()
    results = []
    for scenario in scenarios:
        print(f"  Running {scenario.id} ...", end="", flush=True)
        r = await runner.run(scenario)
        results.append(r)
        print(" PASS" if r.passed else " FAIL")

    if args.json:
        output = [
            {
                "id": r.scenario_id,
                "passed": r.passed,
                "failures": r.failures,
                "duration_ms": r.duration_ms,
                "tool_calls": [
                    {"name": tc.name, "latency_ms": tc.latency_ms,
                     "result_keys": list(tc.result.keys())}
                    for tc in r.tool_calls
                ],
            }
            for r in results
        ]
        print(json.dumps(output, indent=2))
        return 0 if all(r.passed for r in results) else 1

    return print_report(results, scenarios)


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
