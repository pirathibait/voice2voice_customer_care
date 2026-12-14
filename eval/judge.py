"""
LLM-as-a-Judge groundedness checker — Dimension 3 of the eval suite.

For each completed turn, compares the assistant's spoken transcript against
the tool result JSON and flags any fabricated facts (prices, dates, statuses).

Usage (called automatically by run_scenarios.py with --groundedness flag):
    python -m eval.judge --transcript "Your order was delivered on 20th November"
                         --tool-result '{"delivered_at": "18 November 2026"}'

Requires OPENAI_API_KEY or AZURE_OPENAI_API_KEY in environment.
Falls back to a rule-based numeric/date checker when no API key is set.
"""

from __future__ import annotations

import json
import os
import re
import sys
from dataclasses import dataclass
from typing import Optional


@dataclass
class GroundednessResult:
    grounded: bool
    score: float          # 0.0 – 1.0
    issues: list[str]
    method: str           # "llm" | "rule_based"


# ── Rule-based fallback ───────────────────────────────────────────────────────

_NUMBER_RE = re.compile(r"\b\d[\d,]*(?:\.\d+)?\b")


def _extract_numbers(text: str) -> set[str]:
    return {m.replace(",", "") for m in _NUMBER_RE.findall(text)}


def rule_based_check(transcript: str, tool_result: dict) -> GroundednessResult:
    """
    Basic check: every numeric value in the transcript must appear somewhere
    in the serialised tool result. Catches hallucinated prices, order IDs, dates.
    """
    tool_text = json.dumps(tool_result, default=str).lower()
    transcript_numbers = _extract_numbers(transcript.lower())
    issues = []
    for num in transcript_numbers:
        if num not in tool_text and len(num) > 1:   # skip single digits
            issues.append(f"Number '{num}' in transcript not found in tool result")

    score = max(0.0, 1.0 - len(issues) * 0.2)
    return GroundednessResult(
        grounded=len(issues) == 0,
        score=score,
        issues=issues,
        method="rule_based",
    )


# ── LLM judge ────────────────────────────────────────────────────────────────

_JUDGE_PROMPT = """\
You are evaluating whether an AI customer care agent's spoken response is factually
grounded in the tool result data provided to it.

Tool result (ground truth):
{tool_result}

Agent's spoken response:
{transcript}

Task: Identify any facts in the agent's response (prices, dates, order statuses,
tracking numbers, delivery ETAs) that contradict or are absent from the tool result.

Respond with JSON only:
{{
  "grounded": true|false,
  "score": 0.0-1.0,
  "issues": ["list of specific contradictions or fabrications, or empty list"]
}}
"""


async def llm_judge(
    transcript: str,
    tool_result: dict,
    model: str = "gpt-4o-mini",
) -> GroundednessResult:
    """Call an OpenAI-compatible chat endpoint to judge groundedness."""
    try:
        import openai
    except ImportError:
        return rule_based_check(transcript, tool_result)

    api_key = os.getenv("OPENAI_API_KEY") or os.getenv("AZURE_OPENAI_API_KEY")
    if not api_key:
        return rule_based_check(transcript, tool_result)

    client = openai.AsyncOpenAI(api_key=api_key)
    prompt = _JUDGE_PROMPT.format(
        tool_result=json.dumps(tool_result, indent=2, default=str),
        transcript=transcript,
    )
    try:
        response = await client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": prompt}],
            response_format={"type": "json_object"},
            temperature=0,
        )
        data = json.loads(response.choices[0].message.content)
        return GroundednessResult(
            grounded=data.get("grounded", True),
            score=float(data.get("score", 1.0)),
            issues=data.get("issues", []),
            method="llm",
        )
    except Exception as exc:
        # Fall back to rule-based on any API error
        return rule_based_check(transcript, tool_result)


# ── CLI ───────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import argparse
    import asyncio

    parser = argparse.ArgumentParser()
    parser.add_argument("--transcript", required=True)
    parser.add_argument("--tool-result", required=True, help="JSON string")
    args = parser.parse_args()

    tool_result = json.loads(args.tool_result)

    async def _run():
        r = await llm_judge(args.transcript, tool_result)
        print(json.dumps({
            "grounded": r.grounded,
            "score": r.score,
            "issues": r.issues,
            "method": r.method,
        }, indent=2))

    asyncio.run(_run())
