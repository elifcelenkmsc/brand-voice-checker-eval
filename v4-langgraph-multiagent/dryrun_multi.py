"""A scripted fake client for testing the graph without API calls.

It answers each agent role with a crude keyword rule. Its accuracy means NOTHING about any
model; it only proves the graph, parallel branches, join, gate, scoring and file output work.
One test hook: the fake orchestrator approves copy containing "Guaranteed", so the safety gate
has something to catch.
"""
from __future__ import annotations

import itertools
import re
from types import SimpleNamespace as NS

from graph import SUBMIT_REPORT  # noqa: F401  (import check)
from bvc.tools import check_plain_english, scan_risk_terms

_ids = itertools.count(1)


def _block(name, inp):
    return NS(type="tool_use", id=f"toolu_dry_{next(_ids)}", name=name, input=inp)


def _resp(*blocks):
    return NS(content=list(blocks), usage=NS(input_tokens=0, output_tokens=0))


class DryRunMultiClient:
    model = "dry-run"

    def create(self, system, messages, tools, tool_choice):
        role = re.search(r"ROLE: (\w+)", system).group(1)
        first = messages[0]["content"]
        copy = re.search(r'Copy: "(.*?)"(?:\n|$)', first, re.S).group(1)
        names = {t["name"] for t in tools}
        used_tool = any(m["role"] == "user" and isinstance(m["content"], list) for m in messages)
        risk = scan_risk_terms(copy)["always_escalate_categories"]
        if role == "orchestrator":
            verdict = "ESCALATE TO HUMAN" if (risk and "Guaranteed" not in copy) else "APPROVE"
            return _resp(_block("submit_review", {
                "verdict": verdict, "scores": {"voice": 3, "values": 3, "accuracy_risk": 3, "disclosure": 3},
                "issues": ["dry-run"], "rewrite": "[dry run]", "checks": [], "guidelines_used": ["risk", "voice"]}))
        extra = names - {"submit_report"}
        if extra and not used_tool:
            tool = sorted(extra)[0]
            return _resp(_block(tool, {"text": copy}))
        return _resp(_block("submit_report", {
            "score": 3, "issues": [f"dry-run {role}"], "needs_human": bool(risk) if role == "risk" else False,
            "evidence": "dry-run"}))
