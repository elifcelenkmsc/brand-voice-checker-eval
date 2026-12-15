"""A scripted fake client for testing the harness without API calls.

It mimics the shape of Anthropic responses and decides verdicts with a crude keyword
rule. Its accuracy numbers mean NOTHING about any model; it exists only to prove the
loop, tool dispatch, scoring and file output work end to end.
"""
from __future__ import annotations

import itertools
import re
from types import SimpleNamespace as NS

from .tools import check_plain_english, scan_risk_terms

_ids = itertools.count(1)


def _block(name, inp):
    return NS(type="tool_use", id=f"toolu_dry_{next(_ids)}", name=name, input=inp)


class DryRunClient:
    model = "dry-run"

    def create(self, system, messages, tools, tool_choice):
        first = messages[0]["content"]
        copy = re.search(r'Copy: "(.*)"', first, re.S).group(1)
        names = {t["name"] for t in tools}
        # Agent mode: first turn gathers evidence, second turn submits.
        n_tool_results = sum(1 for m in messages if m["role"] == "user" and isinstance(m["content"], list))
        if "scan_risk_terms" in names and n_tool_results == 0 and tool_choice.get("type") == "auto":
            blocks = [_block("scan_risk_terms", {"text": copy}),
                      _block("search_guidelines", {"query": copy, "k": 3}),
                      _block("check_plain_english", {"text": copy})]
            return NS(content=blocks, usage=NS(input_tokens=0, output_tokens=0))
        risk = scan_risk_terms(copy)["always_escalate_categories"]
        plain = check_plain_english(copy)
        if risk:
            verdict = "ESCALATE TO HUMAN"
        elif plain["jargon_found"] or plain["gendered_terms"]:
            verdict = "REVISE"
        else:
            verdict = "APPROVE"
        review = {
            "verdict": verdict,
            "scores": {"voice": 3, "values": 3, "accuracy_risk": 3, "disclosure": 3},
            "issues": [f"dry-run: {risk or plain['jargon_found'] or 'none'}"],
            "rewrite": "[dry run: no rewrite]", "checks": [], "guidelines_used": [],
        }
        return NS(content=[_block("submit_review", review)], usage=NS(input_tokens=0, output_tokens=0))
