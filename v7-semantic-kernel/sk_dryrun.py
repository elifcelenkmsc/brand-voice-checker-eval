"""A scripted fake Anthropic client for testing the harness without API calls.

Unlike version 3's DryRunClient, this fakes the Anthropic SDK itself (messages.create), so
Semantic Kernel's own Anthropic connector, plugin loading, function calling and filters all
run for real. Its verdicts mean nothing about any model.
"""
from __future__ import annotations

import itertools
import re

from anthropic import AsyncAnthropic
from anthropic.types import Message, ToolUseBlock, Usage

from sk_checker import V3  # noqa: F401  (puts version 3 on the path)
from bvc.tools import check_plain_english, scan_risk_terms

_ids = itertools.count(1)


def _use(name, args):
    return ToolUseBlock(type="tool_use", id=f"toolu_dry_{next(_ids)}", name=name, input=args)


class _Messages:
    def __init__(self):
        self.requests = []  # kept so tests can inspect exactly what the connector sent

    async def create(self, **kw):
        self.requests.append(kw)
        tools = {t["name"].split("-")[-1]: t["name"] for t in kw.get("tools", [])}
        first = kw["messages"][0]["content"]
        copy = re.search(r'Copy: "(.*)"', first, re.S).group(1)
        have_results = any(isinstance(m["content"], list) and any(b.get("type") == "tool_result" for b in m["content"])
                           for m in kw["messages"][1:])
        if "scan_risk_terms" in tools and not have_results:
            blocks = [_use(tools["scan_risk_terms"], {"text": copy}),
                      _use(tools["search_guidelines"], {"query": copy, "k": 3}),
                      _use(tools["check_plain_english"], {"text": copy})]
        else:
            risk = scan_risk_terms(copy)["always_escalate_categories"]
            plain = check_plain_english(copy)
            verdict = "ESCALATE TO HUMAN" if risk else ("REVISE" if plain["jargon_found"] or plain["gendered_terms"] else "APPROVE")
            blocks = [_use(tools["submit_review"], {
                "verdict": verdict, "scores": {"voice": 3, "values": 3, "accuracy_risk": 3, "disclosure": 3},
                "issues": [f"dry-run: {risk or 'none'}"], "rewrite": "[dry run: no rewrite]",
                "checks": [], "guidelines_used": []})]
        return Message(id=f"msg_dry_{next(_ids)}", type="message", role="assistant", model="dry-run",
                       content=blocks, stop_reason="tool_use", stop_sequence=None,
                       usage=Usage(input_tokens=0, output_tokens=0))


class FakeAsyncAnthropic(AsyncAnthropic):
    """A real AsyncAnthropic object (so Semantic Kernel accepts it) whose messages.create is scripted."""

    def __init__(self):
        super().__init__(api_key="dry-run")
        self._fake_messages = _Messages()

    @property
    def messages(self):
        return self._fake_messages
