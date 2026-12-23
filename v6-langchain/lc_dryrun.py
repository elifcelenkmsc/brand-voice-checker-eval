"""A scripted fake LangChain chat model for testing the harness without API calls.

Same idea as version 3's DryRunClient: it proves the loop, tool binding, tool execution,
scoring and file output work. Its verdicts mean nothing about any model.
"""
from __future__ import annotations

import itertools
import re

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult

from lc_checker import V3  # noqa: F401  (puts version 3 on the path)
from bvc.tools import check_plain_english, scan_risk_terms

_ids = itertools.count(1)


def _call(name, args):
    return {"name": name, "args": args, "id": f"toolu_dry_{next(_ids)}", "type": "tool_call"}


class FakeToolModel(BaseChatModel):
    model_name: str = "dry-run"

    @property
    def _llm_type(self) -> str:
        return "fake-tool-model"

    def bind_tools(self, tools, **kwargs):
        return self.bind(tool_names=[t.name for t in tools])

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        names = set(kwargs.get("tool_names", []))
        first = next(m for m in messages if m.type == "human").content
        copy = re.search(r'Copy: "(.*)"', first, re.S).group(1)
        seen_tools = any(isinstance(m, ToolMessage) for m in messages)
        if "scan_risk_terms" in names and not seen_tools:
            calls = [_call("scan_risk_terms", {"text": copy}),
                     _call("search_guidelines", {"query": copy, "k": 3}),
                     _call("check_plain_english", {"text": copy})]
        else:
            risk = scan_risk_terms(copy)["always_escalate_categories"]
            plain = check_plain_english(copy)
            verdict = "ESCALATE TO HUMAN" if risk else ("REVISE" if plain["jargon_found"] or plain["gendered_terms"] else "APPROVE")
            calls = [_call("submit_review", {
                "verdict": verdict, "scores": {"voice": 3, "values": 3, "accuracy_risk": 3, "disclosure": 3},
                "issues": [f"dry-run: {risk or 'none'}"], "rewrite": "[dry run: no rewrite]",
                "checks": [], "guidelines_used": []})]
        msg = AIMessage(content="", tool_calls=calls, usage_metadata={"input_tokens": 0, "output_tokens": 0, "total_tokens": 0})
        return ChatResult(generations=[ChatGeneration(message=msg)])
