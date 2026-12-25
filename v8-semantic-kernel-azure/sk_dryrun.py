"""A scripted fake Azure OpenAI client for testing the harness without API calls.

It fakes the OpenAI SDK call (chat.completions.create), so Semantic Kernel's own Azure connector,
plugin loading, function calling and filters all run for real. Its verdicts mean nothing about any model.
"""
from __future__ import annotations

import itertools
import json
import re

from openai import AsyncAzureOpenAI
from openai.types.chat import ChatCompletion, ChatCompletionMessage
from openai.types.chat.chat_completion import Choice
from openai.types.chat.chat_completion_message_tool_call import ChatCompletionMessageToolCall, Function
from openai.types.completion_usage import CompletionUsage

from sk_checker import V3  # noqa: F401  (puts version 3 on the path)
from bvc.tools import check_plain_english, scan_risk_terms

_ids = itertools.count(1)


def _call(name, args):
    return ChatCompletionMessageToolCall(id=f"call_dry_{next(_ids)}", type="function",
                                         function=Function(name=name, arguments=json.dumps(args)))


class _Completions:
    def __init__(self):
        self.requests = []  # kept so tests can inspect exactly what the connector sent

    async def create(self, **kw):
        self.requests.append(kw)
        tools = {t["function"]["name"].split("-")[-1]: t["function"]["name"] for t in kw.get("tools", [])}
        msgs = kw["messages"]
        first_user = next(m for m in msgs if m["role"] == "user")["content"]
        copy = re.search(r'Copy: "(.*)"', first_user, re.S).group(1)
        have_results = any(m["role"] == "tool" for m in msgs)
        if "scan_risk_terms" in tools and not have_results:
            calls = [_call(tools["scan_risk_terms"], {"text": copy}),
                     _call(tools["search_guidelines"], {"query": copy, "k": 3}),
                     _call(tools["check_plain_english"], {"text": copy})]
        else:
            risk = scan_risk_terms(copy)["always_escalate_categories"]
            plain = check_plain_english(copy)
            verdict = "ESCALATE TO HUMAN" if risk else ("REVISE" if plain["jargon_found"] or plain["gendered_terms"] else "APPROVE")
            calls = [_call(tools["submit_review"], {
                "verdict": verdict, "scores": {"voice": 3, "values": 3, "accuracy_risk": 3, "disclosure": 3},
                "issues": [f"dry-run: {risk or 'none'}"], "rewrite": "[dry run: no rewrite]",
                "checks": [], "guidelines_used": []})]
        return ChatCompletion(
            id=f"chatcmpl_dry_{next(_ids)}", object="chat.completion", created=0, model="dry-run",
            choices=[Choice(index=0, finish_reason="tool_calls",
                            message=ChatCompletionMessage(role="assistant", content=None, tool_calls=calls))],
            usage=CompletionUsage(prompt_tokens=0, completion_tokens=0, total_tokens=0))


class _Chat:
    def __init__(self):
        self.completions = _Completions()


class FakeAsyncAzure(AsyncAzureOpenAI):
    """A real AsyncAzureOpenAI object (so Semantic Kernel accepts it) whose chat.completions.create is scripted."""

    def __init__(self):
        super().__init__(api_key="dry-run", azure_endpoint="https://dry-run.example.com", api_version="2024-12-01-preview")
        self._fake_chat = _Chat()

    @property
    def chat(self):
        return self._fake_chat
