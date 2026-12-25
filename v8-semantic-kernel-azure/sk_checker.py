"""Version 8: the version 7 Semantic Kernel checker, run on a model deployed in Microsoft Foundry (Azure).

What changes from version 7: only the model service. The Anthropic connector is replaced by
Semantic Kernel's Azure OpenAI connector, pointed at a gpt-4.1-mini deployment in Microsoft Foundry.

What version 7 already did: Semantic Kernel supplies the Kernel, the chat-completion
connector, the tools (a plugin of kernel functions), the chat history and the automatic
function-calling loop (FunctionChoiceBehavior.Auto). An auto-function-invocation filter ends
the loop as soon as the model calls submit_review.

What does not change: the 18 test items, the answer key, the review rules, the guideline
chunks, the BM25 retriever, the risk-scan and plain-English helpers, the scoring. Those are
imported from version 3.
"""
from __future__ import annotations

import asyncio
import json
import os
import sys
from pathlib import Path
from typing import Annotated, Literal

V3 = Path(__file__).resolve().parent.parent / "v3-rag-tool-use"
if str(V3) not in sys.path:
    sys.path.insert(0, str(V3))

from bvc.checker import Checker, MAX_TURNS, Review  # noqa: E402  (version 3)
from bvc.tools import VERDICTS, check_plain_english, scan_risk_terms  # noqa: E402

from pydantic import BaseModel, Field  # noqa: E402
from semantic_kernel import Kernel  # noqa: E402
from semantic_kernel.connectors.ai.open_ai import (  # noqa: E402
    AzureChatCompletion, AzureChatPromptExecutionSettings,
)
from semantic_kernel.connectors.ai.function_choice_behavior import FunctionChoiceBehavior  # noqa: E402
from semantic_kernel.contents import ChatHistory  # noqa: E402
from semantic_kernel.contents.utils.author_role import AuthorRole  # noqa: E402
from semantic_kernel.filters import FilterTypes  # noqa: E402
from semantic_kernel.functions import kernel_function  # noqa: E402

PLUGIN = "review"
VerdictType = Literal[tuple(VERDICTS)]  # type: ignore[valid-type]


class Scores(BaseModel):
    """Scores from 1 to 5. (Semantic Kernel's schema keeps the keys but not the 1 to 5 limits.)"""
    voice: int = Field(ge=1, le=5)
    values: int = Field(ge=1, le=5)
    accuracy_risk: int = Field(ge=1, le=5)
    disclosure: int = Field(ge=1, le=5)


class ReviewTools:
    """The four version 3 tools as a Semantic Kernel plugin. One instance per review."""

    def __init__(self, retriever, descriptions: dict[str, str]):
        self.retriever = retriever
        self.descriptions = descriptions
        self.calls: list = []       # [(name, args)], same shape as version 3
        self.retrieved: list = []   # chunk ids surfaced by search_guidelines
        self.result: dict | None = None
        self._register()

    def _register(self):
        d = self.descriptions

        @kernel_function(name="search_guidelines", description=d["search_guidelines"])
        def search_guidelines(
            query: Annotated[str, "Short topic query."],
            k: Annotated[int, "Number of chunks to return, 1 to 6."] = 3,
        ) -> str:
            k = max(1, min(int(k), 6))
            self.calls.append(("search_guidelines", {"query": query, "k": k}))
            hits = self.retriever.search(query, k=k)
            self.retrieved += [c.id for c, _ in hits]
            return json.dumps({"results": [{"id": c.id, "title": c.title, "text": c.text, "score": round(s, 2)} for c, s in hits]})

        @kernel_function(name="scan_risk_terms", description=d["scan_risk_terms"])
        def scan_risk_terms_tool(text: Annotated[str, "The copy to scan."]) -> str:
            self.calls.append(("scan_risk_terms", {"text": text}))
            return json.dumps(scan_risk_terms(text))

        @kernel_function(name="check_plain_english", description=d["check_plain_english"])
        def check_plain_english_tool(text: Annotated[str, "The copy to check."]) -> str:
            self.calls.append(("check_plain_english", {"text": text}))
            return json.dumps(check_plain_english(text))

        @kernel_function(name="submit_review", description=d["submit_review"])
        def submit_review(
            verdict: Annotated[VerdictType, "The verdict."],
            scores: Annotated[Scores, "Scores from 1 to 5 for voice, values, accuracy_risk and disclosure."],
            issues: Annotated[list[str], "Issues found."],
            rewrite: Annotated[str, "Suggested rewrite. Use [bracketed placeholders] for any fact you cannot verify. Never invent rates, features or timings."],
            checks: Annotated[list[str], "Product facts or risk points a person must confirm."],
            guidelines_used: Annotated[list[str], "Guideline chunk ids that informed the verdict."],
        ) -> str:
            scores = scores.model_dump() if isinstance(scores, BaseModel) else dict(scores)
            self.result = dict(verdict=verdict, scores=scores, issues=issues, rewrite=rewrite,
                               checks=checks, guidelines_used=guidelines_used)
            self.calls.append(("submit_review", {"verdict": verdict}))
            return "submitted"

        # Keep the functions on the instance so Kernel.add_plugin can discover them.
        for fn in (search_guidelines, scan_risk_terms_tool, check_plain_english_tool, submit_review):
            setattr(self, fn.__kernel_function_name__, fn)


class SemanticKernelChecker(Checker):
    """The version 3 checker with its model loop rebuilt on Semantic Kernel."""

    def __init__(self, service, guidelines_path, k: int = 4):
        super().__init__(client=None, guidelines_path=guidelines_path, k=k)
        self.service = service
        self.descriptions = {s["name"]: s["description"] for s in self.schemas}

    def _run(self, system, item, tools, rec: Review, force_submit: bool):
        names = [s["name"] for s in tools]
        asyncio.run(self._run_async(system, item, names, rec))

    async def _run_async(self, system, item, names, rec: Review):
        plugin = ReviewTools(self.retriever, self.descriptions)
        kernel = Kernel()
        kernel.add_service(self.service)
        kernel.add_plugin(plugin, plugin_name=PLUGIN)

        @kernel.filter(FilterTypes.AUTO_FUNCTION_INVOCATION)
        async def stop_after_submit(context, next):
            await next(context)
            if context.function.name == "submit_review":
                context.terminate = True  # the review is the answer; no further model call

        settings = AzureChatPromptExecutionSettings(max_tokens=2000)
        settings.function_choice_behavior = FunctionChoiceBehavior.Auto(
            auto_invoke=True,
            filters={"included_functions": [f"{PLUGIN}-{n}" for n in names]},
            maximum_auto_invoke_attempts=MAX_TURNS,
        )

        history = ChatHistory()
        history.add_system_message(system)
        history.add_user_message(self._user_message(item))

        for _ in range(MAX_TURNS):
            reply = await self.service.get_chat_message_content(history, settings, kernel=kernel)
            if plugin.result is not None:
                break
            # The model answered in text without submitting: nudge it, as version 3 does.
            if reply is not None and not any(i.__class__.__name__ == "FunctionCallContent" for i in reply.items):
                history.add_message(reply)
                history.add_user_message("Please finish by calling submit_review.")

        # Tokens and model calls: every assistant message in the history is one model call.
        calls = [m for m in history.messages if m.role == AuthorRole.ASSISTANT]
        if reply is not None and (not calls or calls[-1] is not reply) and plugin.result is None:
            calls.append(reply)
        for m in calls:
            usage = (m.metadata or {}).get("usage")
            if usage:
                rec.input_tokens += usage.prompt_tokens or 0
                rec.output_tokens += usage.completion_tokens or 0
        rec.turns = len(calls)
        rec.tool_calls += plugin.calls
        rec.retrieved_ids += plugin.retrieved
        rec.result = plugin.result
        if plugin.result is None:
            raise RuntimeError("model did not submit a review within the turn limit")


def clean_endpoint(endpoint: str) -> str:
    """Keep only scheme and host, so a long 'Target URI' pasted from the portal still works."""
    from urllib.parse import urlparse
    u = urlparse(endpoint.strip())
    return f"{u.scheme}://{u.netloc}"


def build_service(deployment: str | None = None, async_client=None, endpoint: str | None = None, api_key: str | None = None):
    """The Semantic Kernel Azure OpenAI connector.

    Values come from the environment unless given: AZURE_OPENAI_ENDPOINT, AZURE_OPENAI_API_KEY,
    AZURE_OPENAI_DEPLOYMENT. In Colab they are copied from Colab Secrets into the environment.
    """
    deployment = deployment or os.environ["AZURE_OPENAI_DEPLOYMENT"]
    endpoint = clean_endpoint(endpoint or os.environ["AZURE_OPENAI_ENDPOINT"])
    api_key = api_key or os.environ["AZURE_OPENAI_API_KEY"]
    return AzureChatCompletion(service_id="azure", deployment_name=deployment, endpoint=endpoint,
                               api_key=api_key, async_client=async_client)
