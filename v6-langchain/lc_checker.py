"""Version 6: the version 3 checker rebuilt on LangChain.

What changes: LangChain now supplies the model wrapper (ChatAnthropic), the prompt
(ChatPromptTemplate), the tool definitions (StructuredTool with pydantic argument schemas),
tool binding (bind_tools) and tool execution (tool.invoke). The loop that decides what to do
after each model reply is still written by hand, as in version 3, so every design stays
comparable.

What does not change: the 18 test items, the answer key, the review rules, the guideline
chunks, the BM25 retriever, the risk-scan and plain-English helpers, the scoring. Those are
imported from version 3.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Literal

V3 = Path(__file__).resolve().parent.parent / "v3-rag-tool-use"
if str(V3) not in sys.path:
    sys.path.insert(0, str(V3))

from bvc.checker import (  # noqa: E402  (version 3)
    Checker, CORE_RULES, DEFAULT_MODEL, MAX_TURNS, SUBMIT_NOTE, VOICE_SUMMARY, Review,
)
from bvc.tools import VERDICTS, check_plain_english, scan_risk_terms  # noqa: E402

from langchain_core.messages import HumanMessage, SystemMessage  # noqa: E402
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder  # noqa: E402
from langchain_core.tools import StructuredTool  # noqa: E402
from pydantic import BaseModel, Field  # noqa: E402


# ---- argument schemas (pydantic), the LangChain way of describing a tool's inputs ----------
class SearchArgs(BaseModel):
    query: str
    k: int = Field(default=3, ge=1, le=6)


class TextArgs(BaseModel):
    text: str


class Scores(BaseModel):
    voice: int = Field(ge=1, le=5)
    values: int = Field(ge=1, le=5)
    accuracy_risk: int = Field(ge=1, le=5)
    disclosure: int = Field(ge=1, le=5)


class SubmitArgs(BaseModel):
    verdict: Literal[tuple(VERDICTS)]  # type: ignore[valid-type]
    scores: Scores
    issues: list[str]
    rewrite: str = Field(description="Suggested rewrite. Use [bracketed placeholders] for any fact you cannot verify. Never invent rates, features or timings.")
    checks: list[str] = Field(description="Product facts or risk points a person must confirm.")
    guidelines_used: list[str] = Field(description="Guideline chunk ids that informed the verdict.")


def build_tools(retriever, descriptions: dict[str, str]) -> dict[str, StructuredTool]:
    """Wrap the version 3 helpers as LangChain tools. Descriptions are copied from version 3."""

    def search_guidelines(query: str, k: int = 3) -> str:
        k = max(1, min(int(k), 6))
        hits = retriever.search(query, k=k)
        return json.dumps({"results": [{"id": c.id, "title": c.title, "text": c.text, "score": round(s, 2)} for c, s in hits]})

    tools = [
        StructuredTool.from_function(search_guidelines, name="search_guidelines", args_schema=SearchArgs,
                                     description=descriptions["search_guidelines"]),
        StructuredTool.from_function(lambda text: json.dumps(scan_risk_terms(text)), name="scan_risk_terms",
                                     args_schema=TextArgs, description=descriptions["scan_risk_terms"]),
        StructuredTool.from_function(lambda text: json.dumps(check_plain_english(text)), name="check_plain_english",
                                     args_schema=TextArgs, description=descriptions["check_plain_english"]),
        # Terminal tool: the model's call to it is the answer; it is never executed.
        StructuredTool.from_function(lambda **kw: "submitted", name="submit_review", args_schema=SubmitArgs,
                                     description=descriptions["submit_review"]),
    ]
    return {t.name: t for t in tools}


class LangChainChecker(Checker):
    """The version 3 checker with its model loop rebuilt on LangChain components."""

    def __init__(self, chat_model, guidelines_path, k: int = 4):
        super().__init__(client=None, guidelines_path=guidelines_path, k=k)
        self.chat_model = chat_model
        descriptions = {s["name"]: s["description"] for s in self.schemas}
        self.lc_tools = build_tools(self.retriever, descriptions)

    def _run(self, system, item, tools, rec: Review, force_submit: bool):
        # `tools` is the list of version 3 schemas for this mode: all four, or just submit_review.
        names = [s["name"] for s in tools]
        active = [self.lc_tools[n] for n in names]
        prompt = ChatPromptTemplate.from_messages([SystemMessage(content=system), MessagesPlaceholder("messages")])
        auto = prompt | self.chat_model.bind_tools(active)
        history = [HumanMessage(content=self._user_message(item))]

        for turn in range(MAX_TURNS):
            if turn == MAX_TURNS - 1:
                # Final turn: try to force submit_review; some models reject that, so fall back to auto.
                try:
                    reply = (prompt | self.chat_model.bind_tools(active, tool_choice="submit_review")).invoke({"messages": history})
                except Exception:
                    reply = auto.invoke({"messages": history})
            else:
                reply = auto.invoke({"messages": history})
            rec.turns += 1
            usage = reply.usage_metadata or {}
            rec.input_tokens += usage.get("input_tokens", 0)
            rec.output_tokens += usage.get("output_tokens", 0)

            if not reply.tool_calls:
                history += [reply, HumanMessage(content="Please finish by calling submit_review.")]
                continue

            history.append(reply)
            for call in reply.tool_calls:
                if call["name"] == "submit_review":
                    rec.result = dict(call["args"])
                    rec.tool_calls.append(("submit_review", {"verdict": call["args"].get("verdict")}))
                    return
                rec.tool_calls.append((call["name"], dict(call["args"])))
                tool = self.lc_tools.get(call["name"])
                msg = tool.invoke(call)  # returns a ToolMessage tied to this call's id
                if call["name"] == "search_guidelines":
                    rec.retrieved_ids += [r["id"] for r in json.loads(msg.content)["results"]]
                history.append(msg)
        raise RuntimeError("model did not submit a review within the turn limit")


def build_chat_model(model: str = DEFAULT_MODEL):
    from langchain_anthropic import ChatAnthropic
    return ChatAnthropic(model=model, max_tokens=2000)
