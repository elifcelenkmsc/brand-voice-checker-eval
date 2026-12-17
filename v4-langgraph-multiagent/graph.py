"""Multi-agent Brand Voice Checker built on LangGraph.

Four specialist agents review the same copy in parallel, each against one check from the
v2/v3 review rules (voice, values, risk, disclosure). An orchestrator reads their reports and
issues the verdict. A conditional edge then sends the review to a person if the risk
specialist flagged it and the orchestrator did not escalate.

LangGraph does the orchestration (state, parallel branches, join, conditional routing).
The model calls themselves go through the Anthropic API directly, with the same tool
schemas and `submit_review` output as version 3, so scoring is identical.
"""
from __future__ import annotations

import json
import operator
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Annotated, TypedDict

V3 = Path(__file__).resolve().parent.parent / "v3-rag-tool-use"
if str(V3) not in sys.path:
    sys.path.insert(0, str(V3))

from langgraph.graph import END, START, StateGraph  # noqa: E402

from bvc.checker import CORE_RULES, VOICE_SUMMARY  # noqa: E402
from bvc.tools import check_plain_english, make_tools, scan_risk_terms  # noqa: E402

MAX_TURNS = 6
SPECIALISTS = ["voice", "values", "risk", "disclosure"]
ESCALATE = "ESCALATE TO HUMAN"

# ---- pieces of the v2 review rules, cut verbatim so every agent works from your wording ------
def _section(letter: str) -> str:
    m = re.search(rf"^{letter}\. .*?(?=^[A-D]\. |^VERDICTS|\Z)", CORE_RULES, re.S | re.M)
    if not m:
        raise ValueError(f"review_rules.txt has no section {letter}")
    return m.group(0).strip()


HEADER = CORE_RULES.split("\n", 1)[0]
VERDICT_TEXT = CORE_RULES[CORE_RULES.index("VERDICTS"):].strip()
RULE = {"voice": _section("A"), "values": _section("B"), "risk": _section("C"), "disclosure": _section("D")}

_SCHEMAS = {s["name"]: s for s in make_tools(None)[0]}
SUBMIT_REVIEW = _SCHEMAS["submit_review"]
SUBMIT_REPORT = {
    "name": "submit_report",
    "description": "Submit your specialist report. Call exactly once, after any tools you need.",
    "input_schema": {
        "type": "object",
        "properties": {
            "score": {"type": "integer", "minimum": 1, "maximum": 5, "description": "1 (poor) to 5 (excellent) for your check only."},
            "issues": {"type": "array", "items": {"type": "string"}, "description": "Specific problems in your area, quoting the copy."},
            "needs_human": {"type": "boolean", "description": "True only if your area contains a trigger the rules send to a person."},
            "evidence": {"type": "string", "description": "One or two sentences on why."},
        },
        "required": ["score", "issues", "needs_human", "evidence"],
    },
}

SPECIALIST_TOOLS = {
    "voice": ["check_plain_english"],
    "values": ["check_plain_english"],
    "risk": ["scan_risk_terms"],
    "disclosure": [],
}
DISPATCH = {
    "scan_risk_terms": lambda a: scan_risk_terms(a["text"]),
    "check_plain_english": lambda a: check_plain_english(a["text"]),
}

FOCUS = {
    "voice": ("VOICE specialist", "Judge only check A (voice) against the voice summary below. Ignore risk, inclusion and disclosure; other specialists cover them.", True),
    "values": ("VALUES AND INCLUSION specialist", "Judge only check B (values and inclusion). Ignore voice style, risk and disclosure; other specialists cover them.", True),
    "risk": ("ACCURACY AND RISK specialist", "Judge only check C (accuracy and risk). Set needs_human to true if the copy contains any risk claim, or deals with complaints, money difficulties, legal terms, security, fraud, account restrictions or service incidents. Routine product facts are not risk claims. The pattern scan is a hint, not a verdict: judge each hit in context.", False),
    "disclosure": ("DISCLOSURE specialist", "Judge only check D (disclosure), using the 'AI used' information in the message. Ignore everything else. Set needs_human to false.", False),
}


def specialist_system(role: str) -> str:
    title, focus, uses_voice = FOCUS[role]
    parts = [
        f"ROLE: {role}",
        f"You are the {title} on a brand voice review team for Monzo, a UK digital bank. {focus}",
        "Your check, from the team's review rules:",
        RULE[role],
    ]
    if uses_voice:
        parts += ["Voice summary (reference):", VOICE_SUMMARY]
    parts.append("Report only on your own check. Give your answer by calling the submit_report tool. Do not reply in plain text.")
    return "\n\n".join(parts)


ORCH_SYSTEM = (
    "ROLE: orchestrator\n\n" + HEADER + "\n\n"
    "You lead a team of four specialists (voice, values, risk, disclosure). Each has reviewed the copy against one check "
    "and sent you a report. Read the copy and the four reports, then decide the final verdict using the rules below. "
    "Use each specialist's score for its own check (voice, values, accuracy_risk, disclosure), adjusting only with a reason. "
    "Merge their issues, write one rewrite that fixes them, and list anything a person must confirm. "
    "Do not invent facts in the rewrite; use [brackets]. Give your answer by calling the submit_review tool. "
    "In guidelines_used list the specialists whose reports you relied on.\n\n" + VERDICT_TEXT
)


def user_message(item: dict) -> str:
    return f'Channel: {item["channel"]}. AI used: {item["ai"]}. Copy: "{item["copy"]}"'


# ---- one agent = one loop of model calls and tool calls ------------------------------------------
def run_agent(client, system, user, tools, submit_name):
    messages = [{"role": "user", "content": user}]
    calls, tin, tout, n = [], 0, 0, 0
    for _ in range(MAX_TURNS):
        resp = client.create(system, messages, tools, {"type": "auto"})
        n += 1
        usage = getattr(resp, "usage", None)
        if usage:
            tin += getattr(usage, "input_tokens", 0)
            tout += getattr(usage, "output_tokens", 0)
        uses = [b for b in resp.content if b.type == "tool_use"]
        if not uses:
            messages += [{"role": "assistant", "content": resp.content},
                         {"role": "user", "content": f"Please finish by calling {submit_name}."}]
            continue
        messages.append({"role": "assistant", "content": resp.content})
        results = []
        for tu in uses:
            if tu.name == submit_name:
                return dict(tu.input), calls, tin, tout, n
            calls.append(tu.name)
            fn = DISPATCH.get(tu.name)
            out = fn(tu.input) if fn else {"error": f"unknown tool {tu.name}"}
            results.append({"type": "tool_result", "tool_use_id": tu.id, "content": json.dumps(out)})
        messages.append({"role": "user", "content": results})
    raise RuntimeError(f"{submit_name} not called within {MAX_TURNS} turns")


# ---- the graph -----------------------------------------------------------------------------------
def _merge(a, b):
    return {**(a or {}), **(b or {})}


class State(TypedDict, total=False):
    item: dict
    reports: Annotated[dict, _merge]
    calls: Annotated[list, operator.add]
    llm_calls: Annotated[int, operator.add]
    tokens_in: Annotated[int, operator.add]
    tokens_out: Annotated[int, operator.add]
    final: dict
    gate_override: bool


def build_graph(client):
    def make_specialist(role):
        tools = [_SCHEMAS[n] for n in SPECIALIST_TOOLS[role]] + [SUBMIT_REPORT]

        def node(state: State):
            report, calls, tin, tout, n = run_agent(client, specialist_system(role), user_message(state["item"]), tools, "submit_report")
            return {"reports": {role: report}, "calls": [(role, c) for c in calls],
                    "llm_calls": n, "tokens_in": tin, "tokens_out": tout}
        return node

    def orchestrate(state: State):
        user = (user_message(state["item"]) + "\n\nSpecialist reports (JSON):\n"
                + json.dumps(state["reports"], indent=1, ensure_ascii=False))
        review, calls, tin, tout, n = run_agent(client, ORCH_SYSTEM, user, [SUBMIT_REVIEW], "submit_review")
        return {"final": review, "llm_calls": n, "tokens_in": tin, "tokens_out": tout}

    def route(state: State):
        risk = state["reports"].get("risk", {})
        if risk.get("needs_human") and state["final"].get("verdict") != ESCALATE:
            return "escalate"
        return END

    def escalate(state: State):
        final = dict(state["final"])
        final["verdict"] = ESCALATE
        final["issues"] = list(final.get("issues", [])) + ["Safety gate: the risk specialist flagged this for a person."]
        return {"final": final, "gate_override": True}

    g = StateGraph(State)
    for role in SPECIALISTS:
        g.add_node(role, make_specialist(role))
        g.add_edge(START, role)
    g.add_node("orchestrate", orchestrate)
    g.add_node("escalate", escalate)
    g.add_edge(SPECIALISTS, "orchestrate")
    g.add_conditional_edges("orchestrate", route, {"escalate": "escalate", END: END})
    g.add_edge("escalate", END)
    return g.compile()


@dataclass
class Review:
    item_id: int
    result: dict | None
    reports: dict = field(default_factory=dict)
    tool_calls: list = field(default_factory=list)
    llm_calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    gate_override: bool = False
    error: str | None = None


class MultiAgentChecker:
    def __init__(self, client):
        self.graph = build_graph(client)

    def review(self, item: dict) -> Review:
        rec = Review(item_id=item["id"], result=None)
        try:
            s = self.graph.invoke({"item": item, "reports": {}, "calls": [], "llm_calls": 0, "tokens_in": 0, "tokens_out": 0})
            rec.result, rec.reports = s["final"], s["reports"]
            rec.tool_calls, rec.llm_calls = s["calls"], s["llm_calls"]
            rec.input_tokens, rec.output_tokens = s["tokens_in"], s["tokens_out"]
            rec.gate_override = bool(s.get("gate_override"))
        except Exception as e:  # keep the harness running; failed reviews are reported, not hidden
            rec.error = f"{type(e).__name__}: {e}"
        return rec
