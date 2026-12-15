"""The checker, in three modes so each added capability can be measured.

stuffed  baseline, like v2: the whole corpus is in the system prompt, no retrieval.
rag      retrieval-augmented: only the top-k retrieved chunks are shown to the model.
agent    retrieval plus tool use: the model decides which tools to call (search the
         guidelines, scan for risk patterns, check plain English) before it submits.

In every mode the verdict comes back through the `submit_review` tool, so the schema
enforces the output format.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path

from .retriever import Retriever, load_chunks
from .tools import make_tools

DEFAULT_MODEL = os.environ.get("BVC_MODEL", "claude-sonnet-5-5")
MAX_TURNS = 8
SUBMIT_NOTE = "\n\nWhen you have reviewed the copy, give your answer by calling the submit_review tool. Do not reply in plain text."

# Metadata routing: the channel is known, so its tone-by-channel chunk is always retrieved.
CHANNEL_CHUNK = {
    "Marketing push": "CHANNEL-PUSH",
    "Help article": "CHANNEL-SERVICE-HELP", "Customer service reply": "CHANNEL-SERVICE-HELP",
    "In-app chatbot": "CHANNEL-SERVICE-HELP",
    "Service notification": "CHANNEL-OPERATIONAL",
    "Marketing email": "CHANNEL-EMAIL-WEB",
    "Campaign": "CHANNEL-CAMPAIGN-PAID", "Paid social": "CHANNEL-CAMPAIGN-PAID",
    "Organic social": "CHANNEL-ORGANIC",
}

ROOT = Path(__file__).resolve().parent.parent
# Your v2 REVIEW_RULES, verbatim, minus the JSON OUTPUT section (the tool schema replaces it).
CORE_RULES = (ROOT / "review_rules.txt").read_text(encoding="utf-8").strip()
VOICE_SUMMARY = (ROOT / "voice_summary.txt").read_text(encoding="utf-8").strip()


@dataclass
class Review:
    item_id: int
    mode: str
    result: dict | None
    tool_calls: list = field(default_factory=list)  # [(name, input)]
    retrieved_ids: list = field(default_factory=list)
    turns: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    error: str | None = None


class AnthropicClient:
    def __init__(self, model: str = DEFAULT_MODEL):
        import anthropic

        self.client = anthropic.Anthropic()
        self.model = model

    def create(self, system, messages, tools, tool_choice):
        return self.client.messages.create(
            model=self.model, max_tokens=2000, system=system,
            messages=messages, tools=tools, tool_choice=tool_choice,
        )


class Checker:
    def __init__(self, client, guidelines_path: str | Path, k: int = 4):
        self.client = client
        self.chunks = load_chunks(guidelines_path)
        self.retriever = Retriever(self.chunks)
        self.k = k
        self.schemas, self.dispatch = make_tools(self.retriever)
        self.submit_schema = next(s for s in self.schemas if s["name"] == "submit_review")

    # ---- prompts ---------------------------------------------------------------
    def _user_message(self, item: dict) -> str:
        # Same format as the evaluation notebook's user_message().
        return f'Channel: {item["channel"]}. AI used: {item["ai"]}. Copy: "{item["copy"]}"'

    @staticmethod
    def _fmt(chunks) -> str:
        return "\n\n".join(f"[{c.id}] {c.title}\n{c.text}" for c in chunks)

    def retrieve(self, item: dict, use_channel_route: bool = True):
        """Hybrid retrieval: the channel's own chunk, then BM25 on the copy for the other slots."""
        chunks = []
        route = self.retriever.get(CHANNEL_CHUNK.get(item["channel"], "")) if use_channel_route else None
        if route:
            chunks.append(route)
        for c, _ in self.retriever.search(item["copy"], k=self.k):
            if len(chunks) >= self.k:
                break
            if c.id not in {x.id for x in chunks}:
                chunks.append(c)
        return chunks

    # ---- public ----------------------------------------------------------------
    def review(self, item: dict, mode: str) -> Review:
        rec = Review(item_id=item["id"], mode=mode, result=None)
        try:
            if mode == "stuffed":
                system = CORE_RULES + "\n\nREFERENCE\n" + VOICE_SUMMARY  # identical to the v2 prompt
                self._run(system + SUBMIT_NOTE, item, [self.submit_schema], rec, force_submit=True)
            elif mode == "rag":
                chunks = self.retrieve(item)
                rec.retrieved_ids = [c.id for c in chunks]
                system = CORE_RULES + "\n\nREFERENCE (retrieved parts of the voice summary, most relevant first)\n" + self._fmt(chunks)
                self._run(system + SUBMIT_NOTE, item, [self.submit_schema], rec, force_submit=True)
            elif mode == "agent":
                system = (CORE_RULES + "\n\nYou have no guidelines in front of you. Use the tools: call scan_risk_terms on the copy, "
                          "call search_guidelines for each topic the copy touches (channel rules, disclosure, risk type), optionally call "
                          "check_plain_english, then call submit_review once. List the guideline ids you relied on in guidelines_used.")
                self._run(system, item, self.schemas, rec, force_submit=False)
            else:
                raise ValueError(f"unknown mode {mode}")
        except Exception as e:  # keep the harness running; failed calls are reported, not hidden
            rec.error = f"{type(e).__name__}: {e}"
        return rec

    # ---- loop ------------------------------------------------------------------
    def _run(self, system, item, tools, rec: Review, force_submit: bool):
        messages = [{"role": "user", "content": self._user_message(item)}]
        for turn in range(MAX_TURNS):
            last = turn == MAX_TURNS - 1
            # Forcing tool_choice is rejected by some models (e.g. with thinking on), so use
            # "auto" and nudge in text; only the final turn tries to force, falling back to auto.
            auto = {"type": "auto"}
            if last:
                try:
                    resp = self.client.create(system, messages, tools, {"type": "tool", "name": "submit_review"})
                except Exception:
                    resp = self.client.create(system, messages, tools, auto)
            else:
                resp = self.client.create(system, messages, tools, auto)
            rec.turns += 1
            usage = getattr(resp, "usage", None)
            if usage:
                rec.input_tokens += getattr(usage, "input_tokens", 0)
                rec.output_tokens += getattr(usage, "output_tokens", 0)

            tool_uses = [b for b in resp.content if b.type == "tool_use"]
            if not tool_uses:
                messages += [{"role": "assistant", "content": resp.content},
                             {"role": "user", "content": "Please finish by calling submit_review."}]
                continue

            messages.append({"role": "assistant", "content": resp.content})
            results = []
            for tu in tool_uses:
                if tu.name == "submit_review":
                    rec.result = dict(tu.input)
                    rec.tool_calls.append(("submit_review", {"verdict": tu.input.get("verdict")}))
                    return
                rec.tool_calls.append((tu.name, dict(tu.input)))
                fn = self.dispatch.get(tu.name)
                out = fn(tu.input) if fn else {"error": f"unknown tool {tu.name}"}
                if tu.name == "search_guidelines":
                    rec.retrieved_ids += [r["id"] for r in out["results"]]
                results.append({"type": "tool_result", "tool_use_id": tu.id, "content": json.dumps(out)})
            messages.append({"role": "user", "content": results})
        raise RuntimeError("model did not submit a review within the turn limit")
