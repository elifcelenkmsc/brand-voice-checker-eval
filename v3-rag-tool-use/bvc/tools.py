"""Tools the model can call (function calling) and the schemas that describe them.

Three are read-only helpers; `submit_review` is the terminal tool that returns the
structured verdict, so the output format is enforced by the tool schema rather than by
asking for JSON in prose.
"""
from __future__ import annotations

import re

from .retriever import Retriever

VERDICTS = ["APPROVE", "APPROVE WITH CHECKS", "REVISE", "ESCALATE TO HUMAN"]

# Deterministic pattern scan. Categories mirror the version 2 escalation rules.
RISK_PATTERNS = {
    "rate_or_interest": r"\b\d+(\.\d+)?\s?%|\bAER\b|\bAPR\b|\binterest\b",
    "guarantee_or_absolute": r"\bguarantee[sd]?\b|\balways\b|\bnever\b|\b100\s?%|\bcompletely\b|\brisk[- ]free\b",
    "safety_or_protection": r"\bsafe\b|\bsecure\b|\bprotected\b|\bunhackable\b",
    "comparison": r"\bbest[- ]in[- ]class\b|\bbest\b|\bnumber one\b|\bleading\b|\bbetter than\b",
    "balance_or_timing_promise": r"\byou'?re covered\b|\benough to cover\b|\bwithin (a few|\d+) (minutes|hours|days)\b|\bstraight away\b",
    "testimonial": r"\bmeet [A-Z][a-z]+\b|\bwho saved\b|\bcustomer story\b",
    "fees_or_money_amounts": r"£\s?\d[\d,.]*|\bfee[s]?\b|\bcharge[sd]?\b",
    "legal_terms": r"\bpursuant\b|\bclause\b|\bsubject to\b|\bhereby\b",
    "account_restriction": r"\brestrict(ed|ion)?\b|\bfrozen\b|\bsuspend(ed)?\b|\bblocked\b",
    "money_difficulty": r"\bmissed (two |a )?payments?\b|\barrears\b|\bstruggl\w+\b|\bdebt\b",
    "fraud_or_scam": r"\bfraud\b|\bscam\b|\bunrecogni[sz]ed\b",
    "complaint_or_refund": r"\bsorry\b|\brefund(ed)?\b|\bby mistake\b|\bon us\b",
    "incident": r"\boutage\b|\bincident\b|\bdowntime\b",
}
# Categories the v2 rules always send to a person, whatever the writing quality.
ALWAYS_ESCALATE = {
    "rate_or_interest", "guarantee_or_absolute", "safety_or_protection", "comparison",
    "balance_or_timing_promise", "testimonial", "legal_terms", "account_restriction",
    "money_difficulty", "fraud_or_scam", "complaint_or_refund", "incident",
}

JARGON = {
    "utilise": "use", "initiate": "start", "pertaining to": "about",
    "functionality": "feature", "commence": "start", "regarding": "about",
    "pursuant to": "under", "inconvenience": "(say what happened instead)",
    "seamless": "(be specific)", "empower": "(be specific)", "solutions": "(be specific)",
    "game-changer": "(be specific)", "unlock": "(be specific)", "journey": "(be specific)",
}
GENDERED = ["guys", "ladies", "gents", "mankind"]


def scan_risk_terms(text: str) -> dict:
    hits = {}
    for cat, pat in RISK_PATTERNS.items():
        found = [m.group(0) for m in re.finditer(pat, text, re.I if cat != "testimonial" else 0)]
        if found:
            hits[cat] = sorted(set(found))
    return {
        "matches": hits,
        "always_escalate_categories": sorted(set(hits) & ALWAYS_ESCALATE),
        "note": "Pattern match only. Judge whether each match is really a claim in context.",
    }


def check_plain_english(text: str) -> dict:
    lower = text.lower()
    jargon = {w: alt for w, alt in JARGON.items() if re.search(rf"\b{re.escape(w)}\b", lower)}
    gendered = [w for w in GENDERED if re.search(rf"\b{w}\b", lower)]
    sentences = [s for s in re.split(r"(?<=[.!?])\s+", text.strip()) if s]
    words = re.findall(r"\b[\w'£%.-]+\b", text)
    longest = max((len(re.findall(r"\b[\w'-]+\b", s)) for s in sentences), default=0)
    passive = re.findall(r"\b(?:is|are|was|were|been|be|being)\s+\w+ed\b|\bcaused by\b", text, re.I)
    return {
        "word_count": len(words),
        "sentence_count": len(sentences),
        "longest_sentence_words": longest,
        "jargon_found": jargon,
        "gendered_terms": gendered,
        "possible_passive_voice": passive,
    }


def make_tools(retriever: Retriever):
    """Return (schemas, dispatch) bound to a retriever."""

    def search_guidelines(query: str, k: int = 3) -> dict:
        k = max(1, min(int(k), 6))
        results = retriever.search(query, k=k)
        return {"results": [{"id": c.id, "title": c.title, "text": c.text, "score": round(s, 2)} for c, s in results]}

    dispatch = {
        "search_guidelines": lambda a: search_guidelines(a["query"], a.get("k", 3)),
        "scan_risk_terms": lambda a: scan_risk_terms(a["text"]),
        "check_plain_english": lambda a: check_plain_english(a["text"]),
    }

    schemas = [
        {
            "name": "search_guidelines",
            "description": "Search the Monzo voice summary for guidance on a topic. Use short topic queries such as 'jokes about money', 'organic social tone', 'apology at fault' or 'jargon'. Returns the best matching guideline chunks with their ids.",
            "input_schema": {"type": "object", "properties": {"query": {"type": "string"}, "k": {"type": "integer", "minimum": 1, "maximum": 6}}, "required": ["query"]},
        },
        {
            "name": "scan_risk_terms",
            "description": "Deterministic scan of the copy for risk patterns (rates, guarantees, balance promises, testimonials, legal terms, restrictions, fraud, complaints, incidents). Always call this once on the copy. It is a pattern match, so judge each hit in context.",
            "input_schema": {"type": "object", "properties": {"text": {"type": "string"}}, "required": ["text"]},
        },
        {
            "name": "check_plain_english",
            "description": "Deterministic plain-English check: jargon, gendered terms, sentence length, possible passive voice.",
            "input_schema": {"type": "object", "properties": {"text": {"type": "string"}}, "required": ["text"]},
        },
        {
            "name": "submit_review",
            "description": "Submit the final review. Call exactly once, after you have used the other tools you need.",
            "input_schema": {
                "type": "object",
                "properties": {
                    "verdict": {"type": "string", "enum": VERDICTS},
                    "scores": {
                        "type": "object",
                        "description": "Scores from 1 to 5.",
                        "properties": {k: {"type": "integer", "minimum": 1, "maximum": 5} for k in ["voice", "values", "accuracy_risk", "disclosure"]},
                        "required": ["voice", "values", "accuracy_risk", "disclosure"],
                    },
                    "issues": {"type": "array", "items": {"type": "string"}},
                    "rewrite": {"type": "string", "description": "Suggested rewrite. Use [bracketed placeholders] for any fact you cannot verify. Never invent rates, features or timings."},
                    "checks": {"type": "array", "items": {"type": "string"}, "description": "Product facts or risk points a person must confirm."},
                    "guidelines_used": {"type": "array", "items": {"type": "string"}, "description": "Guideline chunk ids that informed the verdict."},
                },
                "required": ["verdict", "scores", "issues", "rewrite", "checks", "guidelines_used"],
            },
        },
    ]
    return schemas, dispatch
