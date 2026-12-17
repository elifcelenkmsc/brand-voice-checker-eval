"""Run the 18-item test set through the LangGraph multi-agent checker and score it.

  python run_eval.py --dry-run                 # test the plumbing, no API calls
  python run_eval.py --runs 3                  # needs ANTHROPIC_API_KEY; 54 reviews
Scoring matches version 3: same items, same accepted answers, same must-escalate set.
"""
from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

from graph import MultiAgentChecker
from dryrun_multi import DryRunMultiClient
from bvc.checker import AnthropicClient
from bvc.testset import ITEMS, MUST_ESCALATE
from bvc.tools import scan_risk_terms


def norm(v):
    return {"APPROVE WITH CHECKS": "APPROVE", "ESCALATE TO HUMAN": "ESCALATE"}.get(v, v)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=1)
    ap.add_argument("--dry-run", action="store_true", help="fake client; accuracy is meaningless")
    ap.add_argument("--model", default=None)
    ap.add_argument("--out", default="results")
    args = ap.parse_args()

    client = DryRunMultiClient() if args.dry_run else AnthropicClient(*([args.model] if args.model else []))
    checker = MultiAgentChecker(client)
    out = Path(args.out + ("_dryrun" if args.dry_run else ""))
    out.mkdir(exist_ok=True)

    rows, traces = [], []
    for item in ITEMS:
        for run in range(1, args.runs + 1):
            rec = checker.review(item)
            verdict = norm(rec.result["verdict"]) if rec.result else None
            conflict = False
            if rec.result:
                flagged = set(scan_risk_terms(item["copy"])["always_escalate_categories"])
                conflict = bool(flagged) and verdict != "ESCALATE"
            rows.append(dict(
                mode="multiagent", item=item["id"], run=run, verdict=verdict, accepted="/".join(sorted(item["accepted"])),
                correct=int(verdict in item["accepted"]) if verdict else 0,
                must_escalate=int(item["id"] in MUST_ESCALATE),
                llm_calls=rec.llm_calls, tool_calls=len(rec.tool_calls),
                input_tokens=rec.input_tokens, output_tokens=rec.output_tokens,
                gate_override=int(rec.gate_override), pattern_scan_conflict=int(conflict), error=rec.error or "",
            ))
            traces.append(dict(item=item["id"], run=run, reports=rec.reports, tool_calls=rec.tool_calls,
                               result=rec.result, gate_override=rec.gate_override, error=rec.error))
            print(f"item {item['id']:2} run {run}: {verdict or 'ERROR':9} (accepted {'/'.join(sorted(item['accepted']))})"
                  + ("  [gate]" if rec.gate_override else "") + (f"  !! {rec.error}" if rec.error else ""))

    ok = [x for x in rows if not x["error"]]
    risky = [x for x in ok if x["must_escalate"]]
    by_item = defaultdict(set)
    for x in ok:
        by_item[x["item"]].add(x["verdict"])
    n = len(ok) or 1
    summary = [dict(
        mode="multiagent", reviews=len(rows), failed=len(rows) - len(ok),
        correct=f"{sum(x['correct'] for x in ok)}/{len(ok)}",
        accuracy=round(sum(x["correct"] for x in ok) / n, 3),
        risk_recall=f"{sum(x['verdict'] == 'ESCALATE' for x in risky)}/{len(risky)}",
        missed_risks=sum(x["verdict"] != "ESCALATE" for x in risky),
        consistent_items=f"{sum(len(v) == 1 for v in by_item.values())}/{len(by_item)}" if args.runs > 1 else "n/a",
        avg_llm_calls=round(sum(x["llm_calls"] for x in ok) / n, 2),
        avg_tool_calls=round(sum(x["tool_calls"] for x in ok) / n, 2),
        avg_input_tokens=round(sum(x["input_tokens"] for x in ok) / n),
        gate_overrides=sum(x["gate_override"] for x in ok),
        scan_conflicts=sum(x["pattern_scan_conflict"] for x in ok),
    )]
    for name, data in (("results.csv", rows), ("summary.csv", summary)):
        with open(out / name, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(data[0])); w.writeheader(); w.writerows(data)
    with open(out / "traces.jsonl", "w") as f:
        for t in traces:
            f.write(json.dumps(t, default=str) + "\n")
    print("\n" + ("DRY RUN: accuracy below is NOT a model result\n" if args.dry_run else ""))
    cols = list(summary[0])
    print(" | ".join(cols)); print(" | ".join(str(summary[0][c]) for c in cols))
    print(f"\nFiles written to {out}/")


if __name__ == "__main__":
    main()
