"""Version 8: run the 18-item test set through the Semantic Kernel checker on an Azure (Foundry) model, and score it.

Same test set, rules, tools and scoring as version 3. Only the model loop is rebuilt on Semantic Kernel.

Examples
  python run_eval.py --dry-run                 # test the plumbing, no API calls
  python run_eval.py --modes agent --runs 3    # 54 reviews, needs the three AZURE_OPENAI_* settings
  python run_eval.py --modes rag --runs 3      # the retrieval-only design
"""
from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

from sk_checker import SemanticKernelChecker, V3, build_service
from sk_dryrun import FakeAsyncAzure

from bvc.testset import ITEMS, MUST_ESCALATE
from bvc.tools import scan_risk_terms


def norm(verdict: str | None) -> str | None:
    return {"APPROVE WITH CHECKS": "APPROVE", "ESCALATE TO HUMAN": "ESCALATE"}.get(verdict, verdict)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--modes", nargs="+", default=["agent"], choices=["stuffed", "rag", "agent"])
    ap.add_argument("--runs", type=int, default=1)
    ap.add_argument("--k", type=int, default=4, help="chunks retrieved in rag mode")
    ap.add_argument("--dry-run", action="store_true", help="use a fake client; accuracy is meaningless")
    ap.add_argument("--model", default=None, help="Azure deployment name; default from AZURE_OPENAI_DEPLOYMENT")
    ap.add_argument("--guidelines", default=str(V3 / "guidelines.md"))
    ap.add_argument("--out", default="results")
    args = ap.parse_args()

    if args.dry_run:
        service = build_service("dry-run", async_client=FakeAsyncAzure(), endpoint="https://dry-run.example.com", api_key="dry-run")
    else:
        service = build_service(args.model)
    checker = SemanticKernelChecker(service, args.guidelines, k=args.k)
    out = Path(args.out + ("_dryrun" if args.dry_run else ""))
    out.mkdir(exist_ok=True)

    rows, traces = [], []
    for mode in args.modes:
        for item in ITEMS:
            for run in range(1, args.runs + 1):
                rec = checker.review(item, mode)
                verdict = norm(rec.result["verdict"]) if rec.result else None
                retrieved = set(rec.retrieved_ids)
                conflict = False
                if rec.result:
                    flagged = set(scan_risk_terms(item["copy"])["always_escalate_categories"])
                    conflict = bool(flagged) and verdict != "ESCALATE"
                rows.append(dict(
                    mode=mode, item=item["id"], run=run, verdict=verdict, accepted="/".join(sorted(item["accepted"])),
                    correct=int(verdict in item["accepted"]) if verdict else 0,
                    must_escalate=int(item["id"] in MUST_ESCALATE),
                    retrieval_hits=sum(m in retrieved for m in item["must_retrieve"]) if mode != "stuffed" else "",
                    retrieval_needed=len(item["must_retrieve"]) if mode != "stuffed" else "",
                    content_hits=sum(m in retrieved for m in item["must_retrieve"] if not m.startswith("CHANNEL-")) if mode != "stuffed" else "",
                    content_needed=sum(not m.startswith("CHANNEL-") for m in item["must_retrieve"]) if mode != "stuffed" else "",
                    tool_calls=len([t for t in rec.tool_calls if t[0] != "submit_review"]),
                    turns=rec.turns, input_tokens=rec.input_tokens, output_tokens=rec.output_tokens,
                    pattern_scan_conflict=int(conflict), error=rec.error or "",
                ))
                traces.append(dict(mode=mode, item=item["id"], run=run, tool_calls=rec.tool_calls,
                                   retrieved=rec.retrieved_ids, result=rec.result, error=rec.error))
                print(f"{mode:8} item {item['id']:2} run {run}: {verdict or 'ERROR':9} (accepted {'/'.join(sorted(item['accepted']))})"
                      + (f"  !! {rec.error}" if rec.error else ""))

    # ---- summary -------------------------------------------------------------------
    summary = []
    for mode in args.modes:
        r = [x for x in rows if x["mode"] == mode]
        ok = [x for x in r if not x["error"]]
        risky = [x for x in ok if x["must_escalate"]]
        by_item = defaultdict(set)
        for x in ok:
            by_item[x["item"]].add(x["verdict"])
        s = dict(
            mode=mode, reviews=len(r), failed=len(r) - len(ok),
            correct=f"{sum(x['correct'] for x in ok)}/{len(ok)}",
            accuracy=round(sum(x["correct"] for x in ok) / len(ok), 3) if ok else "",
            risk_recall=f"{sum(x['verdict'] == 'ESCALATE' for x in risky)}/{len(risky)}",
            missed_risks=sum(x["verdict"] != "ESCALATE" for x in risky),
            consistent_items=f"{sum(len(v) == 1 for v in by_item.values())}/{len(by_item)}" if args.runs > 1 else "n/a",
            retrieval_recall=(f"{sum(int(x['retrieval_hits']) for x in ok)}/{sum(int(x['retrieval_needed']) for x in ok)}"
                              if mode != "stuffed" else "n/a"),
            content_recall=(f"{sum(int(x['content_hits']) for x in ok)}/{sum(int(x['content_needed']) for x in ok)}"
                            if mode != "stuffed" else "n/a"),
            avg_tool_calls=round(sum(x["tool_calls"] for x in ok) / len(ok), 2) if ok else "",
            avg_llm_calls=round(sum(x["turns"] for x in ok) / len(ok), 2) if ok else "",
            avg_input_tokens=round(sum(x["input_tokens"] for x in ok) / len(ok)) if ok else "",
            avg_output_tokens=round(sum(x["output_tokens"] for x in ok) / len(ok)) if ok else "",
            scan_conflicts=sum(x["pattern_scan_conflict"] for x in ok),
        )
        summary.append(s)

    for name, data in (("results.csv", rows), ("summary.csv", summary)):
        with open(out / name, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(data[0])); w.writeheader(); w.writerows(data)
    with open(out / "traces.jsonl", "w") as f:
        for t in traces:
            f.write(json.dumps(t, default=str) + "\n")

    print("\n" + ("DRY RUN: accuracy below is NOT a model result\n" if args.dry_run else ""))
    cols = list(summary[0])
    print(" | ".join(cols))
    for s in summary:
        print(" | ".join(str(s[c]) for c in cols))
    print(f"\nFiles written to {out}/")


if __name__ == "__main__":
    main()
