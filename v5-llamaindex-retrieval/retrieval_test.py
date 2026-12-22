"""Retrieval only: does embedding search find the guidance that keyword search missed?

No model calls and no cost. For each of the 18 test items it asks each retriever for four
chunks and checks them against `must_retrieve` in the version 3 test set (my own list of
the chunks a good retriever should surface, fixed before any retrieval was run).

  python retrieval_test.py            # real embedding model, needs internet to download it once
  python retrieval_test.py --dry-run  # plumbing test with a fake embedding model

Four setups are compared:
  keyword + channel route   version 3's RAG retrieval (BM25, with the channel's own chunk first)
  embeddings + channel route  the same routing, LlamaIndex embedding search for the other slots
  keyword only / embeddings only   no routing, so this isolates the search itself
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

from llama_checker import LlamaIndexChecker, V3, build_embed_model

from bvc.checker import Checker
from bvc.dryrun import DryRunClient
from bvc.testset import ITEMS


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--out", default="results")
    args = ap.parse_args()

    guidelines = V3 / "guidelines.md"
    kw = Checker(DryRunClient(), guidelines, k=args.k)
    emb = LlamaIndexChecker(DryRunClient(), guidelines, build_embed_model(args.dry_run), k=args.k)

    setups = {
        "keyword + channel route": (kw, True),
        "embeddings + channel route": (emb, True),
        "keyword only": (kw, False),
        "embeddings only": (emb, False),
    }
    rows = []
    for name, (checker, route) in setups.items():
        for item in ITEMS:
            got = {c.id for c in checker.retrieve(item, use_channel_route=route)}
            need = item["must_retrieve"]
            topic = [m for m in need if not m.startswith("CHANNEL-")]
            rows.append(dict(
                setup=name, item=item["id"], hits=sum(m in got for m in need), needed=len(need),
                topic_hits=sum(m in got for m in topic), topic_needed=len(topic),
                missed=" ".join(m for m in need if m not in got),
            ))

    out = Path(args.out + ("_dryrun" if args.dry_run else ""))
    out.mkdir(exist_ok=True)
    with open(out / "retrieval_test.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)

    if args.dry_run:
        print("DRY RUN: the fake embedding model means these numbers say nothing about retrieval\n")
    print(f"{'setup':28} {'all chunks':>12} {'topic chunks':>14}")
    for name in setups:
        r = [x for x in rows if x["setup"] == name]
        h, n = sum(x["hits"] for x in r), sum(x["needed"] for x in r)
        th, tn = sum(x["topic_hits"] for x in r), sum(x["topic_needed"] for x in r)
        print(f"{name:28} {f'{h}/{n} ({h/n:.0%})':>12} {f'{th}/{tn} ({th/tn:.0%})':>14}")
    print(f"\nFiles written to {out}/")


if __name__ == "__main__":
    main()
