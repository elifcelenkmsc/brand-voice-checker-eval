# Brand Voice Checker v5: embedding retrieval with LlamaIndex

Extends version 3 (`../v3-rag-tool-use/`). Same 18 invented test items, same answer key, same
review rules, same tools, same scoring. The only change is the retriever: LlamaIndex builds a
vector index over the same 23 guideline chunks and finds them by embedding similarity, where
version 3 used keyword search (BM25). Not affiliated with Monzo; all test copy is invented.

## Result

Two tests, both against version 3's keyword retrieval.

**1. Retrieval only (no model calls, no cost).** For each item, did the retriever surface the
chunks I judged relevant before running anything? Four chunks per item.

| | All chunks | Topic chunks (style and situation guidance) |
|---|---|---|
| Keyword search + channel route (v3) | 16/29 (55%) | 0/13 (0%) |
| Embedding search + channel route (v5) | 20/29 (69%) | 4/13 (31%) |
| Keyword search only | 5/29 (17%) | 0/13 (0%) |
| Embedding search only | 5/29 (17%) | 4/13 (31%) |

**2. Full review, 54 reviews** (18 items x 3 runs, `claude-sonnet-5-5`). I ran the 54 reviews
twice with the same command, because the per-review file from the first run was lost when Colab
disconnected (see Limitations).

| | RAG, keyword (v3) | RAG, embeddings (v5, run 1) | RAG, embeddings (v5, run 2) |
|---|---|---|---|
| Correct verdicts | 48/54 (89%) | 48/54 (89%) | 48/54 (89%) |
| Risky items escalated | 21/21 | 21/21 | 21/21 |
| Items with the same verdict in all 3 runs | 18/18 | 16/18 | 17/18 |
| Items correct in all 3 runs | 16/18 | 15/18 | 16/18 |
| Guideline chunks surfaced | 48/87 (55%) | 60/87 (69%) | 60/87 (69%) |
| Topic chunks surfaced | 0/39 | 12/39 (31%) | 12/39 (31%) |
| Average input tokens per review | 1,950 | 2,031 | 2,031 |
| Average output tokens per review | 1,018 | 1,070 | 1,044 |
| Cost of the 54 reviews at list prices* | $0.76 | $0.80 | $0.78 |

*Measured tokens at $2 per million input and $10 per million output tokens.

- Embeddings found more of the guidance: topic chunks went from 0% to 31%, all chunks from 55%
  to 69%. Accuracy did not move: 48/54 in both runs, the same as keyword RAG, and no risky item
  was missed in either run.
- The wrong verdicts were on items 9, 16 and 12. Run 1: item 9 in all 3 runs, item 16 in 2 and
  item 12 in 1. Run 2: item 9 in all 3 runs and item 16 in all 3. Item 9 is wrong in every design.
  Items 16 and 12 are the borderline items that separated the designs in version 3, so I treat
  the designs as level on accuracy.
- Embeddings found the situation guidance (apologising when at fault, money worries, not at
  fault) and missed the style guidance (clichés, jargon, plain words, inclusive language, puns).
  Item 12 missed all three of its style chunks. The copy does not describe its own style
  faults, so searching on the copy does not surface them.
- Channel guidance came from the routing, not the search. Without the route, embeddings found
  the right channel chunk for 1 of the 16 items that need one.
- Verdicts varied between runs more than in version 3's keyword RAG: 16/18 and 17/18 items
  gave the same verdict in all 3 runs, against 18/18. Item 16 varied in both runs and item 12 in
  the first. I cannot separate that from run-to-run variation on 18 items.
- Retrieval quality was not the limit here. The risk rules stay in every prompt, so better
  retrieval changed what the model could see, not what it decided.

## How it works

`llama_checker.py` defines `LlamaIndexRetriever`, which has the same interface as version 3's
`Retriever` (`search`, `get`), built on LlamaIndex's `VectorStoreIndex`, and `LlamaIndexChecker`,
which is the version 3 checker with that retriever swapped in. The embedding model is
`BAAI/bge-small-en-v1.5`, run locally, so retrieval has no API cost. The review itself still
goes through the Anthropic API directly. LlamaIndex does the indexing and retrieval only. This
project does not use LangChain or Semantic Kernel.

## Run it

Needs the repository with both `v3-rag-tool-use/` and this folder side by side.

```bash
pip install -r requirements.txt
python retrieval_test.py                   # free, no API key; downloads the embedding model once
export ANTHROPIC_API_KEY=...
python run_eval.py --dry-run               # plumbing test, no API calls, fake embeddings
python run_eval.py --modes rag --runs 3    # 54 reviews
```

`run_eval.py` also takes `--modes agent`, which gives the tool-using agent embedding search. I
did not run that.

## Files in `results/`

- `summary.csv`: one row per 54-review run. Run 1 is copied from the summary printed at the end
  of the run; run 2 is the file the code wrote.
- `results.csv`: every review from run 2.
- `run_output.txt`: what run 1 and the retrieval-only test printed. Part 1 has the verdict for
  every review in run 1. Part 2 has the retrieval-only table and the per-item rows for the
  embedding setups.

## Limitations

- 18 invented items, one labeller, one model, one embedding model, one setting of four chunks.
  Repeat runs add consistency, not independence.
- The relevant-chunk list is my own judgement, written after I had seen the corpus.
- The per-review file and agent traces from run 1 were lost when the Colab session disconnected
  before I downloaded them. Run 1's verdicts are in `run_output.txt` and its averages are in
  `summary.csv`, copied from the printed output. I reran the same command to get a complete
  file (run 2). Run 1's cost is calculated from its printed averages.
- The agent mode with embedding search was not run.
