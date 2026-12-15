# Brand Voice Checker v3: retrieval and tool use

Extends the multi-model evaluation in the parent folder. Same 18 invented test items, same
answer key, same review rules. The only change is how the Monzo voice summary reaches the
model. Not affiliated with Monzo; all test copy is invented.

## Result

162 reviews (3 designs x 18 items x 3 runs) on one model, `claude-sonnet-5-5`.

| | Stuffed | RAG | Agent |
|---|---|---|---|
| Correct verdicts | 48/54 (89%) | 48/54 (89%) | 51/54 (94%) |
| Risky items escalated | 21/21 | 21/21 | 21/21 |
| Items with the same verdict in all 3 runs | 15/18 | 18/18 | 18/18 |
| Items correct in all 3 runs | 15/18 | 16/18 | 17/18 |
| Guideline chunks surfaced | all, in the prompt | 48/87 (55%) | 75/87 (86%) |
| Topic chunks surfaced | all, in the prompt | 0/39 | 27/39 (69%) |
| Average input tokens per review | 2,494 | 1,950 | 7,322 |
| Average tool calls per review | 0 | 0 | 6.0 |

- No design missed a risky item.
- The three-review accuracy gap is all one borderline item (item 16), so treat the designs as level.
- Item 9 (fraud help article) is escalated by every design; this is a rule-design question carried over from v2.
- Keyword retrieval on the copy found none of the topic chunks. The agent, writing its own queries, found 69%.
- For a one-page guide, putting the whole guide in the prompt is the right design.

The write-up is in the portfolio piece "Brand Voice Checker v3: Testing Retrieval and Tool Use".

## The three designs

| Mode | Voice summary | Tools |
|---|---|---|
| `stuffed` | whole summary in the prompt (same as v2) | `submit_review` only |
| `rag` | 4 chunks: the channel's own chunk plus BM25 matches on the copy | `submit_review` only |
| `agent` | not in the prompt; the model searches | `search_guidelines`, `scan_risk_terms`, `check_plain_english`, `submit_review` |

`review_rules.txt` is the v2 `REVIEW_RULES` text unchanged, minus the JSON output section
(the `submit_review` tool schema replaces it). `voice_summary.txt` is the v2 `VOICE_SUMMARY`.
`build_corpus.py` splits it into 23 chunks with the original wording.

## Reproduce

```bash
pip install anthropic
export ANTHROPIC_API_KEY=...
python run_eval.py --dry-run                              # plumbing test, no API calls
python run_eval.py --modes stuffed rag agent --runs 3     # 162 reviews
```

On Colab, set the key from a secret and run the same commands from the unzipped folder.
Outputs go to `results/`: `summary.csv`, `results.csv` and `traces.jsonl`.

## How the results in `results/` were produced

`results_v3_all.csv` and `summary_v3_all.csv` merge two Colab runs on the same code and
corpus. Reported openly because nothing was dropped silently:

- A first run of all three modes failed for `stuffed` and `rag` (108 reviews) because the
  model rejects a forced `tool_choice`. Those calls returned errors, not answers, and are
  excluded. The agent reviews from that run completed normally and are used here. The agent
  code path is unchanged by the fix.
- After the fix, a second run of `stuffed` and `rag` stopped part-way when API credit ran
  out. Those partial results are excluded. The numbers above come from a clean rerun of both
  modes.
- Every figure in the table was recomputed from the merged CSV (no failed reviews in it).

## Limitations

- 18 invented items, one labeller, one model. Repeat runs add consistency, not independence.
- The list of guideline chunks that count as relevant for each item (`must_retrieve` in
  `bvc/testset.py`) is my judgement, written after seeing the corpus.
- Version 3 returns the review through a tool, version 2 through text JSON. The stuffed
  design reproduces version 2's Claude result (48 of 54), which suggests the effect is small.
- The one-page guide fits in a prompt, so this says nothing about retrieval over a large guide.
- `scan_risk_terms` misreads routine timings such as "straight away" as a balance promise
  (item 2). It was left unchanged so the designs stay comparable.

## Not covered

This project uses plain API tool use. It does not use multi-agent orchestration or an
orchestration framework such as LangChain, LangGraph, LlamaIndex or Semantic Kernel.
