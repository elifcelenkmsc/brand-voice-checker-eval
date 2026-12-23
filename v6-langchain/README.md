# Brand Voice Checker v6: the tool-using agent rebuilt on LangChain

Extends version 3 (`../v3-rag-tool-use/`). Same 18 invented test items, same answer key, same
review rules, same guideline chunks, same keyword retriever, same four tools, same scoring.
The change is the plumbing: LangChain now supplies the model wrapper, the prompt, the tool
definitions and the tool calls. Not affiliated with Monzo; all test copy is invented.

## What LangChain does here, and what it does not

LangChain supplies:
- `ChatAnthropic` (`langchain-anthropic`), the model wrapper
- `ChatPromptTemplate` and `MessagesPlaceholder`, the prompt
- `StructuredTool` with pydantic argument schemas, the four tool definitions
- `bind_tools` to give the tools to the model, and `tool.invoke` to run them, which returns a
  `ToolMessage`

Still version 3 code, imported unchanged: the test items and answer key, the review rules, the
guideline chunks, the BM25 retriever, the risk-scan and plain-English helpers, the scoring.

Still written by hand: the loop that decides what happens after each model reply. I kept it as
in version 3 so the comparison stays fair. It does not use LangChain's agent constructor.
Version 4 is the LangGraph version; this project uses neither LangGraph nor LlamaIndex.

I checked that LangChain sends the model the same four tool definitions and the same request
shape as the direct Anthropic calls in version 3, and that a no-API dry run reproduces
version 3's dry-run table exactly.

## Result

54 reviews (18 items x 3 runs), `claude-sonnet-5-5`, agent design only.

| | Agent, direct API (v3) | Agent, LangChain (v6) |
|---|---|---|
| Correct verdicts | 51/54 (94%) | 51/54 (94%) |
| Risky items escalated | 21/21 | 21/21 |
| Items with the same verdict in all 3 runs | 18/18 | 18/18 |
| Items correct in all 3 runs | 17/18 | 17/18 |
| Guideline chunks surfaced | 75/87 (86%) | 76/87 (87%) |
| Topic chunks surfaced | 27/39 (69%) | 28/39 (72%) |
| Average tool calls per review | 6.0 | 5.9 |
| Average model calls per review | 2.5 | 2.6 |
| Average input tokens per review | 7,322 | 7,508 |
| Average output tokens per review | about 1,260* | 1,221 |
| Cost of the 54 reviews at list prices** | $1.47 | $1.47 |

*Back-calculated from the version 3 cost ($1.47), which used the same prices, so approximate.
**Measured tokens at $2 per million input and $10 per million output tokens.

- Rebuilding the agent on LangChain did not change the outcome, which is what I wanted to
  confirm. Accuracy, risky-item escalation and consistency are the same as version 3.
- The only wrong verdict was item 9, in all 3 runs, as in every design so far. The key says
  Revise and the rules send anything touching fraud to a person.
- The small differences (one more chunk surfaced, about 2% more input tokens) are the size of
  run-to-run variation, so I do not read anything into them.
- This is a test of the integration, not of whether LangChain makes the checker better. It does
  not, and nothing here says it should.

## Run it

Needs the repository with both `v3-rag-tool-use/` and this folder side by side.

```bash
pip install -r requirements.txt
python run_eval.py --dry-run                 # plumbing test, no API calls, fake model
export ANTHROPIC_API_KEY=...
python run_eval.py --modes agent --runs 3    # 54 reviews
```

`run_eval.py` also takes `--modes rag` and `--modes stuffed`. I did not run those.

## Files in `results/`

- `summary.csv`: the summary row for the 54 reviews.
- `results.csv`: every review, with verdict, whether it was correct, chunks surfaced and tokens.

## Limitations

- 18 invented items, one labeller, one model. Repeat runs add consistency, not independence.
- One agent run set of 54 reviews. I did not run the `rag` or `stuffed` designs through
  LangChain.
- The version 3 output-token average is back-calculated from its cost, not read from a file.
- I did not save the per-review traces (`traces.jsonl`) from this run.
- Retrieval is still version 3's keyword search. LangChain's retriever classes are not used.
