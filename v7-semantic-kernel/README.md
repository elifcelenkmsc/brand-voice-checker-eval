# Brand Voice Checker v7: the tool-using agent rebuilt on Microsoft Semantic Kernel

Extends version 3 (`../v3-rag-tool-use/`). Same 18 invented test items, same answer key, same
review rules, same guideline chunks, same keyword retriever, same four tools, same scoring.
The change is the plumbing: Semantic Kernel now supplies the kernel, the Claude connector, the
tools, the chat history and the tool-calling loop. Not affiliated with Monzo; all test copy is
invented.

## What Semantic Kernel does here, and what it does not

Semantic Kernel supplies:
- `Kernel` and its Anthropic chat-completion connector (`AnthropicChatCompletion`)
- the four tools, written as a plugin of kernel functions (`@kernel_function`)
- `ChatHistory`, and the automatic function-calling loop (`FunctionChoiceBehavior.Auto`)
- an auto-function-invocation filter that ends the loop as soon as the model calls
  `submit_review`, so no extra model call is made after the answer

Still version 3 code, imported unchanged: the test items and answer key, the review rules, the
guideline chunks, the BM25 retriever, the risk-scan and plain-English helpers, the scoring.

Version 4 is the LangGraph version and version 6 is the LangChain version. This project uses
neither of them nor LlamaIndex.

Small differences from version 3, all from how Semantic Kernel describes tools:
- Tool names carry a plugin prefix (`review-search_guidelines`), while the prompt still says
  `search_guidelines`.
- The tool definition keeps the verdict list and the four score names, but not the 1 to 5
  limits on the scores.
- Version 3 tries to force a submit on its final turn. This version does not.

I checked offline, with a fake model behind Semantic Kernel's real Claude connector, that the
request has the same shape as version 3's (same system prompt, token limit and tool
descriptions), that tokens and model calls are counted correctly, and that the agent design
makes two model calls on a no-API dry run, as version 3 does.

## Result

54 reviews (18 items x 3 runs), `claude-sonnet-5-5`, agent design only.

| | Agent, direct API (v3) | Agent, Semantic Kernel (v7) |
|---|---|---|
| Correct verdicts | 51/54 (94%) | 51/54 (94%) |
| Risky items escalated | 21/21 | 21/21 |
| Items with the same verdict in all 3 runs | 18/18 | 18/18 |
| Items correct in all 3 runs | 17/18 | 17/18 |
| Guideline chunks surfaced | 75/87 (86%) | 72/87 (83%) |
| Topic chunks surfaced | 27/39 (69%) | 24/39 (62%) |
| Average tool calls per review | 6.0 | 5.7 |
| Average model calls per review | 2.5 | 2.4 |
| Average input tokens per review | 7,322 | 7,186 |
| Average output tokens per review | about 1,260* | 1,310 |
| Cost of the 54 reviews at list prices** | $1.47 | $1.48 |

*Back-calculated from the version 3 cost ($1.47), which used the same prices, so approximate.
**Measured tokens at $2 per million input and $10 per million output tokens.

- Rebuilding the agent on Semantic Kernel did not change the outcome. Accuracy, risky-item
  escalation and consistency are the same as version 3, and the cost is the same.
- The only wrong verdict was item 9, in all 3 runs, as in every design so far.
- It surfaced slightly fewer guideline chunks (72 against 75 in version 3 and 76 in the
  LangChain version). Three chunks is within what I saw between repeat runs of other designs, so
  I do not read a cause into it. I did not test whether the plugin prefix on tool names matters.
- This is a test of the integration, not of whether Semantic Kernel makes the checker better.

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
- One set of 54 agent reviews. I did not run the `rag` or `stuffed` designs through Semantic
  Kernel.
- The version 3 output-token average is back-calculated from its cost, not read from a file.
- I did not save the per-review traces (`traces.jsonl`) from this run.
- Retrieval is still version 3's keyword search. Semantic Kernel's memory and vector-store
  features are not used.
- Semantic Kernel's Anthropic connector is marked experimental, so its behaviour may change
  between releases. I tested the plumbing offline with version 1.48; the real run used whatever
  release `pip install` fetched that day, and I did not record its version.
