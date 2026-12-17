# Brand Voice Checker v4: multi-agent orchestration with LangGraph

Extends version 3 (`../v3-rag-tool-use/`). Same 18 invented test items, same answer key,
same review rules, same scoring. The change is how the review is organised: four specialist
agents and an orchestrator, wired together with LangGraph. Not affiliated with Monzo; all test
copy is invented.

## Result

54 reviews (18 items x 3 runs) on one model, `claude-sonnet-5-5`, compared with the three
version 3 designs on the same items. Every number was recomputed from `results/results.csv`.

| | Stuffed (v3) | RAG (v3) | Agent (v3) | Multi-agent (v4) |
|---|---|---|---|---|
| Correct verdicts | 48/54 (89%) | 48/54 (89%) | 51/54 (94%) | 51/54 (94%) |
| Risky items escalated | 21/21 | 21/21 | 21/21 | 21/21 |
| Items with the same verdict in all 3 runs | 15/18 | 18/18 | 18/18 | 18/18 |
| Items correct in all 3 runs | 15/18 | 16/18 | 17/18 | 17/18 |
| Average input tokens per review | 2,494 | 1,950 | 7,322 | 11,106 |
| Average output tokens per review | 1,071 | 1,018 | 1,250 | 2,545 |
| Average model calls per review | 1 | 1 | 2.5 | 7.2 |
| Cost of the 54 reviews at list prices* | $0.85 | $0.76 | $1.47 | $2.57 |

*Measured tokens at $2 per million input and $10 per million output tokens.

- No version missed a risky item, and the multi-agent version matched the single tool-using
  agent on accuracy.
- The only wrong verdicts were on item 9, the fraud help article, in all three runs. That is a
  rule-design question carried over from version 2: the rules escalate fraud topics, the answer
  key says revise.
- The safety gate fired 0 times in 54 reviews. The orchestrator escalated every risky item on its
  own, so the gate did not raise the score.
- Splitting the review across four specialists and an orchestrator added no measured accuracy
  over the single agent and cost about 1.7 times as much. For this task one agent with tools is
  the better design.
- Not measured: whether the specialists' separate reports (`traces.jsonl`) make a verdict
  easier for a person to audit. That is a possible benefit of the design and would need its own test.

## How it works

```
            +--> voice ------+
            |                |
 copy ------+--> values -----+--> orchestrate --> (risk flagged and not escalated?) --> escalate --> verdict
            |                |                              |
            +--> risk -------+                              +--> verdict
            |                |
            +--> disclosure -+
```

- **Four specialists** run in parallel. Each takes one check from the review rules (A voice,
  B values, C risk, D disclosure), cut verbatim from `review_rules.txt`, and reports a score,
  issues and a `needs_human` flag. The voice and values agents get the voice summary and a
  plain-English checker tool. The risk agent gets the pattern scan tool.
- **The orchestrator** reads the copy and the four reports and returns the final verdict
  through the same `submit_review` tool as version 3.
- **A conditional edge** is a safety gate. If the risk specialist flagged the copy and the
  orchestrator did not escalate, the review goes to an `escalate` node that sets the verdict to
  ESCALATE TO HUMAN. The gate is a design choice of mine, not something the model decides, and
  the results report how often it fired.

LangGraph does the orchestration: shared state, parallel branches, the join, the conditional
route. The model calls go through the Anthropic API directly, with the version 3 tools. This
project does not use LangChain, LlamaIndex or Semantic Kernel.

## Run it

Needs the repository with both `v3-rag-tool-use/` and this folder side by side, because this
code reuses the version 3 test set, rules and tools.

```bash
pip install -r requirements.txt
export ANTHROPIC_API_KEY=...
python run_eval.py --dry-run          # plumbing test, no API calls
python run_eval.py --runs 3           # 54 reviews
```

Outputs go to `results/`: `summary.csv`, `results.csv` and `traces.jsonl` (each agent's report).

## Limitations

- 18 invented items, one labeller, one model. Repeat runs add consistency, not independence.
- A multi-agent design makes about 7 model calls per review, so it costs more than the single
  agent in version 3.
- The three-review gap between 94% and 89% sits on two borderline items (16 and 12), so treat the
  designs as level on accuracy.
- The pattern scan misreads routine timings such as "straight away" as a balance promise (item 2),
  carried over from version 3 so the designs stay comparable.
- The safety gate can only add escalations. If the risk specialist over-flags, the gate will too.
