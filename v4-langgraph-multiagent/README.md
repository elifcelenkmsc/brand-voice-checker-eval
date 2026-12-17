# Brand Voice Checker v4: multi-agent orchestration with LangGraph

Extends version 3 (`../v3-rag-tool-use/`). Same 18 invented test items, same answer key,
same review rules, same scoring. The change is how the review is organised: four specialist
agents and an orchestrator, wired together with LangGraph. Not affiliated with Monzo; all test
copy is invented.

**Status:** built and tested end to end with a fake client (`--dry-run`). Results from a real
run are added below once the evaluation has been run.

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
- A multi-agent design makes about 8 model calls per review, so it costs more than the single
  agent in version 3.
- The pattern scan misreads routine timings such as "straight away" as a balance promise (item 2),
  carried over from version 3 so the designs stay comparable.
- The safety gate can only add escalations. If the risk specialist over-flags, the gate will too.
