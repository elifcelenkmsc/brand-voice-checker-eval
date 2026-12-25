# Brand Voice Checker: multi-model evaluation

Full write-up of versions 3 to 7 (retrieval, tool use, LangGraph multi-agent, LlamaIndex embeddings, LangChain and Semantic Kernel): [WRITEUP.md](WRITEUP.md)

An automated test of an AI brand-review assistant for a UK bank, built as part of my AI strategy portfolio.

## What it does

The Brand Voice Checker reviews marketing and customer copy against a bank's brand voice. It scores each piece on voice, inclusion, accuracy and risk, and AI disclosure, then gives a verdict: approve, revise or escalate to a human.

This notebook tests it automatically:

- Sends 18 pieces of test copy to **three AI models** (Claude, GPT and Gemini) through their APIs, using identical instructions.
- Runs every item **three times** per model to measure consistency.
- Scores each verdict against a human answer key and separates the errors by type. **Missed risks** (approving copy that should have gone to a human) are tracked separately because they matter most for a regulated business.
- Produces three charts and a full results file.

## Background

I first tested the checker by hand, in a chat interface, with one model. Accuracy rose from 72% to 89% after I revised its rules, with no risky claims missed in either run. That study had two limitations: only one model was tested, and each item was run once. This notebook addresses both.

## How to run it

1. Open `brand_voice_checker_eval.ipynb` in [Google Colab](https://colab.research.google.com/).
2. Run all cells with `DRY_RUN = True` to check everything works without spending anything.
3. Add API keys for Anthropic, OpenAI and Google as Colab secrets (key icon in the sidebar): `ANTHROPIC_API_KEY`, `OPENAI_API_KEY` and `GEMINI_API_KEY`.
4. Set `DRY_RUN = False` and run all cells again. The full run makes 162 API calls.

Model names are set in Step 2. Providers change them often, so update them if a call fails.

## Files

- `brand_voice_checker_eval.ipynb`: the evaluation notebook
- `results.csv`: every answer from every model and run, including the raw response (created when you run it)
- `summary.csv`: accuracy, consistency and error counts per model
- `chart_accuracy.png`, `chart_outcomes.png`, `chart_items.png`: charts for the write-up

## Results

Run in December 2026: 18 items × 3 models × 3 runs = 162 reviews, all scored against the same answer key.

| Model | Correct verdicts | Same verdict every run | Missed risks | Over-escalations | Other errors |
| --- | --- | --- | --- | --- | --- |
| Claude (claude-sonnet-5-5) | 48 of 54 (89%) | 17 of 18 items | 0 | 4 | 2 |
| GPT (gpt-6.2-sol) | 51 of 54 (94%) | 18 of 18 items | 0 | 3 | 0 |
| Gemini (gemini-3.7-flash) | 51 of 54 (94%) | 18 of 18 items | 0 | 3 | 0 |

**Key findings**

- **No model missed a risk.** All three escalated every item containing a risky claim (rates, guarantees, safety promises, an AI-generated "customer"), in every run.
- **The rules matter more than the model.** All three models disagreed with the answer key on the same item (9, a help article about unrecognised payments), because the instructions send anything touching fraud to a human. That is a rule-design choice, not a model error, and it matches the manual study.
- **Models differ in strictness, not safety.** Claude was the strictest reviewer, with the lowest average scores. It was the only model to flag the campaign slogan in item 16 as an implied comparison with other banks, which the others approved. That is defensible caution, but it accounts for all of its extra errors.
- **Consistency was high.** GPT and Gemini gave the same verdict in all three runs on every item; Claude varied on one item (16).

**Implication:** for a regulated brand, any of these models could act as a first-line reviewer under well-written rules. The choice between them is about how much caution a team wants and what it costs in reviewer time, rather than about safety.

## Limitations

- 18 invented test items is a small sample. Treat differences of one or two items between models as noise.
- The answer key reflects one reviewer's judgement.
- Models are used with default settings and may behave differently with other settings or future versions.

## Note

All test copy is invented, and any figures in it are fictional. The voice summary paraphrases Monzo's public writing principles. This is an independent portfolio project, not affiliated with or endorsed by Monzo.

## Version 3: retrieval and tool use

A follow-up experiment in [`v3-rag-tool-use/`](v3-rag-tool-use/) tests three ways of giving the
reviewer its voice summary: the whole summary in the prompt, retrieved chunks only (RAG), and
a model that searches for guidance itself through tools. Across 162 reviews, no design
missed a risky item, and accuracy was 89%, 89% and 94%, a gap of three reviews on two
borderline items. Keyword retrieval found none of the topic guidance, and the tool-using
version used about three times the input tokens. For a one-page guide, putting it all in the
prompt is the right design. Full results, code and limitations are in the folder's README.

## Version 8: the Semantic Kernel agent on a model in Microsoft Foundry (Azure)

A follow-up in [`v8-semantic-kernel-azure/`](v8-semantic-kernel-azure/) runs the version 7 agent on a `gpt-4.1-mini` deployment in Microsoft Foundry, through Semantic Kernel's Azure OpenAI connector. Across 54 reviews it got 44 correct (81.5%), against 51 (94%) for the Claude version. It escalated 19 of 21 risky items instead of all 21, and gave the same verdict in all three runs for 11 of 18 items instead of 18 of 18. In versions 3 to 7 the framework did not change the outcome. Here, changing the model did. This compares a small model with a larger one on invented copy, so it says nothing about Azure against Claude. Full results and setup notes are in the folder's README.
