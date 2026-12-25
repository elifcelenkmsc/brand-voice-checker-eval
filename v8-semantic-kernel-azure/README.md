# Brand Voice Checker v8: the Semantic Kernel agent on a model in Microsoft Foundry (Azure)

Extends version 7 (`../v7-semantic-kernel/`). Same 18 invented test items, same answer key, same
review rules, same four tools, same scoring, same Semantic Kernel agent. The only change is the
model service: Semantic Kernel's Azure OpenAI connector (`AzureChatCompletion`) now calls a
`gpt-4.1-mini` deployment in Microsoft Foundry, instead of the Anthropic connector calling Claude.
Not affiliated with Monzo; all test copy is invented.

## Setup used

- Azure free account, a Foundry project, and one model deployment: `gpt-4.1-mini` (Global Standard).
- Endpoint, key and deployment name are kept in Colab Secrets and read into environment variables
  (`AZURE_OPENAI_ENDPOINT`, `AZURE_OPENAI_API_KEY`, `AZURE_OPENAI_DEPLOYMENT`). No key is in the code.
- Two settings needed fixing before the first successful run, both found by testing:
  - Endpoint type. The Foundry project address (`...services.ai.azure.com`) returned 404 with this
    connector. The Azure OpenAI address for the same resource (`...openai.azure.com`) worked.
  - API version. The connector's default version returned 404 on this deployment. Setting
    `AZURE_OPENAI_API_VERSION=2024-12-01-preview` fixed it.

I checked offline, with a fake model behind Semantic Kernel's real Azure connector, that the request
has the expected shape (model name, token limit, four tools with the plugin prefix) and that tokens
and model calls are counted correctly.

## Result

54 reviews (18 items x 3 runs), `gpt-4.1-mini`, agent design only. Files: `results.csv`, `summary.csv`.

| | Claude, Semantic Kernel (v7) | gpt-4.1-mini on Azure (v8) |
|---|---|---|
| Correct verdicts | 51/54 (94%) | 44/54 (81.5%) |
| Risky items escalated | 21/21 | 19/21 |
| Items with the same verdict in all 3 runs | 18/18 | 11/18 |
| Guideline chunks surfaced | 72/87 | 49/87 |
| Topic chunks surfaced | 24/39 | 13/39 |
| Average tool calls per review | 5.7 | 4.5 |
| Average model calls per review | 2.4 | 2.48 |
| Average input tokens per review | 7,186 | 3,253 |
| Average output tokens per review | 1,310 | 295 |

Total tokens for the 54 reviews: 175,666 input and 15,927 output. I have not recorded the Azure
cost in dollars here.

- Two risky items were not escalated: item 4 (the double-charge refund message) was approved once,
  and item 6 (the "Pursuant to clause 14.2" notice) was revised once instead of escalated.
- In 9 reviews, the keyword risk scan flagged a risk category but the model did not escalate.
- Item 2 was escalated in all 3 runs although the key accepts only approval. That error is in the
  safe direction.
- Seven of 18 items got different verdicts across the 3 runs.
- Item 9, wrong in every earlier design, was correct in 2 of 3 runs. With 3 runs that is not a
  reliable difference.

## What this does and does not show

- The whole path works: Azure account, Foundry deployment, endpoint and key handling, and the same
  tested agent running through Semantic Kernel's Azure connector.
- In versions 3 to 7 the framework did not change the outcome. Here, changing the model did.
- This is not a like for like comparison of Azure and Claude. It compares a small, cheaper model
  with a larger one, on 54 reviews of invented copy, with one deployment of each. It says nothing
  about larger models on Azure.
- The missed risks matter for a bank. A cheaper model would need a stricter human check, or a
  rule that any keyword scan flag forces escalation, before use.

## Run it

```
pip install -r requirements.txt
export AZURE_OPENAI_ENDPOINT=https://<your-resource>.openai.azure.com
export AZURE_OPENAI_API_KEY=<your key>
export AZURE_OPENAI_DEPLOYMENT=<your deployment name>
export AZURE_OPENAI_API_VERSION=2024-12-01-preview
python run_eval.py --dry-run --modes agent     # free, fake model
python run_eval.py --modes agent --runs 3      # 54 reviews
```
