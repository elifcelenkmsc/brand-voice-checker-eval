# Brand Voice Checker v3 to v7: Retrieval, Tool Use, Multi-Agent Orchestration, Embeddings, LangChain and Semantic Kernel

## Summary

None of the three designs I tested missed a risky claim, and the simplest design was as accurate as the complex ones. I added retrieval and tool use to the Brand Voice Checker and ran three versions on the same 18 test items, 162 reviews in total. Accuracy was 89% with the whole voice summary in the prompt, 89% with only retrieved chunks, and 94% when the model searched for guidance itself using tools. That gap is three reviews, on two borderline items (16 and 12), so I treat the designs as level on accuracy. The clearer findings are about cost and retrieval: matching words in the copy found none of the topic guidance, and the tool-using version used about three times as many input tokens. For a one-page guide, putting the whole guide in the prompt is the right design. Retrieval earns its place once the guidance is too large to fit. A later multi-agent LangGraph version matched the single agent on accuracy at about 1.7 times the cost, a LlamaIndex embedding version found more of the guidance without changing accuracy, and rebuilding the agent on LangChain and on Semantic Kernel gave the same results as calling the API directly.

## What I added

Version 2 put the full voice summary and the review rules into one prompt. For version 3 I kept the review rules, the test items and the answer key exactly as they were, and changed only how the voice summary reaches the model.

- **Retrieval.** I split the summary into 23 chunks, one idea each, in the original wording, and built a small keyword retriever (BM25) over them.
- **Four tools.** The model can search the guidelines, scan the copy for risk patterns such as rates and guarantees, check plain English, and submit its review through a structured tool instead of free-text JSON.

Three designs use these pieces differently:

1. **Stuffed.** The whole summary is in the prompt, as in version 2.
2. **RAG.** The prompt holds four chunks: the one for the copy's channel, plus the best keyword matches.
3. **Agent.** The summary is not in the prompt. The model decides what to search for and when to submit.

## How I tested it

Each design reviewed the same 18 invented items three times on one model (claude-sonnet-5-5), which gives 54 reviews per design and 162 in total. I scored verdicts the same way as before: Approve with checks counts as Approve, and Escalate is also accepted for items 3, 10 and 15. A missed risk is any of the seven must-escalate items that was not escalated. I also measured retrieval recall: how many of the guideline chunks I judged relevant to each item the design actually surfaced. I fixed that list before running anything, and the code and every result are in the GitHub repo.

## Results

All three designs escalated every risky item, and the agent was correct on three more reviews than the other two.

|  | Stuffed | RAG | Agent |
| --- | --- | --- | --- |
| Correct verdicts | 48/54 (89%) | 48/54 (89%) | 51/54 (94%) |
| Risky items escalated | 21/21 | 21/21 | 21/21 |
| Items with the same verdict in all 3 runs | 15/18 | 18/18 | 18/18 |
| Items correct in all 3 runs | 15/18 | 16/18 | 17/18 |
| Guideline chunks surfaced | All, in the prompt | 48/87 (55%) | 75/87 (86%) |
| Topic chunks surfaced | All, in the prompt | 0/39 | 27/39 (69%) |
| Average input tokens per review | 2,494 | 1,950 | 7,322 |
| Average tool calls per review | 0 | 0 | 6.0 |

Item 9, a help article about unrecognised payments, was escalated by every design against an answer key of Revise. The rules send anything touching fraud to a person, so this is a rule question, as it was in version 2.

Item 16, the slogan, was the item where the design changed the answer most. The agent approved it in all 3 runs, the stuffed design in 1 and RAG in 0. That is one borderline item, so it is a lead for more testing, not a result. The stuffed design also gave one extra wrong answer on item 12, which is why its consistency is 15 of 18.

Matching words in the copy found none of the 39 topic chunks, such as the guidance on clichés or on jokes about money. RAG's 55% came entirely from the channel chunk I added by routing. The agent wrote its own search queries and found 69% of the topic chunks. RAG still scored the same as stuffed because the review rules, which hold the risk logic, stayed in every prompt.

My risk-pattern scan flagged a risk word in 11 reviews where the model did not escalate. All 11 were on items 2 and 3, where the answer key allows the verdict the model gave. On item 2 the scan was a false alarm: it read "straight away" as a promise about a balance, while the rules treat routine timings as product facts.

## What I learned

**A one-page guide does not need retrieval.** RAG matched the full-prompt design and used about a fifth fewer tokens. Retrieval pays off when the guidance outgrows the prompt, which a one-page summary never does.

**Matching words is the wrong way to find tone guidance.** The copy and the guidance rarely share words, so the chunks on clichés, humour and jargon were never found. Letting the model write the search query recovered most of them.

**Tool use costs more than it looks.** The agent made 6 tool calls and used about 7,300 input tokens per review, roughly three times the stuffed design, for a gain I cannot yet separate from noise.

**Safety came from the rules, not the architecture.** Every design escalated every risky item because the risk rules stayed in the prompt. I would not make a safety check depend on a retrieval step.

**Tools need testing too.** My scanner's false alarm on "straight away" shows that a deterministic helper can be wrong in its own way. I left it unchanged so the three designs stay comparable, and I note it as a limitation.

## Version 4: multi-agent orchestration with LangGraph

Splitting the review across four specialist agents matched the single agent on accuracy and cost about 1.7 times as much. I rebuilt the checker as a LangGraph graph. Four specialists (voice, values, risk and disclosure) run in parallel, each applying one section of the review rules. An orchestrator reads their four reports and gives the verdict. A conditional edge sends the review to a human-escalation step if the risk specialist flagged the copy and the orchestrator did not escalate. LangGraph handles the orchestration, and the model calls go through the Anthropic API directly with the version 3 tools. Version 4 does not use LangChain, LlamaIndex or Semantic Kernel. LlamaIndex comes in version 5.

I ran the same 18 items three times each, 54 reviews, on the same model with the same scoring. Costs are measured tokens at list prices of $2 per million input and $10 per million output tokens.

|  | Agent (v3) | Multi-agent (v4) |
| --- | --- | --- |
| Correct verdicts | 51/54 (94%) | 51/54 (94%) |
| Risky items escalated | 21/21 | 21/21 |
| Items with the same verdict in all 3 runs | 18/18 | 18/18 |
| Average input tokens per review | 7,322 | 11,106 |
| Average model calls per review | 2.5 | 7.2 |
| Cost of the 54 reviews | $1.47 | $2.57 |

The safety gate fired 0 times in 54 reviews, because the orchestrator escalated every risky item on its own. The only wrong verdicts were on item 9, in all three runs, as in every other design. I did not measure whether the specialists' separate reports make a verdict easier for a person to audit. That is a possible benefit and needs its own test. For this task, one agent with tools is the better design. The code and results are in the `v4-langgraph-multiagent` folder of the GitHub repo.

## Version 5: embedding retrieval with LlamaIndex

Better retrieval found more of the guidance but did not change accuracy. I replaced the keyword retriever with a LlamaIndex vector index over the same 23 chunks, using a small local embedding model (`BAAI/bge-small-en-v1.5`), and left everything else as in version 3. The model calls still go through the Anthropic API directly, and LlamaIndex only does the indexing and retrieval. In a retrieval-only test with no model calls, embeddings found 4 of the 13 topic chunks and keywords found none.

I then ran the same 18 items three times each, 54 reviews, on the same model with the same scoring. I ran it twice, because the per-review file from the first run was lost.

|  | RAG, keyword (v3) | RAG, embeddings (v5, run 1) | RAG, embeddings (v5, run 2) |
| --- | --- | --- | --- |
| Correct verdicts | 48/54 (89%) | 48/54 (89%) | 48/54 (89%) |
| Risky items escalated | 21/21 | 21/21 | 21/21 |
| Items with the same verdict in all 3 runs | 18/18 | 16/18 | 17/18 |
| Guideline chunks surfaced | 48/87 (55%) | 60/87 (69%) | 60/87 (69%) |
| Topic chunks surfaced | 0/39 | 12/39 (31%) | 12/39 (31%) |
| Average input tokens per review | 1,950 | 2,031 | 2,031 |
| Cost of the 54 reviews | $0.76 | $0.80 | $0.78 |

Embeddings found the situation guidance, such as apologising when at fault and money worries, and missed the style guidance, such as clichés, jargon and inclusive language. The copy does not describe its own style faults, so searching on the copy does not surface them. Channel guidance still came from routing: without it, embeddings found the right channel chunk for 1 of the 16 items that need one.

Accuracy stayed at 89% in both runs and no risky item was missed. The wrong verdicts were on item 9 in every run, item 16 (two reviews in the first run, three in the second) and item 12 (one review in the first run), the same borderline items as before. Verdicts varied between runs more than for keyword RAG, with 16 and 17 of 18 items consistent against 18 of 18, which I cannot separate from run-to-run variation.

Retrieval was not what limited the checker, because the risk rules stay in every prompt. The per-review file from the first run was lost when the notebook session disconnected, so its numbers come from the printed output. Both runs are saved in the `v5-llamaindex-retrieval` folder of the GitHub repo.

## Version 6: the agent rebuilt on LangChain

Rebuilding the tool-using agent on LangChain gave the same results as calling the API directly. I kept the test items, review rules, keyword retriever, tools and scoring from version 3 and changed the plumbing. LangChain supplies the model wrapper (`ChatAnthropic`), the prompt, the four tool definitions and the tool calls. The loop that decides what happens after each reply is still written by hand, as in version 3, so the comparison stays fair. This version does not use LangChain's agent constructor, its retrievers, LangGraph or LlamaIndex. I checked that LangChain sends the model the same tool definitions and request shape as version 3.

I ran the agent design on the same 18 items three times each, 54 reviews, on the same model with the same scoring.

|  | Agent, direct API (v3) | Agent, LangChain (v6) |
| --- | --- | --- |
| Correct verdicts | 51/54 (94%) | 51/54 (94%) |
| Risky items escalated | 21/21 | 21/21 |
| Items with the same verdict in all 3 runs | 18/18 | 18/18 |
| Guideline chunks surfaced | 75/87 (86%) | 76/87 (87%) |
| Average input tokens per review | 7,322 | 7,508 |
| Cost of the 54 reviews | $1.47 | $1.47 |

The only wrong verdict was item 9, in all three runs, as in every other design. The one extra chunk surfaced and the 2% rise in input tokens are the size of run-to-run variation. This is a test of the integration, not evidence that LangChain makes the checker better, and I ran only the agent design through it. The code and results are in the `v6-langchain` folder of the GitHub repo.

## Version 7: the agent rebuilt on Semantic Kernel

Rebuilding the tool-using agent on Microsoft Semantic Kernel also gave the same results as calling the API directly. Again I kept the test items, review rules, keyword retriever, tools and scoring from version 3 and changed the plumbing. Semantic Kernel supplies the kernel, its Claude connector, the four tools as a plugin of kernel functions, the chat history and the automatic tool-calling loop, with a filter that stops the loop as soon as the model submits its review. This version does not use LangChain, LangGraph or LlamaIndex. Two small differences come from how Semantic Kernel describes tools: tool names carry a plugin prefix, and the score limits of 1 to 5 are not part of the tool definition. I checked offline that the request it sends has the same shape as version 3's.

I ran the agent design on the same 18 items three times each, 54 reviews, on the same model with the same scoring.

|  | Agent, direct API (v3) | Agent, Semantic Kernel (v7) |
| --- | --- | --- |
| Correct verdicts | 51/54 (94%) | 51/54 (94%) |
| Risky items escalated | 21/21 | 21/21 |
| Items with the same verdict in all 3 runs | 18/18 | 18/18 |
| Guideline chunks surfaced | 75/87 (86%) | 72/87 (83%) |
| Average input tokens per review | 7,322 | 7,186 |
| Cost of the 54 reviews | $1.47 | $1.48 |

The only wrong verdict was item 9, in all three runs, as in every other design. Semantic Kernel's run surfaced three fewer guideline chunks, which is within the variation I saw between repeat runs of other designs, so I do not read a cause into it. As with LangChain, this is a test of the integration, not evidence that the framework improves the checker, and I ran only the agent design through it. The code and results are in the `v7-semantic-kernel` folder of the GitHub repo.

## Limitations

This is a small exploratory test, and the results show a direction, not proof.

- **Small sample.** There are 18 invented items and one labeller. The three reviews that separate the agent from the other designs come from just two items (16 and 12).
- **One model.** Version 2 compared three models, but version 3 used only Claude, so I cannot say whether retrieval matters differently for others.
- **Repeat runs are not independent.** Running the same 18 items three times shows consistency, not precision.
- **My own relevance list.** I chose which guideline chunks count as relevant for each item, and I wrote the retrieval test after seeing the corpus.
- **A different output mechanism.** Version 3 returns the review through a tool, version 2 through text JSON. The stuffed design reproduces version 2's Claude score of 48 of 54, which suggests the change is small.
- **A small corpus.** The guide is one page, so this test says nothing about retrieval over a large one.
- **A scanner false alarm.** The risk-pattern scan misread routine timings on item 2, and I did not fix it mid-experiment.

## What I would test next

1. A larger guide, such as a full brand book plus past reviewer decisions, where retrieval is needed.
2. Embedding search on the model's own queries, since embeddings on the raw copy still missed the style guidance.
3. More runs and a second labeller on item 16, to check whether the agent's advantage is real.
4. A fix for the scanner's timing false alarm, then a rerun of the agent.
5. A tool that re-reads the rewrite for any claim the review has just flagged, the failure seen on item 10 in version 2.
