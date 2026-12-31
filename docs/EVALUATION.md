# Evaluation

How RAGBase was evaluated and what was found. These results are specific to
this benchmark and these conditions. They are not a general accuracy,
reliability or hallucination-rate claim.

There are two tests. The [fair test](#the-fair-test) came last and is the main
one. Everything from [Protocol](#protocol) on is about the first test, with 42
questions.

## The fair test

*Finished 2026-12-29, commit `3f9b04d`. The earlier test starts at
[Protocol](#protocol).*

**Question:** is one search enough, or is an agent or a team of agents worth
the extra time?

**Answer:** the agent wasn't worth it. The team didn't clearly beat one search.
Whether the agent was clearly worse, and whether the team was clearly better
than the agent, depends on the scoring.

### What was compared

| | |
|---|---|
| Questions | 80, each asked once per model and approach. 15 with one fact to look up, 16 with two steps, 16 over several documents, 12 comparing editions, 8 on conflicting information or which rule applies, 1 with a mistake in the question, 6 only partly in the documents and 6 not in them. The mix favours an agent |
| Documents | Six volumes of NIST's Digital Identity Guidelines, 2017 and 2025, about 1.07 million characters ([sources](../evals/sets/nist/README.md)) |
| Models | `llama3.2:3b`, `qwen3.5:9b-q4_K_M`, `gemma4:12b-it-qat`, through Ollama on one Mac, thinking off. Digests are in the results file |
| Every approach | The same window (12,288 tokens), reply limit (1,024 tokens), time limit (600 s) and scoring |
| Every approach that searches | The same index and search: passages of 1,200 characters with their document's title and year, 50 candidates, the reranker, and an answer written from up to 12 passages. The app's own defaults are smaller |

| Approach | What it does |
|---|---|
| Single search | One search, one model call |
| Agent | Plans, searches, answers, checks its claims and can improve the answer once. It takes a simple route, like the single search, when it judges a question simple: 7 of 80 times with llama3.2, 35 with qwen3.5, 40 with gemma4 |
| Team | A lead splits the question, researchers search separately, the lead writes, and a checker can send it back once. The team is part of the evaluation, not of the app |
| Paste everything | All documents in one prompt, without a search |

The same questions were also asked without any documents, to see what the
models already know. By the keyword check alone they got 3, 11 and 18 of 80
right (3B, 9B and 12B). Some of those are refusals on questions that the
documents don't answer either. This isn't an approach, so it isn't compared
with one.

### Rules set before the run

- The questions, approaches, settings and rules were locked with a checksum.
  Every model ran once, without a restart, and no answer was asked twice.
- The **main comparison** is the agent minus the single search, averaged over
  the three models. Two planned **extra comparisons** are the team against the
  single search and against the agent. They share the 5% error rate, so each
  uses a 97.5% range and needs an exact test below 0.025.
- For **one model alone** the limits are stricter, because three models give
  three chances of a lucky result: a 98.3% range and an exact test below 0.0167
  for the agent against the single search, and a 99.2% range and 0.0083 for
  each comparison with the team.
- The **range** comes from redrawing the 80 questions 100,000 times. The
  **exact test** asks how often a difference this large would come up by
  chance.
- **Clear** needs both: a range that leaves out zero, and the exact test below
  its limit.
- **Not worth it** means that the whole range is below a gain of 10 points, on
  enough questions to have noticed such a gain. 80 are enough, 19 aren't.
- **Not shown** means that the test can't tell. It doesn't mean that the two
  are equal.
- If the scorings don't agree, the conclusion is **depends on the scoring**.
- Anything else, such as paste everything or one question type, is only
  described, without naming a winner.

### Results

| Over all seven scorings | Average over the models | llama3.2 3B | qwen3.5 9B | gemma4 12B |
|---|---|---|---|---|
| Agent against single search | Not worth it. Whether it is a clear loss depends on the scoring | Not worth it. Whether it is a clear loss depends on the scoring | No clear difference. Whether it is worth it depends on the scoring | No clear difference. Whether it is worth it depends on the scoring |
| Team against single search | No clear difference. Whether it is worth it depends on the scoring | No clear difference. Whether it is worth it depends on the scoring | Not shown | Not shown |
| Team against agent | Whether the team is clearly better depends on the scoring | Not shown | Whether the team is clearly better depends on the scoring | Not shown |

Averaged over the three models, agent minus single search (95% range):

| Scored by | Partly right answers | Difference in points (range) | Questions won / lost | Exact test | Conclusion |
|---|---|---|---|---|---|
| Keyword check | not detected | -10.8 (-17.5 to -4.2) | 11 / 30 | 0.004 | clear loss, not worth it |
| First reading | count as wrong | -5.8 (-12.5 to +0.8) | 12 / 21 | 0.120 | not worth it |
| Second reading | count as wrong | -6.7 (-13.3 to 0.0) | 12 / 23 | 0.076 | not worth it |
| Settled marks | count as wrong | -5.8 (-12.9 to +0.8) | 13 / 22 | 0.126 | not worth it |
| First reading | count as right | -9.6 (-15.8 to -3.8) | 6 / 22 | 0.003 | clear loss, not worth it |
| Second reading | count as right | -9.6 (-15.4 to -4.2) | 6 / 21 | 0.002 | clear loss, not worth it |
| Settled marks | count as right | -9.2 (-15.4 to -3.3) | 6 / 21 | 0.005 | clear loss, not worth it |

Team minus single search (97.5% range):

| Scored by | Partly right answers | Difference in points (range) | Questions won / lost | Exact test | Conclusion |
|---|---|---|---|---|---|
| Keyword check | not detected | +5.0 (-2.5 to +12.9) | 21 / 18 | 0.183 | not shown |
| First reading | count as wrong | +3.3 (-4.6 to +11.7) | 18 / 21 | 0.426 | not shown |
| Second reading | count as wrong | +1.7 (-5.8 to +9.6) | 18 / 23 | 0.718 | not worth it |
| Settled marks | count as wrong | +2.1 (-5.8 to +10.4) | 18 / 23 | 0.643 | not shown |
| First reading | count as right | +3.3 (-4.2 to +10.8) | 22 / 20 | 0.391 | not shown |
| Second reading | count as right | +3.8 (-3.3 to +10.8) | 20 / 18 | 0.300 | not shown |
| Settled marks | count as right | +4.2 (-2.9 to +11.7) | 22 / 18 | 0.262 | not shown |

Team minus agent (97.5% range):

| Scored by | Partly right answers | Difference in points (range) | Questions won / lost | Exact test | Conclusion |
|---|---|---|---|---|---|
| Keyword check | not detected | +15.8 (+8.3 to +23.3) | 37 / 8 | below 0.001 | clear gain |
| First reading | count as wrong | +9.2 (+1.7 to +17.1) | 26 / 13 | 0.013 | clear gain |
| Second reading | count as wrong | +8.3 (+1.3 to +15.8) | 25 / 13 | 0.020 | clear gain |
| Settled marks | count as wrong | +7.9 (+0.4 to +15.4) | 25 / 14 | 0.029 | not shown |
| First reading | count as right | +12.9 (+5.8 to +20.4) | 29 / 9 | below 0.001 | clear gain |
| Second reading | count as right | +13.3 (+6.3 to +20.8) | 27 / 7 | below 0.001 | clear gain |
| Settled marks | count as right | +13.3 (+6.3 to +20.8) | 29 / 8 | below 0.001 | clear gain |

Right answers out of 80:

| Scored by | Partly right answers | Model | Single search | Agent | Team |
|---|---|---|---|---|---|
| Keyword check | not detected | llama3.2 3B | 31 | 17 | 27 |
| Keyword check | not detected | qwen3.5 9B | 50 | 42 | 58 |
| Keyword check | not detected | gemma4 12B | 56 | 52 | 64 |
| First reading | count as wrong | llama3.2 3B | 34 | 23 | 24 |
| First reading | count as wrong | qwen3.5 9B | 46 | 45 | 56 |
| First reading | count as wrong | gemma4 12B | 52 | 50 | 60 |
| Second reading | count as wrong | llama3.2 3B | 34 | 23 | 22 |
| Second reading | count as wrong | qwen3.5 9B | 47 | 44 | 56 |
| Second reading | count as wrong | gemma4 12B | 53 | 51 | 60 |
| Settled marks | count as wrong | llama3.2 3B | 35 | 23 | 22 |
| Settled marks | count as wrong | qwen3.5 9B | 46 | 45 | 56 |
| Settled marks | count as wrong | gemma4 12B | 52 | 51 | 60 |
| First reading | count as right | llama3.2 3B | 45 | 35 | 45 |
| First reading | count as right | qwen3.5 9B | 61 | 53 | 67 |
| First reading | count as right | gemma4 12B | 66 | 61 | 68 |
| Second reading | count as right | llama3.2 3B | 42 | 32 | 44 |
| Second reading | count as right | qwen3.5 9B | 61 | 53 | 67 |
| Second reading | count as right | gemma4 12B | 66 | 61 | 67 |
| Settled marks | count as right | llama3.2 3B | 44 | 34 | 45 |
| Settled marks | count as right | qwen3.5 9B | 61 | 53 | 67 |
| Settled marks | count as right | gemma4 12B | 65 | 61 | 68 |

What one answer cost:

| Model | Approach | Median wait (s) | 95th percentile (s) | Model calls | Prompt tokens | Answer tokens |
|---|---|---|---|---|---|---|
| llama3.2 3B | Single search | 4.9 | 6.3 | 1.0 | 2,898 | 84 |
| llama3.2 3B | Agent | 10.3 | 18.0 | 4.2 | 5,416 | 360 |
| llama3.2 3B | Team | 26.9 | 40.9 | 7.4 | 17,589 | 675 |
| qwen3.5 9B | Single search | 12.9 | 16.2 | 1.0 | 3,052 | 144 |
| qwen3.5 9B | Agent | 23.0 | 46.4 | 3.4 | 6,179 | 354 |
| qwen3.5 9B | Team | 48.8 | 102.3 | 5.9 | 13,877 | 623 |
| gemma4 12B | Single search | 18.0 | 21.5 | 1.0 | 3,092 | 120 |
| gemma4 12B | Agent | 22.6 | 59.0 | 3.0 | 4,892 | 283 |
| gemma4 12B | Team | 73.0 | 128.5 | 5.8 | 13,367 | 564 |

The team's researchers ran one after another, so its wait is the whole time for
one answer. Running them at the same time wasn't measured. No answer failed or
ran out of time. In 4 of the team's 80 answers with llama3.2, the checker's
reply was unusable, and the team went on without it.

### The shorter documents

Pasting everything needs an estimated 282,000 tokens on the full documents, so
it was never sent. Such estimates ran 1.2 to 1.5 times too high in this test,
but the real number would still be far above the window. To let it compete, 19
of the 80 questions were asked again on two documents short enough to fit, with
a window of 24,576 tokens for every approach. Right answers out of 19 by the
settled marks, with partly right answers counted as wrong, then as right, and
the median wait:

| Model | Single search | Agent | Team | Paste everything |
|---|---|---|---|---|
| llama3.2 3B | 6 to 12 right, 4.7 s | 7 to 11 right, 6.0 s | 5 to 10 right, 22.6 s | 8 to 12 right, 33.2 s |
| qwen3.5 9B | 10 to 13 right, 12.4 s | 10 to 12 right, 16.4 s | 14 to 16 right, 48.2 s | 19 right, 57.7 s |
| gemma4 12B | 10 to 13 right, 17.3 s | 9 to 14 right, 20.8 s | 16 to 19 right, 75.4 s | 17 to 19 right, 95.9 s |

None of the three planned comparisons shows a clear difference here, by any
scoring, and 19 questions are too few to say more. These results are never
added to the main ones.

### How the answers were scored

1. **Keyword check:** looks for expected facts and known mistakes. It can miss
   a wrong answer, so nothing is concluded from it alone.
2. **Two blind readings:** two language models each read every answer next to
   the reference answer and the passages that support it, and could search the
   full documents. That is 1,245 answers or 1,187 different texts, including
   the repeated questions and the answers without documents. They weren't told
   which approach or model wrote one. They marked it right, partly right or
   wrong.
3. **Settling:** the two gave different marks to 36 texts, 19 of them in a
   comparison and 17 written without documents. Two more language models read
   those 36. They agreed on 26, and those marks were kept. The author decided
   the other 10.

Every table counts partly right answers both ways, because that choice matters
more than anything else here.

**How much the settling matters.** Every conclusion was also worked out with
all 36 marks as in the first reading, and with all as in the second.

- The main result stays the same: not worth it, and whether it is a clear loss
  depends on how partly right answers count.
- The team against the agent changes. With either reading alone the team is
  clearly ahead. With the settled marks it just misses when partly right
  answers count as wrong, so this depends on the scoring.
- The team against one search never becomes clear. With the second reading
  alone, whether it could be worth it depends on the scoring.
- For single models, only gemma4 changes: with either reading alone the agent
  is not worth it there, and with the settled marks that depends on the
  scoring.
- On the shorter documents nothing changes.

### Limits

- **Language models did most of the scoring.** All four readers are models from
  one company, and the second pair comes from the same model families as the
  first, so they can share mistakes.
- **The settling was changed after the run**, but before any score was opened.
  The plan had been that a person settles every difference. The two later
  readers called 32 and 33 of the 36 judgement calls.
- **The author decided the 10 from shortened versions** of the question, the
  reference answer and the answer, not from the full text. The author knew that
  the two later readers were never at "right" against "wrong" on these, but not
  what they had chosen. Two of the 10 marks match neither of them.
- **The readings weren't perfectly blind.** Some answers give their approach
  away in their own words, mostly those written without documents. The readers'
  setup also showed five commit titles that mention a team and a checker,
  though nothing that linked them to an answer. One whole answer and a few
  fragments were seen while the readings were being prepared, before the
  reading instructions were final.
- **A language model wrote the questions and reference answers**, all 88 (the
  80 and 8 for development). It never worked on the agent, the team or the
  scoring. Two others checked half of them each, and answered every question
  from the documents before they saw its reference answer. Of the 13 sampled
  for a second look, a person checked 4 and language models the other 9.
- **One label rule changed after a development answer was seen**, and before
  any of the 80 questions ran: for questions that ask a single yes or no, the
  right yes or no is enough.
- **The team has small advantages over the agent:** its one correction can read
  up to 12 new passages, the agent's 4. It sees its own draft when it rewrites,
  and the agent doesn't. The agent also often writes from fewer passages.
- **The search was improved before the test.** Each passage got its document's
  title and year, after it turned out that search mixed up the two editions,
  and before any model ran. Search still missed 15 of 56 quotes in a trial.
  That holds back every approach that searches.
- One run per question, one set of documents in one field, three models of 3B
  to 12B, one Mac. Larger models may behave differently.

### What you can check yourself

[The results file](../evals/published/2026-12-29_fair-test.json) holds the
scores, ranges, times and conclusions, and `pytest
tests/unit/test_fair_test_published.py` checks that the differences follow from
the right answers, and the conclusions from the ranges and exact tests. The
questions and answers aren't published, so nobody can tune on them. That also
means that you can't check single marks, or work out the ranges again. The same
test runs on the 8 development questions, which are public:

```bash
python -m evals run --set nist --modes standard,agentic,team --repeats 1 --model llama3.2:3b --out evals/results/nist-dev
```

## Protocol

| | |
|---|---|
| Questions | 42 human-reviewed cases in ten categories: 34 fully answerable, 3 partially answerable, 5 unanswerable |
| Corpus | Eight synthetic policy documents for a fictional company (including a two-column PDF page), version 1.0.0, checksummed |
| Repeats | 3 per question: **126 responses per system** |
| Scoring | Final labels **v1.3** and scorer **v1.2** for every figure here ([change log](EVALUATION_CHANGELOG.md)) |
| Generator | `llama3.2` 3B via Ollama, same model digest throughout, application-default temperature |
| Hardware | One local Apple Silicon Mac; latency is not a hosting benchmark |

### What the three systems shared, and what differed

| | Original RAGBase | Standard RAG | Agentic RAG |
|---|---|---|---|
| Code | Pre-upgrade commit `909df31`, run unchanged in an isolated interpreter | Current | Current |
| Questions, corpus, generator model | Shared | Shared | Shared |
| Embedding model, chunking (512 / 64) | Shared | Shared | Shared |
| Ingestion | Its own (no column-aware PDF reading) | Current (column-aware PDF reading) | Current |
| Retrieval components | Historical: semantic top 5 (keyword results never reached the output), reranker re-orders those 5 | Modern hybrid retriever: semantic + keyword search fused (20 candidates each), cross-encoder reranking | Same modern hybrid retriever as Standard |
| Retrieval orchestration | One search per question | One search per question | Simple route: one search. Complex route: planned sub-queries (up to 3) and, for comparisons, separate searches of selected documents (up to 5), plus at most one refinement search |
| Evidence per answer | 5 passages | 5 passages | Simple route: 5 passages. Complex route: 4 passages per sub-query search, or 2 per selected document for comparisons; deduplicated and capped at 12 passages |
| Citations | Free-form text references | Numbered evidence IDs | Numbered evidence IDs |
| Seeds | Unseeded | Fixed per repeat (1001–1003) | Fixed per repeat (1001–1003) |
| Model calls | One | One | Planner plus answer; on the complex route also claim verification and at most one refinement |

Because the original code differs in retriever, ingestion, citation style and
seeding, its results reflect that whole historical system. Standard and
Agentic RAG share the modern retrieval components, but differ in retrieval
orchestration, evidence gathering, model calls and claim-verification
behavior.

## Metric definitions

| Metric | Unit | Denominator per system |
|---|---|---|
| **Correct (keyword proxy)** — every reviewed required fact present and no known-wrong statement (including inconsistent before/after figures on comparison questions); for unanswerable questions, a refusal; for partially answerable ones, the available facts plus a statement that the rest is missing | Per response | 126 |
| **Read as right** — a language model read the answer against the source documents and marked it right, partly right or wrong; done twice ([details](#keyword-scores-and-two-readings)) | Per response | 126; the original code's answers were not read |
| **Wrongly declined** — a full refusal to a fully answerable question | Per response | 102 (34 questions × 3) |
| **Correctly declined** — a refusal to an unanswerable question | Per response | 15 (5 × 3) |
| **Expected evidence among the first 5 passages** — share of the question's expected evidence passages (matched by text and source document) found among the first five passages each system retrieved, in retrieval order. A fixed budget for comparability: the complex Agentic route can gather more passages (see above), which this metric does not count | Per response, then mean | 111 (37 questions with expected evidence × 3) |
| **Citations valid** — every cited ID refers to a retrieved passage, no invented references, and at least one citation unless the response declines | Per response | 126; not applicable to the original code |
| **Cited passages contain the expected evidence** — share of the passages a response cites that contain expected evidence from the expected document; averaged | Per cited passage within a response, then mean over responses | Responses that cited at least one passage on a question with expected evidence: 106 Standard, 103 Agentic; not applicable to the original code |
| **Expected facts' evidence cited** — share of the question's required facts whose evidence passage is among the cited passages; averaged | Per fact within a response, then mean over responses | 111; not applicable to the original code |
| **Model calls, retrieval calls, tokens** | Per response, mean | 126 (the original code's token counts were not recorded) |
| **Latency** — wall-clock time per response | Median and 95th percentile | 126 |
| **Paired outcome** — majority result over the three repeats | Per question | 42 |

"Not applicable" means the original code produces free-form references
rather than evidence IDs, so these citation metrics cannot be computed for
it; it does not mean a score of zero.

## Headline results

The correctness, declining, model-call, retrieval-call and latency figures
come from the scored answers in
[`evals/published/2026-10-15_llama3.2-3b.json`](../evals/published/2026-10-15_llama3.2-3b.json):
the final run's Standard and Agentic answers, and the Original answers from the
initial run. The retrieval, citation and token figures are not in that file.

| Metric | Original | Standard | Agentic |
|---|---|---|---|
| Correct (keyword proxy) | 0.71 (89/126) | 0.83 (104/126) | 0.79 (99/126) |
| Wrongly declined answerable questions | 0.09 (9/102) | 0.00 (0/102) | 0.04 (4/102) |
| Correctly declined unanswerable questions | 1.00 (15/15) | 1.00 (15/15) | 1.00 (15/15) |
| Expected evidence among the first 5 passages | 0.86 | 0.97 | 0.98 |
| Citations valid | n/a | 0.96 (121/126) | 0.97 (122/126) |
| Cited passages contain the expected evidence | n/a | 0.92 | 0.87 |
| Expected facts' evidence cited | n/a | 0.80 | 0.78 |
| Model calls per response | 1 | 1 | 3.4 |
| Retrieval calls per response | 1 | 1 | 1.6 |
| Prompt / completion tokens per response | not recorded | 693 / 35 | 2,151 / 170 |
| Latency, median / 95th percentile | 1.03 / 1.66 s | 0.82 / 1.42 s | 1.82 / 6.86 s |

On these 42 questions the agent got fewer answers right than the single search
(Standard RAG). It also made 3.4 times the model calls and took about twice as
long at the median (1.82 s against 0.82 s).

## Keyword scores and two readings

The keyword check looks for expected facts and known-wrong statements, so it
can pass an answer that says the opposite of the truth. For that reason a
language model read every different Standard and Agentic answer against the
source documents: 125 answers, covering all 252 responses. It did this twice,
in separate readings, without seeing which approach wrote an answer or how it
was scored. The Original code's answers were not read.

**No person has marked all the answers.** The readings can be wrong too. They
gave the same mark to 119 of the 125 answers. They were added after the keyword
scores were known, so they were not part of the original plan.

An answer is **partly right** when the right answer is there, but it is
contradicted, incomplete or mixed with something false. The readings file calls
this mark "mixed". The table counts these answers both ways, as wrong and as
right.

The notes that the agent adds after an answer (lines starting with ">") were
left out of both readings. Some of them warn that a statement could not be
confirmed.

| Scored by | Partly right answers | Agentic | Standard | Difference in points (95% range) | Questions only Agentic / only Standard got right | Exact test |
|---|---|---|---|---|---|---|
| Keyword check | not detected | 99/126 | 104/126 | -4.0 (-11.1 to +2.4) | 1 / 2 | 1.000 |
| First reading | count as wrong | 89/126 | 107/126 | -14.3 (-24.6 to -5.6) | 0 / 8 | 0.008 |
| Second reading | count as wrong | 91/126 | 108/126 | -13.5 (-23.8 to -4.8) | 0 / 7 | 0.016 |
| First reading | count as right | 99/126 | 113/126 | -11.1 (-21.4 to -1.6) | 1 / 5 | 0.219 |
| Second reading | count as right | 105/126 | 116/126 | -8.7 (-19.0 to +0.8) | 1 / 5 | 0.219 |

- **Difference** is Agentic minus Standard, averaged over the 42 questions. The
  95% range comes from redrawing the questions 100,000 times.
- **Questions only one got right** compares the result in most of the three
  runs. The **exact test** asks how often a split at least this uneven would
  happen by chance (a two-sided sign test).
- On this page, a gap is **clear** only if, in both readings, the 95% range
  leaves out zero and the exact test is below 0.05.

What the table shows:

- **All five rows point the same way**: the agent got fewer answers right.
- **How clear the gap is depends on how partly right answers are counted.** If
  they count as wrong, the gap is clear: both ranges leave out zero, and the
  exact test gives 0.008 and 0.016. If they count as right, it isn't: one of
  the two ranges includes zero, and the exact test gives 0.219 both times.
- **The keyword check alone doesn't separate the two.** Its range includes zero
  and its exact test gives 1.000. Only Agentic RAG was scored right on C02, and
  only Standard RAG on V05 and V06.
- **The two readings treated incomplete answers differently.** Nine responses
  (all six on M02, and one agent response each on M03, M04 and M05) are wrong
  in the first reading and partly right in the second. That is why the two
  readings differ in the "count as right" rows.
- **C02 is the agent's only win, and it rests on contradictions.** One of its
  passing answers says someone in probation is not allowed to work remotely at
  all and then gives two days. The other gives two days and then calls the
  limit unclear. If partly right answers count as
  wrong, the agent wins no question.

### Wrong answers that the keyword check passed

The keyword check passed eight agent answers that both readings mark wrong. It
passed no Standard answer that either reading marks wrong.

| Question | Agent runs | What the agent said | What the documents say |
|---|---|---|---|
| C04: do the two travel policies agree on when receipts are required? | 3 of 3 | They "do not agree" | They agree: above 25 dollars in both |
| V03: how did the flight length for business class change? | 3 of 3 | The 2024 policy does not specify one. They also say that economy is required for flights under eight hours | Eight hours or longer in 2024 |
| FP03: how much alcohol can be claimed per day under the 2024 policy? | 2 of 3 | "I don't have enough information". They also say that alcohol is not reimbursable under the 2023 policy | None: alcohol is not reimbursable in 2024 either |

It also failed twelve answers that both readings mark right: six from each
approach, on FP02 and M01. The six FP02 answers give the right approval rule,
but none says that the question's premise is wrong, which the reviewed answer
asks for.

The keyword scores have not been changed. Every mark, with reasons, is in
[`evals/published/2026-10-15_llama3.2-3b_readings.json`](../evals/published/2026-10-15_llama3.2-3b_readings.json).
To recompute the table from the published files, without a model:

```bash
python -m evals.readings
```

## By category (keyword proxy, per response)

| Category (questions) | Original | Standard | Agentic |
|---|---|---|---|
| Direct factual (8), citation precision (3), unanswerable (5) | 1.00 | 1.00 | 1.00 |
| Partially answerable (3) | 0.33 | 1.00 | 1.00 |
| Version comparison (6) | 1.00 | 0.94 | 0.72 |
| Conflicting information (4) | 0.83 | 0.75 | 0.92 |
| Two-step (2) | 0.00 | 0.83 | 0.67 |
| Regression (3) | 0.33 | 0.78 | 0.78 |
| Multi-document (5) | 0.47 | 0.40 | 0.27 |
| False premise (3) | 0.00 | 0.33 | 0.33 |

Categories are small (two to eight questions), so one question moves a
category score noticeably.

The same categories by keyword check and by reading, as the number of responses
right. For the readings, the first number counts partly right answers
as wrong, and the number in brackets counts them as right:

| Category (responses per approach) | Standard: keywords | First reading | Second reading | Agentic: keywords | First reading | Second reading |
|---|---|---|---|---|---|---|
| Direct factual (24) | 24 | 24 (24) | 24 (24) | 24 | 24 (24) | 24 (24) |
| Citation precision (9) | 9 | 9 (9) | 9 (9) | 9 | 8 (9) | 8 (9) |
| Unanswerable (15) | 15 | 15 (15) | 15 (15) | 15 | 15 (15) | 15 (15) |
| Partially answerable (9) | 9 | 9 (9) | 9 (9) | 9 | 9 (9) | 9 (9) |
| Version comparison (18) | 17 | 17 (17) | 17 (17) | 13 | 7 (10) | 9 (10) |
| Conflicting information (12) | 9 | 8 (9) | 8 (9) | 11 | 6 (8) | 6 (8) |
| Two-step (6) | 5 | 4 (5) | 5 (5) | 4 | 3 (4) | 3 (4) |
| Regression (9) | 7 | 7 (7) | 7 (7) | 7 | 7 (7) | 7 (7) |
| Multi-document (15) | 6 | 8 (9) | 8 (12) | 4 | 6 (7) | 6 (13) |
| False premise (9) | 3 | 6 (9) | 6 (9) | 3 | 4 (6) | 4 (6) |

The agent's keyword lead on conflicting information does not hold up when the
answers are read. The categories are too small to name a winner in any of them.

## A defect the evaluation found, and its fix

The first official run showed every Agentic comparison answer failing: the
comparison mode searched the first five documents **in alphabetical order**,
so with eight documents the two travel policies were never searched.
Document selection now uses documents named in the question (or by the
planner), or otherwise a relevance search. Each run below is scored with
the same final scorer; the pre-fix run is preserved unchanged.

| Agentic RAG | Initial run | After the source-selection fix | After a second fix |
|---|---|---|---|
| Correct (keyword proxy) | 0.66 (83/126) | 0.79 (99/126) | 0.79 (99/126) |
| Version comparison | 0.00 (0/18) | 0.72 (13/18) | 0.72 (13/18) |
| Wrongly declined answerable questions | 0.24 (24/102) | 0.06 (6/102) | 0.04 (4/102) |
| Comparison selections including the expected documents | — | 18 of 18 | 18 of 18 |

The second fix stopped answers containing facts plus "the evidence does not
specify…" from being treated as refusals; it did not change overall
correctness. Standard RAG's answers were byte-identical across all runs.

These are keyword scores. Only the final run's answers were read, so the gain
from the fix is measured by keywords only. Of the 13 final version-comparison
answers that passed, three are the wrong V03 answers listed above.

### Scorer changes, reported separately

Label and scorer revisions were applied to fixed sets of saved answers, one
change at a time, so their effect is visible separately from application
changes (keyword-proxy correctness):

| Scoring | Original | Standard | Agentic (initial) | Agentic (final) |
|---|---|---|---|---|
| Labels 1.0, scorer 1.1 (reproduces the original official scores) | 0.68 | 0.79 | 0.61 | 0.78 |
| + labels 1.1 (false-premise pattern catches active voice) | 0.68 | 0.76 | 0.59 | 0.75 |
| + labels 1.2 (contextual facts optional for three questions) | 0.71 | 0.83 | 0.63 | 0.79 |
| + scorer 1.2 (clause-level refusal detection) | 0.71 | 0.83 | 0.66 | 0.79 |
| + labels 1.3 (before/after consistency check) | 0.71 | 0.83 | 0.66 | 0.79 |

## Other components

| Component | Result | Unit |
|---|---|---|
| Claim verifier, challenge set | Wrongly accepted 1 of 14 unsupported claims; wrongly rejected 3 of 11 supported claims; none undecided | Per distinct labelled claim (25); temperature-0 repeats not counted as extra cases |
| Tabular Q&A | 6 of 9 functional cases correct (failures were extra filters added by the model); no security violations observed in checks of file state and blocked execution | Per case (9), identical across 3 runs |
| LLM judge (local `gemma3:12b`) | Matched 20 of 22 hand-written calibration answers (two known-incorrect answers passed); agreed with the keyword proxy on 26 of 30 subset judgments | Per calibration answer; per judgment |

The judge is supporting evidence only, not ground truth. It graded a subset
and did not do the two readings above.

## Limitations

- The keyword proxy can miss correct paraphrases and can be satisfied by
  answers that contain the right terms in a wrong statement; it is not
  semantic correctness. The LLM judge has passed wrong answers and failed
  correct ones.
- A language model did the two readings. They can be wrong, and both could make
  the same mistake. No person has marked all the answers.
- The agent was fixed on these same 42 questions, so they are not a fresh test
  of it.
- The wrongly-declined figures count only answers classed as full refusals.
  The two FP03 answers above open with "I don't have enough information" and
  are not counted.
- Citation validity shows that cited IDs refer to retrieved passages, not
  that the passages support the claims; the claim verifier is a small model
  with the error rates above.
- One small model (3B), one machine, 42 synthetic questions, small categories.
- Latency was measured locally and depends on hardware and answer length.
- The original system differs in more than its answering strategy (see the
  protocol), so the comparison with it is between whole systems.

## Reproducing

These commands were checked against the implemented command-line parser.
Clone with full history: the Original baseline is extracted from commit
`909df31`, which a shallow clone does not contain.

```bash
git clone https://github.com/Namantyagi2727/ragbase.git
cd ragbase
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements-dev.txt -c constraints.txt
```

Install Ollama from https://ollama.com, make sure it is running (the desktop
app, or `ollama serve` in another terminal), and pull the generator model:

```bash
ollama pull llama3.2
```

Run the benchmark — all 42 questions, all three systems, three repeats, base
seed 1000 (so the repeats use seeds 1001–1003), scored with labels 1.3 and
scorer 1.2:

```bash
python -m evals run --out evals/results/run-a --modes original,standard,agentic --repeats 3 --seed 1000 --labels 1.3 --scoring 1.2
```

This writes the records, `summary.csv` and `report.md` to
`evals/results/run-a` (ignored by git). The original run took about ten
minutes on the Apple Silicon Mac described above.

To compare two runs — for example a second run to see run-to-run variation —
score both with the same label and scorer versions (original-mode results
are taken from the first run):

```bash
python -m evals run --out evals/results/run-b --modes standard,agentic --repeats 3 --seed 1000 --labels 1.3 --scoring 1.2
python -m evals compare --run first=evals/results/run-a --run second=evals/results/run-b --labels 1.3 --scoring 1.2 --out evals/results/compare-a-b
```

Two caveats:

- The final run's scored answers are public, together with the Original
  answers from the initial run, in
  [`evals/published/2026-10-15_llama3.2-3b.json`](../evals/published/2026-10-15_llama3.2-3b.json).
  The agentic answers of the initial and post-fix runs, and the full traces of
  all runs, are kept locally and are not in the public repository. So the
  before-and-after and scorer-change tables on this page cannot be regenerated
  from the repository. A fresh run is an independent measurement of the same
  benchmark.
- Outputs depend on hardware, the Ollama version and the model build. With
  fixed seeds, Standard RAG's answers were byte-identical across separate
  runs on the machine used here; identical outputs on other machines or
  runtime versions are not guaranteed, and the Original baseline is
  unseeded.
