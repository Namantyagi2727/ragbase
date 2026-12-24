# Evaluation

How RAGBase was evaluated and what was found. These results are specific to
this benchmark and these conditions. They are not a general accuracy,
reliability or hallucination-rate claim.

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
