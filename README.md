# RAGBase

**Local-first document Q&A that compares Standard and Agentic RAG — with inspectable citations, a bounded LangGraph agent, and an evaluation that reports where each approach falls short.**

[![CI](https://github.com/Namantyagi2727/ragbase/actions/workflows/ci.yml/badge.svg)](https://github.com/Namantyagi2727/ragbase/actions/workflows/ci.yml)
[![Python](https://img.shields.io/badge/Python-3.12-3776AB?style=flat-square&logo=python&logoColor=white)](https://python.org)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.66-FF4B4B?style=flat-square&logo=streamlit&logoColor=white)](https://streamlit.io)
[![LangGraph](https://img.shields.io/badge/LangGraph-agent-1C3C3C?style=flat-square)](https://langchain-ai.github.io/langgraph/)
[![Ollama](https://img.shields.io/badge/Ollama-local-black?style=flat-square)](https://ollama.com)
[![License](https://img.shields.io/badge/License-MIT-22c55e?style=flat-square)](LICENSE)

RAGBase answers questions about your own documents and shows its work: every
answer cites numbered passages you can open, and the optional agent mode
shows how it planned, searched and checked its claims. It runs entirely on
your machine with [Ollama](https://ollama.com) by default.

## Two ways to see it

| | Web page | Full local app |
|---|---|---|
| Where | **https://namantyagi2727.github.io/ragbase/** | Your machine (`streamlit run app.py`) |
| Answers | **Recorded runs** of the real pipeline, replayed at their recorded speed. **No live model** | Live answers from your local Ollama model |
| Documents | A made-up company's documents | Your own uploads, indexed per session |
| Questions | Ten recorded questions; no free-text input | Anything you ask |

The page shows a single search (Standard RAG) and the agent (Agentic RAG)
answering the same question. Every sentence with a citation opens the source
page it points to. A second view shows the results: the
[fair test](#is-an-agent-worth-it-the-fair-test) on 80 new questions, and the
first test with all its 42 questions. You need to install nothing
to use it. To try your own
documents and questions, run the app locally.

To run the page on your machine (Node 23.6 or newer):

```bash
cd web && npm ci && npm run dev
```

Its data files in `web/public/data/` are made from the recorded runs and the
saved benchmark answers by `python scripts/export_web_data.py`.

The page replaces the earlier [Streamlit showcase](https://ragbase-showcase.streamlit.app/)
as the public demo. The showcase replays the same recordings, with agent
traces and verification results.

![Streamlit showcase: recorded Standard and Agentic answers side by side](docs/images/showcase-compare.png)

## Engineering highlights

- **Hybrid retrieval** — FAISS semantic search and TF-IDF keyword search
  fused with reciprocal-rank fusion, then cross-encoder reranking.
- **Inspectable citations** — answers cite numbered evidence (`[1]`, `[2, 3]`);
  IDs are validated against the retrieved passages, and cited passages are
  shown separately from those retrieved but not used.
- **Agentic RAG with LangGraph** — a bounded workflow that plans sub-queries,
  selects documents for comparisons, verifies claims against their
  citations and refines at most once, with a structured execution trace.
- **Honest verification wording** — a citation or a verifier verdict is
  presented as evidence about an answer, never as proof that it is correct.
- **A fair test of agents** — 80 locked questions, three
  models, one search against an agent and a team of agents, with the rules set
  before the run ([results](#evaluation), [full evaluation](docs/EVALUATION.md)).
- **CI/CD** — linting, unit and integration tests on every pull request, a
  manually triggered live-inference workflow, a GitHub Pages workflow for the
  web page, and a pinned deployment for the Streamlit showcase.

## Features

| | |
|---|---|
| **Standard RAG** | One hybrid search, one model call, numbered citations checked for validity |
| **Agentic RAG** | LangGraph workflow: plan → retrieve → write → verify → (refine) → finish, bounded by time, revision and search limits |
| **Comparison questions** | Documents named in the question (or by the planner) are searched separately; otherwise a relevance search chooses them |
| **Claim verification** | Deterministic checks (citation IDs, numbers present in the cited text) plus per-claim model verdicts; results shown as checked, partly checked or not checked |
| **Multi-format ingestion** | PDF (with column-aware extraction for two-column pages), DOCX, TXT, CSV, Excel, and images via OCR |
| **Tabular Q&A** | Questions over CSV/Excel answered with allowlisted dataframe operations; model output is never executed as code |
| **Inference backends** | Direct local Ollama (default) or an optional [Prism](docs/PRISM.md) gateway with fail-closed provider verification |
| **MCP server** | An AI tool can list and search your indexed documents, and check a claim against them ([how to connect it](#use-it-from-an-ai-tool-mcp-server)) |
| **Session-isolated uploads** | Each browser session indexes its uploads in its own temporary workspace |

![Local app: a live Standard RAG answer with citations, the mode selector and the inference panel](docs/images/local-standard.png)

## How it works

```mermaid
flowchart LR
    D["Documents"] --> I["Ingestion<br/>column-aware PDF · OCR · chunking"]
    I --> X[("FAISS + TF-IDF index")]
    Q["Question"] --> M{"Mode"}
    M -->|Standard| S["Hybrid search → rerank →<br/>one cited answer"]
    M -->|Agentic| A["LangGraph: plan → retrieve →<br/>write → verify → refine"]
    X --> S
    X --> A
    S --> O["Answer, citations,<br/>evidence"]
    A --> O2["Answer, citations,<br/>evidence, verification,<br/>execution trace"]
```

Detailed diagrams — ingestion, retrieval, the agent graph, verification
states, the Prism gateway and the local/showcase split — are in
**[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)**.

<p>
  <img src="docs/images/showcase-agent-trace.png" alt="Agent execution summary for a comparison question" width="360">
  <img src="docs/images/showcase-documents.png" alt="Source document viewer showing a two-column PDF page read column by column" width="480">
</p>

*Left: the agent's execution summary for a comparison question (recorded run) — it searched exactly the two policy versions, and its citation checks flagged two figures that don't appear in the passages they cite. Right: the source-document viewer.*

## Quickstart (local, Python 3.12)

Prerequisites: **Python 3.12** (the tested version), **[Ollama](https://ollama.com)**, and optionally **Tesseract OCR** (`brew install tesseract` or `apt install tesseract-ocr`) — needed only for images and scanned PDF pages.

```bash
git clone https://github.com/Namantyagi2727/ragbase.git
cd ragbase
python3.12 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt -c constraints.txt
ollama pull llama3.2               # the default model; Ollama must be running
streamlit run app.py
```

Open http://localhost:8501, upload documents, click **Build Index**, choose
**Standard RAG** or **Agentic RAG**, and ask a question. The first run
downloads the embedding and reranking models from Hugging Face.

`constraints.txt` pins every dependency version used in CI, so a fresh
install matches what was tested. To preview the Streamlit showcase locally
(only Streamlit needed): `pip install -r showcase/requirements.txt`, then
`streamlit run showcase/streamlit_app.py`.

### Development

```bash
pip install -r requirements-dev.txt -c constraints.txt
ruff check .
pytest tests/unit                  # no models needed
pytest tests/integration           # real embedding models; live Ollama/Prism tests skip if unavailable
```

## Use it from an AI tool (MCP server)

MCP (Model Context Protocol) is a common way to give an AI tool new abilities.
RAGBase's MCP server lets such a tool search the documents you have indexed and
name its sources. It runs on your machine and only reads. The AI tool starts it
and talks to it over standard input and output, so it opens no network port.

| Tool | What it gives back | Needs Ollama |
|---|---|---|
| `list_documents` | The names of the indexed documents, and how many passages each has | no |
| `search_documents` | The passages closest to a question (5, or up to 10), each with its document, place and passage number. It can search a single document | no |
| `check_claim` | Whether the passages you name support one sentence: `supported`, `partly_supported` or `not_supported`, or `no_verdict` if it wasn't judged | yes |

### Connect it

1. Set RAGBase up as in the [Quickstart](#quickstart-local-python-312), and add
   the MCP package to the same environment. 2.3.0 is the tested version:

   ```bash
   pip install "mcp==2.3.0" -c constraints.txt
   ```

2. Put your files in `uploaded_docs/` and build the index. This does it with two
   of the sample documents:

   ```bash
   mkdir -p uploaded_docs
   cp evals/corpus/travel_policy_*.txt uploaded_docs/
   python ingest.py
   ```

   Files uploaded in the app are not included, because the app keeps them in a
   temporary index. After a change, run `python ingest.py` again. The server
   notices by itself. To remove the last document too, delete `ragbase_index/`:
   with an empty folder, `ingest.py` keeps the old index.

3. Tell your AI tool how to start the server. Where this goes depends on the
   tool. Many take an entry like this one, with full paths:

   ```json
   {
     "mcpServers": {
       "ragbase": {
         "command": "/path/to/ragbase/.venv/bin/python",
         "args": ["/path/to/ragbase/mcp_server"]
       }
     }
   }
   ```

If you have never asked a question in the app, the model that sorts the search
results isn't on your machine yet. The search still works, in a rougher order,
and says so. To download the model, add `"env": {"HF_HUB_OFFLINE": "0"}` after
`args`, search once (this took about a minute here), and remove it again.
`OLLAMA_MODEL` and `OLLAMA_BASE_URL` can go into `env` too.

### An example

Real replies, shortened, with the two sample documents and `llama3.2`:

```
search_documents  question: What is the daily meal allowance for domestic travel?
                  document: travel_policy_2024.txt
  passage 697626ef5f1bab79, travel_policy_2024.txt
  "... The daily meal allowance for domestic travel is increased to 60 dollars. ..."

check_claim       claim: The daily meal allowance for domestic travel is 60 dollars.
                  passages: 697626ef5f1bab79
  supported       The passages state it.

check_claim       claim: The daily meal allowance for domestic travel is 45 dollars.
                  passages: 697626ef5f1bab79
  not_supported   Numbers that are not in the passages: 45.
```

(`check_claim` also takes the question, left out here. 45 dollars is the figure
in the 2023 policy.)

### Limits

- **The AI tool reads your passages and document names.** The server itself
  sends them nowhere else, apart from the model that `check_claim` uses, which is
  your local Ollama by default. But if your AI tool works with a model in the
  cloud, what it reads leaves your machine.
- **A document can try to mislead the AI tool.** Passages are marked as text
  from a document and not as instructions, but that can't guarantee that a tool
  ignores what they say.
- **Give `check_claim` one passage, or two if the claim needs both.** With more,
  `llama3.2` often gives no verdict. In a small trial on the sample documents,
  14 true sentences were checked against the top search results. All 14 came back
  as supported with one passage, 9 with two, 4 with three and none with five. The
  rest got `no_verdict`. All 8 false sentences were rejected with one or two
  passages.
- **It is a second opinion, not proof.** It uses the agent's claim verifier with
  your Ollama model. In an earlier test, with one or two passages per case and
  `llama3.2`, that verifier wrongly accepted 1 of 14 unsupported claims and
  wrongly rejected 3 of 11 supported ones
  ([results](docs/EVALUATION.md#other-components)). It can also stumble over
  documents that disagree: given both travel policies, it called the 45 dollars
  not supported in three of three tries, although the 2023 policy says so.
- **It doesn't judge some negative sentences**: those saying that something is
  missing, and wording such as "does not cover" or "is not provided", even if a
  passage says exactly that. They get `no_verdict`.
- **Without Ollama**, `check_claim` answers `no_verdict` and says why. The other
  two tools don't need it.
- **A bigger model makes `check_claim` slow.** On the Mac used here a check took
  about a second with `llama3.2`, and 26 to 123 seconds with `qwen3.5` 9B. An AI
  tool may not wait that long. One reply may take 120 seconds
  (`RAGBASE_LLM_TIMEOUT_S`), and an unreadable one is asked for once more.
- **Search returns the closest passages**, even if none of them answers the
  question.
- **Only use an index that you built yourself.** Its files are Python pickles,
  which can run code when they are opened. On macOS and Linux the server refuses
  an index that belongs to another user (except root) or that everyone can change.
- **Sizes:** a question has up to 300 characters and a claim up to 500. A check
  takes up to 8 passages with 6,000 characters together. Long passages and
  replies are cut, and the reply says so.
- **Tested so far:** on macOS, with the MCP package's own client, started from an
  entry like the one above. It hasn't been tried in an AI tool or on Windows yet.
  The tests that need the MCP package are skipped when it isn't installed, which
  is also the case in CI.

## Configuration

Defaults live in [`config.py`](config.py); model, chunking and retrieval
settings can also be changed in the app's sidebar.

| Setting | Environment variable | Default |
|---|---|---|
| Ollama model | `OLLAMA_MODEL` | `llama3.2` |
| Ollama server | `OLLAMA_BASE_URL` | `http://localhost:11434` |
| Backend | `RAGBASE_LLM_BACKEND` | `ollama` (or `prism`, see [PRISM.md](docs/PRISM.md)) |
| Embedding model | `RAGBASE_EMBED_MODEL` | `all-MiniLM-L6-v2` |
| Agent refinement rounds / time budget | `RAGBASE_AGENT_MAX_REVISIONS` / `RAGBASE_AGENT_TIME_BUDGET_S` | `1` / `180` |
| Upload limits | `RAGBASE_MAX_UPLOAD_MB` / `RAGBASE_MAX_UPLOAD_FILES` | `50` / `50` |
| Question length limit | `RAGBASE_MAX_QUESTION_CHARS` | `2000` |
| Tabular Q&A | `RAGBASE_TABULAR_QA` | on |

Chunk size (512), overlap (64), top-k (5), the fused candidate pool (20) and
the reranker (`cross-encoder/ms-marco-MiniLM-L-6-v2`) are set in `config.py`.

## Evaluation

### Is an agent worth it? The fair test

**No, not in this test.** On 80 new questions, with three local models, the
agent got fewer answers right than one search, whichever way the answers were
scored. A team of agents (a lead, researchers and a checker) got a few more
right than one search, but too few to rule out chance, and it took about 4 to
5.5 times as long.

Nothing was tuned on these questions. A language model wrote them and others
checked them. They were locked with a checksum, together with the approaches
and the rules for every conclusion, before the one real run (finished
2026-12-29). They ask about six long documents, the 2017 and 2025 editions of
NIST's Digital Identity Guidelines, and the mix favours an agent: several
documents, two steps, comparing editions, conflicting rules, and questions the
documents don't answer.

Right answers out of 80, by the settled marks, and the median wait. The first
number counts partly right answers as wrong, the second counts them as right:

| Model | Single search | Agent | Team |
|---|---|---|---|
| llama3.2 3B | 35 to 44 right, 4.9 s | 23 to 34 right, 10.3 s | 22 to 45 right, 26.9 s |
| qwen3.5 9B | 46 to 61 right, 12.9 s | 45 to 53 right, 23.0 s | 56 to 67 right, 48.8 s |
| gemma4 12B | 52 to 65 right, 18.0 s | 51 to 61 right, 22.6 s | 60 to 68 right, 73.0 s |

The same comparison by all seven ways of scoring, in percentage points,
averaged over the three models. The rows are the same answers scored in
different ways, not seven separate tests. **Bold** means clear by the rules set
before the run:

| Scored by | Partly right answers | Agent minus single search (95% range) | Team minus single search (97.5% range) | Team minus agent (97.5% range) |
|---|---|---|---|---|
| Keyword check | not detected | **-10.8 (-17.5 to -4.2)** | +5.0 (-2.5 to +12.9) | **+15.8 (+8.3 to +23.3)** |
| First reading | count as wrong | -5.8 (-12.5 to +0.8) | +3.3 (-4.6 to +11.7) | **+9.2 (+1.7 to +17.1)** |
| Second reading | count as wrong | -6.7 (-13.3 to 0.0) | +1.7 (-5.8 to +9.6) | **+8.3 (+1.3 to +15.8)** |
| Settled marks | count as wrong | -5.8 (-12.9 to +0.8) | +2.1 (-5.8 to +10.4) | +7.9 (+0.4 to +15.4) |
| First reading | count as right | **-9.6 (-15.8 to -3.8)** | +3.3 (-4.2 to +10.8) | **+12.9 (+5.8 to +20.4)** |
| Second reading | count as right | **-9.6 (-15.4 to -4.2)** | +3.8 (-3.3 to +10.8) | **+13.3 (+6.3 to +20.8)** |
| Settled marks | count as right | **-9.2 (-15.4 to -3.3)** | +4.2 (-2.9 to +11.7) | **+13.3 (+6.3 to +20.8)** |

- **The agent wasn't worth it.** In every row, even the best end of the range
  is below the 10-point gain that was set as worthwhile. Whether it was clearly
  *worse* depends on the scoring: yes by the keyword check and if partly right
  answers count as right, no if they count as wrong. The gap is widest with the
  smallest model. With each of the two larger ones the agent is only one answer
  behind by the settled marks if partly right answers count as wrong, so for
  those models alone, whether it is worth it depends on the scoring.
- **The team didn't clearly beat one search.** It was 1.7 to 5.0 points ahead
  on average, and every range includes zero. With the two larger models it was
  ahead in every row, with the smallest it was behind in four of the seven.
  None of that is clear for any single model. Whether the team could still be
  worth it depends on the scoring.
- **The team was ahead of the single agent in every row**, clearly in six of
  the seven. In the seventh it just misses (0.029 in the exact test, where
  0.025 is needed), so by the rules this one *depends on the scoring*.
- **Pasting everything into the prompt didn't fit**: an estimated 282,000
  tokens, against a window of 12,288. On a shorter set of documents, with 19 of
  the same questions, it got 17 to 19 right with the two larger models and 8 to
  12 with the smallest. No comparison there was clear, and none with pasting
  everything was planned.

**Who scored it.** Language models did most of it. Two of them read all 1,245
answers (also those to the 19 repeated questions, and those written without
documents) without being told which approach wrote them. They disagreed on 36
different texts. The plan was that a person settles those. After the run, but
before any score was opened, this was changed: two more language models read
the 36 and settled the 26 they agreed on, and the author settled the other 10
from shortened versions. Most of the 36 were judgement calls. The settled marks
are what turns the team's lead over the agent from clear into "depends on the
scoring". All four readers are models from one company, so they can share
mistakes.

The scores, ranges, times and conclusions are in
[evals/published/2026-12-29_fair-test.json](evals/published/2026-12-29_fair-test.json).
The questions stay unpublished. How the test was built and scored, and its
limits: [docs/EVALUATION.md](docs/EVALUATION.md#the-fair-test).

### The first test: 42 questions, one small model

This earlier test (October 2026) led to the fair one. It uses a small made-up
set of documents, and the agent had been fixed on the same questions.

RAGBase was evaluated on **42 human-reviewed questions** over a synthetic
eight-document corpus, with **three repeats** of each question, comparing
three systems on one local machine:

- **Shared by all three:** the question set and reviewed labels, the corpus,
  the generator model (`llama3.2` 3B via Ollama, same model digest), the
  embedding model and chunking (512 characters, 64 overlap).
- **Different:** the **original pre-upgrade code** (commit `909df31`) ran
  with its own ingestion (no column-aware PDF reading), its historical
  retriever (in practice semantic search only, with the reranker re-ordering
  those five results), free-form citations, and **unseeded** generation.
  **Standard** and **Agentic RAG** share the current ingestion and modern
  hybrid retriever (semantic and keyword search fused, reranked from 20
  candidates) and use **fixed seeds** per repeat, but differ in retrieval
  orchestration and evidence gathering: Standard RAG uses one search and
  five passages; the agent's complex route runs planned and per-document
  searches and can gather up to 12 passages. The agent also adds claim
  checks and refinement, so it makes more model calls.

Every score uses the final labels (v1.3) and scorer (v1.2). What was
measured, each separately:

- **Correctness (keyword proxy)**, per response: the answer contains every
  reviewed required fact and no known-wrong statement. This is not
  human-verified semantic accuracy.
- **Abstention**, per response: declining the unanswerable questions, and
  wrongly declining the answerable ones.
- **Citations**, per response: whether the answer's citations are valid
  (every cited ID refers to a retrieved passage, no invented references, and
  at least one citation unless it declines); separately, what share of the
  cited passages contain the expected evidence from the expected document. The original code's
  free-form citations make these not applicable to it.
- **Retrieval and cost**, per response: share of the expected passages
  among the first five each system retrieved (a fixed budget; the agent may
  gather more); model calls, tokens and latency.
- **Verifier challenge set** (per labelled claim), **tabular security suite**
  (per case), and a calibrated local **LLM judge** used as supporting
  evidence only.
- **Two readings**, per response: a language model read every Standard and
  Agentic answer against the source documents, twice, because the keyword
  check can pass a wrong answer. No person has marked all the answers.

Findings: on these 42 questions the agent got **fewer answers right** than the
single search (Standard RAG). It also made 3.4 times the model calls and took
about twice as long at the median (1.82 s against 0.82 s). The keyword check
and both readings point the same way. How clear the gap is depends on how
partly right answers are counted ([results](#results)). The
benchmark exposed two genuine agent defects — comparison questions searched
documents in alphabetical order, and partly hedged answers were treated as
refusals — which were fixed and re-measured in separately labelled runs.
Label and scoring changes are versioned and reported separately from
application changes ([change log](docs/EVALUATION_CHANGELOG.md)).

#### Results

42 questions × 3 repeats = **126 responses per system**; final labels v1.3,
scorer v1.2; `llama3.2` 3B via Ollama on one Apple Silicon Mac. The original
code differs from the other two in retriever, ingestion, citation style and
seeding (see above), so its row reflects the whole historical system, not
just its answering strategy.

| Metric (unit · denominator per system) | Original RAGBase | Standard RAG | Agentic RAG |
|---|---|---|---|
| Correct, keyword proxy (per response · 126) | 0.71 (89/126) | 0.83 (104/126) | 0.79 (99/126) |
| Wrongly declined an answerable question (per response · 102 responses to the 34 fully answerable questions) | 0.09 (9/102) | 0.00 (0/102) | 0.04 (4/102) |
| Expected evidence among the first 5 passages retrieved — a fixed budget; the agent can gather more (mean per-response share · 111 responses to the 37 questions with expected evidence) | 0.86 | 0.97 | 0.98 |
| Model calls per response (mean · 126) | 1 | 1 | 3.4 |
| Latency per response, median / 95th percentile (wall clock · 126) | 1.03 / 1.66 s | 0.82 / 1.42 s | 1.82 / 6.86 s |

**The keyword check passed wrong answers, so the answers were also read.** A
language model read each of the 125 different Standard and Agentic answers
(252 responses) against the source documents, twice, in separate readings. It
did not see which approach wrote an answer or how it was scored. An answer is
**partly right** when the right answer is there, but it is contradicted,
incomplete or mixed with something false. The keyword scores are unchanged and
shown first:

| Scored by | Partly right answers | Agentic | Standard | Difference in points (95% range) | Questions only Agentic / only Standard got right | Exact test |
|---|---|---|---|---|---|---|
| Keyword check | not detected | 99/126 | 104/126 | -4.0 (-11.1 to +2.4) | 1 / 2 | 1.000 |
| First reading | count as wrong | 89/126 | 107/126 | -14.3 (-24.6 to -5.6) | 0 / 8 | 0.008 |
| Second reading | count as wrong | 91/126 | 108/126 | -13.5 (-23.8 to -4.8) | 0 / 7 | 0.016 |
| First reading | count as right | 99/126 | 113/126 | -11.1 (-21.4 to -1.6) | 1 / 5 | 0.219 |
| Second reading | count as right | 105/126 | 116/126 | -8.7 (-19.0 to +0.8) | 1 / 5 | 0.219 |

- **The agent got fewer answers right on these 42 questions**, however they
  are scored. If partly right answers count as wrong, both readings show a
  clear gap. If they count as right, the gap isn't clear: one
  of the two ranges includes zero, and the exact test gives 0.219 both times.
- **The keyword check passed eight agent answers that both readings mark
  wrong**, and no such Standard answer: C04 in 3 of 3 runs, V03 in 3 of 3 and
  FP03 in 2 of 3. For example, C04 asks whether the two travel policies agree
  on when receipts are required. They do, but the agent said they "do not
  agree". It passed because it mentions the 25-dollar limit.
- **The readings can be wrong too.** A language model did them, and no person
  has marked all the answers. The Original code's answers were not read. The
  marks and reasons are in
  [evals/published/2026-10-15_llama3.2-3b_readings.json](evals/published/2026-10-15_llama3.2-3b_readings.json),
  and `python -m evals.readings` recomputes the table without a model.
- This is one model (`llama3.2` 3B), one machine and 42 questions. The agent
  was also fixed on these same questions, so they are not a fresh test of it.
- The agent cost more: 3.4 times the model calls, and about twice the time at
  the median (1.82 s against 0.82 s).
- The categories are too small to name a winner. The agent is ahead in two of
  them, each in only one of the five scorings above:
  - Conflicting information, by the keyword check (11 of 12 against 9). That
    lead comes from C02, where its two passing answers contradict themselves.
    Both readings put Standard RAG ahead there.
  - Multi-document questions, in the second reading if partly right answers
    count as right (13 of 15 against 12). The other four scorings put Standard
    RAG ahead there.
- **The evaluation found an agent defect**: comparison questions searched
  documents in alphabetical order. After the fix, in a separately labelled
  run scored with the same final scorer, Agentic RAG's keyword-proxy
  correctness rose from **0.66 (83/126) to 0.79 (99/126)**. The pre-fix
  results are preserved. The answers from before the fix were not read, so
  this gain is measured by the keyword check only.
- **Keyword-proxy correctness** means the response contains every reviewed
  required fact and no known-wrong statement. It is not human-verified
  semantic accuracy, and these figures are specific to this benchmark —
  not a measure of production accuracy or hallucination rates. The claim
  verifier, tabular feature and LLM judge each have documented error rates.

Every scored answer behind the table's correctness, declining, model-call and
latency figures is in
[evals/published/2026-10-15_llama3.2-3b.json](evals/published/2026-10-15_llama3.2-3b.json).
The answers behind the earlier 0.66 (83/126), from before the fix, are not in
that file.

Metric definitions, citation results, categories, the defect and its fix,
verifier, tabular and judge results, and limitations:
**[docs/EVALUATION.md](docs/EVALUATION.md)**.

### Run the benchmark yourself

With Ollama running and `llama3.2` pulled (and a full clone, since the
original baseline is extracted from commit `909df31`):

```bash
python -m evals run --out evals/results/run-a --modes original,standard,agentic --repeats 3 --seed 1000 --labels 1.3 --scoring 1.2
```

This writes the records, `summary.csv` and `report.md` to
`evals/results/run-a` (ignored by git); the full run took about ten minutes
on the Mac used above. A fresh run is an independent measurement: outputs can
differ across machines and Ollama versions. Comparing runs and other options
are in [docs/EVALUATION.md](docs/EVALUATION.md#reproducing).

## CI/CD and testing

**Automatic** — on every pull request and every push to `main`
([`ci.yml`](.github/workflows/ci.yml)), installed with `constraints.txt`:

| Job | What it runs | Models |
|---|---|---|
| Lint | `ruff check .` | none |
| Unit tests | `pytest -m "not integration and not live"` — retrieval, citations, the agent graph, the verifier, the evaluation metrics and harness, tabular security, both Streamlit apps and the showcase restrictions | none; LLM calls use scripted fake models |
| Integration | `pytest -m "integration and not live"` — retrieval and indexing with the real embedding and reranker models, session-isolated uploads | real embedding and reranker models; **no LLM** |
| Web page | type check, tests and build of `web/` | none |

No real LLM runs in automatic CI.

**Manual** — the [live evaluation workflow](.github/workflows/eval-live.yml)
is triggered by hand from GitHub Actions. It installs Ollama on a CPU runner,
runs a 15-question subset (`ci_subset`) with real `llama3.2:3b` inference,
scores it with labels 1.3 and scorer 1.2, and uploads the results as an
artifact. It is labelled "development": it checks that the pipeline works end
to end and does not replace the full local benchmark. Its job summary shows
status, configuration and runtime only.

**Local only** — tests marked `live` need a running Ollama server (and, for
Prism, a configured gateway and key). They are excluded from CI and skip
automatically when the service is unavailable:

```bash
pytest -m live
```

**Deployment** — the web page is built from `web/` and published to GitHub
Pages by [`pages.yml`](.github/workflows/pages.yml). The Streamlit showcase
runs from the `showcase-deploy` branch on
Streamlit Community Cloud and redeploys automatically when that branch
changes; see [docs/DEPLOYMENT.md](docs/DEPLOYMENT.md#updating-the-deployment).

## Security and privacy

- **Local by default** — with the Ollama backend, documents and questions
  never leave your machine. Streamlit usage statistics are disabled.
- **MCP server** — if you connect an AI tool, it reads the passages it asks
  for, and may send them to its own model ([limits](#limits)).
- **Optional Prism gateway** — offered only when configured. Prism's
  guardrails can block prompts, and it caches responses for an hour, so
  document-derived text is held there; RAGBase rejects answers from
  providers outside an allowlist (fail closed). See [PRISM.md](docs/PRISM.md).
- **Untrusted content** — document text is treated as data in every prompt;
  model answers are rendered as escaped text (not Markdown), so injected
  content cannot load remote images or disguise links.
- **No code execution** — spreadsheet questions use allowlisted operations.
- **Uploads** — safe file names, size and count limits, per-session workspaces.
- **Streamlit showcase** — read-only, recorded runs, no inference or tabular
  code loaded; details and residual risks in [DEPLOYMENT.md](docs/DEPLOYMENT.md).

## Known limitations

- In both tests the agent got fewer answers right than a single search, and it
  costs more model calls and time. How clear the gap is depends on how partly
  right answers are counted.
- Multi-document questions remain weak in both modes, and neither corrected
  the false premise in question FP01 without contradicting itself. On FP02 all
  six Standard and Agentic answers give the right approval rule, but none says
  that the question's premise is wrong.
- The claim verifier is a small model: it rejects some supported claims and
  accepts some incorrect ones. Citations show provenance, not correctness.
- Tabular Q&A answers most but not all questions in its test suite.
- Both tests ran on one machine with small local models (3B to 12B). Language
  models did most of the scoring. The keyword check, the LLM judge and the
  readings can all be wrong.
- Not a production service: no authentication, multi-user deployment or
  persistent storage beyond the local index.

## Repository guide

```
app.py                  Streamlit entry point (local app or showcase)
ui/                     Local app, showcase, answer/citation/trace rendering, theme
agent/                  LangGraph workflow, document selection, claim verifier
retriever.py            Hybrid retrieval, reranking, Standard RAG chain
ingest.py               Loading, column-aware PDF extraction, OCR, chunking, indexing
citations.py            Evidence IDs, citation validation, abstention detection
tabular.py              Allowlisted tabular Q&A
llm/                    Ollama and Prism clients
mcp_server/             MCP server: list, search and check a claim from an AI tool
evals/                  Benchmark corpus, reviewed labels, harness, metrics, reports
web/                    Static web page that replays the recorded runs
showcase/               Streamlit showcase entry point, recorded runs, curated questions
scripts/                Showcase recorder, data exports, Prism helpers
tests/                  Unit and integration tests
docs/                   Architecture, evaluation, deployment, evaluation change log, Prism, demo, development log
```

| Document | Contents |
|---|---|
| [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) | Diagrams of every component |
| [docs/EVALUATION.md](docs/EVALUATION.md) | Evaluation protocol, metric definitions, full results and limitations |
| [docs/DEMO.md](docs/DEMO.md) | A short guided walkthrough |
| [docs/DEPLOYMENT.md](docs/DEPLOYMENT.md) | Web page and showcase deployment, measurements, security checklist |
| [docs/EVALUATION_CHANGELOG.md](docs/EVALUATION_CHANGELOG.md) | Label, scoring and output versions |
| [docs/PRISM.md](docs/PRISM.md) | Optional gateway backend and its privacy behaviour |
| [docs/DEVELOPMENT_LOG.md](docs/DEVELOPMENT_LOG.md) | Engineering log of each phase and decision |
| [BENCHMARKS.md](BENCHMARKS.md) | Historical latency benchmark (October 2026, earlier code) |

## Stack

Python 3.12 · [LangChain](https://python.langchain.com) · [LangGraph](https://langchain-ai.github.io/langgraph/) ·
[FAISS](https://github.com/facebookresearch/faiss) · [scikit-learn](https://scikit-learn.org) TF-IDF ·
[sentence-transformers](https://sbert.net) embeddings and cross-encoder ·
[Ollama](https://ollama.com) · [Streamlit](https://streamlit.io) ·
[pdfplumber](https://github.com/jsvine/pdfplumber) · [Tesseract](https://github.com/tesseract-ocr/tesseract) ·
pydantic · pytest · ruff · GitHub Actions

## License

MIT — see [LICENSE](LICENSE).
