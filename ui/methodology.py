"""
ui/methodology.py — How RAGBase was evaluated, and the limits of that evaluation.

Deliberately contains no numerical results: those are in docs/EVALUATION.md.
The qualitative findings below are the reviewed conclusions.
"""

from __future__ import annotations

TEXT = """
### What was compared

| System | What it is |
|---|---|
| **Original RAGBase** | The pre-upgrade code, run unchanged from its own commit in an isolated interpreter |
| **Standard RAG** | One hybrid search (FAISS + TF-IDF, reciprocal-rank fusion, cross-encoder reranking), one model call, numbered evidence citations checked for validity |
| **Agentic RAG** | A bounded LangGraph workflow: plan → retrieve (with comparison-aware document selection) → write → verify claims against their citations → optional refinement |

All three systems answered the same 42 reviewed questions over the same
synthetic corpus using the same local generator model, with three repeats
each. The original implementation retained its historical ingestion and
retrieval behavior and did not support seeded generation. Standard and
Agentic RAG used the updated hybrid retriever and fixed seeds.

### What was measured

- **Correctness (keyword proxy):** required facts present and known-wrong
  statements absent, checked against human-reviewed reference facts. A proxy,
  not semantic truth.
- **Two readings:** a language model read every Standard and Agentic answer
  against the source documents, twice, without seeing which approach wrote it
  or how it was scored. It can be wrong too, and no person has marked all the
  answers. The original code's answers were not read.
- **Abstention:** declining unanswerable questions, and not declining answerable ones.
- **Citations:** whether cited IDs exist, and whether the cited passages
  contain the expected evidence from the expected document — measured separately.
- **Retrieval:** whether the expected passages were found, per mode.
- **Cost:** model calls, retrieval calls, tokens and latency.
- **Verifier challenge set:** fixed answer/evidence pairs with known labels,
  to measure the claim checker on its own.
- **Tabular security suite:** data questions and unsafe inputs, checked
  through sandboxed file state and blocked execution.
- **LLM judge:** a larger local model grading a subset, used as supporting
  evidence only and checked against hand-written calibration answers.

### What was found

- On these questions the agent got **fewer answers right** than the single
  search (Standard RAG). The keyword check and both readings point the same way.
- How clear the gap is depends on how partly right answers are counted: those
  where the right answer is there, but it is contradicted, incomplete or mixed
  with something false. It is clear in both readings if they count as wrong, and not clear
  if they count as right.
- The keyword check passed some agent answers that both readings mark as
  wrong. For example, the agent said that two policies disagree about receipts
  when they agree.
- The agent also cost more: it made several times the model calls and its
  median wait was about twice as long.
- The benchmark exposed two genuine agent defects — comparison questions
  searched documents in alphabetical order, and partly hedged answers were
  treated as refusals — which were fixed and re-measured in separately
  labelled runs, with the earlier results preserved.
- Scoring changes were versioned and reported separately from application
  changes.

### Limitations

- Multi-document questions remain weak in both modes.
- The claim verifier rejects some supported claims and accepts some incorrect ones.
- The tabular feature answered most, not all, functional cases; no security
  violation was observed.
- The keyword proxy, the LLM judge and the two readings can all be wrong.
- The agent was fixed on these same questions, so they are not a fresh test of it.
- One small model, one machine, 42 questions: results are specific to this
  benchmark and are not a general accuracy or reliability guarantee.

Numerical results are in `docs/EVALUATION.md` in the repository.
"""


def render() -> None:
    import streamlit as st

    st.markdown(TEXT)
