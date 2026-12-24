"""The shared instructions of a fair run, and the app's own prompts, which must not change."""

import hashlib
import json

import pytest

import config
from agent import AgentSettings, run_agent
from agent.prompts import synthesis_messages
from agent.tools import HybridSearchArgs
from answer_rules import SHARED_RULES, without_answer_line
from citations import Evidence
from evals.metrics import answer_line
from retriever import build_rag_chain, build_standard_messages
from tests.unit.agent_helpers import MemoryRetriever, RoleModel

EVIDENCE = [Evidence("1", "c1", "a.txt", "txt", "Alpha opens at 7."), Evidence("2", "c2", "b.pdf", "p.2", "Beta opens at 9.")]
COMPLEX = {"route": "complex", "subqueries": [{"query": "daily meal allowance"}]}
ACCEPT = {"verdicts": [{"claim_number": 1, "status": "supported", "evidence_ids": ["1"]}], "recommendation": "accept"}
BODY = "The daily meal allowance is 45 dollars [1]."
WITH_LINE = f"{BODY}\n\nAnswer: The daily meal allowance is 45 dollars."


@pytest.mark.parametrize("messages,sha", [
    (build_standard_messages("When?", EVIDENCE), "716c01d71687e81c0bef60a55f3c7d0fb4c53427903cb08f37fed065cfce3a1b"),
    (synthesis_messages("When?", EVIDENCE), "ffe46db04d1ebbd0cae244b8d0491edca5b630bf49b440f1c50cc54bcdda34ef"),
    (synthesis_messages("When?", EVIDENCE, "Fix it."), "6ee582ca6852a89a9ff1594eefde025e554fad7cd432b9e11ea3e0ed8de7992f"),
])
def test_the_apps_own_prompts_are_byte_for_byte_what_they_were(messages, sha):
    assert hashlib.sha256(json.dumps(messages).encode()).hexdigest() == sha


class Recorder(RoleModel):
    def __init__(self, **scripts):
        super().__init__(**scripts)
        self.prompts = []

    def complete(self, messages, **kwargs):
        self.prompts.append(messages)
        return super().complete(messages, **kwargs)


def test_the_app_and_its_agent_use_their_own_prompts_without_rules():
    model = Recorder(planner=[COMPLEX], synth=[BODY], verifier=[ACCEPT])
    res = run_agent("daily meal allowance", MemoryRetriever(), model)
    assert model.prompts[1] == synthesis_messages("daily meal allowance", res.evidence)
    model = Recorder(planner=[{"route": "simple"}], standard=[BODY])
    res = run_agent("daily meal allowance", MemoryRetriever(), model)
    assert model.prompts[1] == build_standard_messages("daily meal allowance", res.evidence)


def test_the_app_never_asks_for_more_passages_than_the_old_limit():
    s = AgentSettings()
    assert max(s.simple_k, s.k_per_query, config.TOP_K) <= 10 and s.answer_rules is None
    assert HybridSearchArgs(query="x").k == 4 and HybridSearchArgs(query="x", k=12).k == 12
    with pytest.raises(ValueError):
        HybridSearchArgs(query="x", k=13)


def test_the_answer_line_is_not_a_sentence_to_check():
    settings = AgentSettings(answer_rules=SHARED_RULES)
    model = Recorder(planner=[COMPLEX], standard=[WITH_LINE], verifier=[ACCEPT])
    res = run_agent("daily meal allowance", MemoryRetriever(), model, settings=settings)
    assert (res.revision_count, res.status, res.answer) == (0, "completed", WITH_LINE)
    assert res.citations.total_claims == 1 and res.citations.citation_coverage == 1.0
    assert "Answer:" not in model.prompts[-1][1]["content"].split("Claims to check:")[1]
    # What used to happen: the uncited line cost the agent a revision.
    model = RoleModel(planner=[COMPLEX], synth=[WITH_LINE], verifier=[ACCEPT])
    assert run_agent("daily meal allowance", MemoryRetriever(), model).revision_count == 1


def test_a_revision_is_asked_for_an_answer_line_again_and_keeps_it():
    bad = "The daily meal allowance is 99 dollars [1].\n\nAnswer: 99 dollars."
    model = Recorder(planner=[COMPLEX], standard=[bad, WITH_LINE], verifier=[ACCEPT])
    res = run_agent("daily meal allowance", MemoryRetriever(), model, settings=AgentSettings(answer_rules=SHARED_RULES))
    drafts = [p for p in model.prompts if p[0]["content"] == SHARED_RULES.system]
    assert res.revision_count == 1 and len(drafts) == 2 and res.answer == WITH_LINE
    assert "number not found in cited evidence" in drafts[1][1]["content"]
    assert all(p[1]["content"].endswith(SHARED_RULES.closing) for p in drafts)


def test_notes_after_the_answer_do_not_hide_the_line_from_the_scorer():
    bad = "The daily meal allowance is 99 dollars [1].\n\nAnswer: 99 dollars."
    model = RoleModel(planner=[COMPLEX], standard=[bad], verifier=[ACCEPT])
    res = run_agent("daily meal allowance", MemoryRetriever(), model, settings=AgentSettings(answer_rules=SHARED_RULES))
    assert res.status == "qualified" and "Verification:" in res.answer
    assert answer_line(res.answer) == ("99 dollars.", False, False)


def test_a_refusal_with_an_answer_line_still_counts_as_one():
    assert answer_line(SHARED_RULES.refusal)[0] == "The documents do not contain the answer."
    settings = AgentSettings(answer_rules=SHARED_RULES)
    model = RoleModel(planner=[COMPLEX], standard=[SHARED_RULES.refusal], abscheck=[{"answerable": "no"}])
    res = run_agent("pets", MemoryRetriever(), model, settings=settings)
    assert res.citations.abstained and res.status == "completed"
    model = RoleModel(planner=[COMPLEX])
    assert run_agent("pets", MemoryRetriever({}), model, settings=settings).answer == SHARED_RULES.refusal


def test_the_single_search_checks_its_answer_in_the_same_way():
    from langchain_core.runnables import RunnableLambda

    docs = RunnableLambda(lambda q: MemoryRetriever().search(q))
    out = build_rag_chain(docs, chat_model=RoleModel(standard=[WITH_LINE]), rules=SHARED_RULES).invoke("daily meal")
    assert out["answer"] == WITH_LINE and out["citations"].citation_coverage == 1.0
    out = build_rag_chain(docs, chat_model=RoleModel(standard=[WITH_LINE])).invoke("daily meal")
    assert out["citations"].citation_coverage == 0.5


@pytest.mark.parametrize("answer,rest", [
    ("It opens at 7 [1].\n\n**Answer:** At 7.", "It opens at 7 [1]."),
    ("Answer: a first try\nIt opens at 7 [1].\nFinal answer: At 7.", "Answer: a first try\nIt opens at 7 [1]."),
    ("Answer: At 7 [1].", "Answer: At 7 [1]."),               # nothing else to check, so the line is checked
    ("It opens at 7 [1].", "It opens at 7 [1]."),
    ("It opens at 7 [1].\n\n**Answer:**\n\nAt 7.", "It opens at 7 [1]."),
    ("It opens at 7 [1].\n\nAnswer: The times are:\n- 7\n- 9\n\nBeta is closed on Sunday [2].",
     "It opens at 7 [1].\n\n\nBeta is closed on Sunday [2]."),
    ("It opens at 7 [1].\n> Answer: At 7.", "It opens at 7 [1]."),
    ("It opens at 7 [1].\nAnswer:", "It opens at 7 [1].\nAnswer:"),       # no text, so it isn't a line
])
def test_only_the_last_answer_line_is_left_out(answer, rest):
    assert without_answer_line(answer) == rest


@pytest.mark.parametrize("answer", [
    "Body one [1].\n\nAnswer: seven", "Body one [1].\n\nAnswer:\nseven\neight\n\nBody two.",
    "Body one [1].\n__Final answer:__\n1. seven\n\n2. eight", "> Body one [1].\n> **Answer:** seven\n\n> Note: Body three.",
])
def test_the_scorer_reads_exactly_what_the_citation_checks_leave_out(answer):
    scored, rest = answer_line(answer)[0], without_answer_line(answer)
    assert "seven" in scored and "Body" not in scored
    assert "Body one" in rest and not any(word in rest for word in ("seven", "eight", "nswer:"))
