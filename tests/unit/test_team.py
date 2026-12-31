"""The team of agents: handoffs, separate contexts, limits, corrections, failures, time and counts."""

import json
import re

import pytest

import agent.team as team_module
from agent.team import TeamSettings, run_team
from agent.team_prompts import (
    CheckReply,
    ResearchNotes,
    SmallerQuestion,
    TeamPlan,
    check_messages,
    correction_feedback,
    plan_messages,
    research_messages,
)
from answer_rules import SHARED_RULES
from citations import ABSTAIN_TEXT
from llm import LLMResponseError, LLMUnavailableError
from llm.base import LLMResult
from tests.unit.agent_helpers import MemoryRetriever

QUESTION = "Between the 2023 and 2024 policy, how did the meal allowance change?"
Q23 = {"question": "What is the daily meal allowance in the 2023 travel policy?", "documents": ["policy_2023.txt"]}
Q24 = {"question": "What is the daily meal allowance in the 2024 travel policy?", "documents": ["policy_2024.txt"]}
LEAVE = {"question": "How many days of annual leave do employees accrue?", "documents": []}
DRAFT = "The allowance rose from 45 dollars [1] to 60 dollars [2]."
ACCEPT = {"problems": [], "verdict": "accept", "search_for": ""}
REJECT = {"problems": ["ZPROBLEM the leave is missing."], "verdict": "send_back", "search_for": ""}
SEARCH_MORE = {**REJECT, "search_for": "How many days of annual leave accrue per month?"}

ROLES = {"plan": "You lead a team", "research": "You are a researcher", "check": "You check a draft",
         "write": "You are a document Q&A assistant"}
DOC = re.compile(r'<doc [^>]*id="(\d+)">\n(.*?)\n</doc>', re.S)


def plan(*questions):
    return {"questions": list(questions)}


def note(*words, missing="", again=""):
    """A researcher's reply that names the passages containing `words`, in that order."""
    def reply(messages):
        shown = DOC.findall(messages[-1]["content"])
        found = [i for w in words for i, text in shown if w in text]
        return json.dumps({"notes": [{"passage": int(i), "note": f"ZNOTE about passage {i}"} for i in found],
                           "missing": missing, "search_again": again})
    return reply


NOTHING = note()


def honest_draft(messages):
    """DRAFT, or the one allowance that the passages contain."""
    ids = {amount: i for i, text in DOC.findall(messages[-1]["content"]) for amount in ("45", "60") if amount in text}
    if len(ids) == 2:
        return f"The allowance rose from 45 dollars [{ids['45']}] to 60 dollars [{ids['60']}]."
    return "".join(f"The allowance is {amount} dollars [{i}]." for amount, i in ids.items())


class Clock:
    def __init__(self):
        self.now = 100.0

    def monotonic(self):
        return self.now


@pytest.fixture
def clock(monkeypatch):
    clock = Clock()
    monkeypatch.setattr(team_module, "time", clock)
    return clock


class TeamModel:
    """Replies from a script for each kind of work and records every call. The last reply repeats."""

    backend, model = "fake", "team-fake"

    def __init__(self, clock=None, slow=None, **scripts):
        defaults = {"plan": [plan(Q23, Q24)], "research": [note("meal")], "write": [honest_draft], "check": [ACCEPT]}
        self.scripts = {role: list(replies) for role, replies in {**defaults, **scripts}.items()}
        self.calls: list[dict] = []
        self.clock, self.slow = clock, slow      # slow: {number of the call: seconds it takes}

    def complete(self, messages, *, json_schema=None, temperature=None, timeout_s=None):
        role = next(r for r, start in ROLES.items() if start in messages[0]["content"])
        self.calls.append({"role": role, "messages": messages, "text": "\n".join(m["content"] for m in messages),
                           "json_schema": json_schema, "temperature": temperature, "timeout_s": timeout_s})
        if self.clock and len(self.calls) in (self.slow or {}):
            self.clock.now += self.slow[len(self.calls)]
        queue = self.scripts[role]
        reply = queue.pop(0) if len(queue) > 1 else queue[0]
        if isinstance(reply, Exception):
            raise reply
        text = reply(messages) if callable(reply) else reply if isinstance(reply, str) else json.dumps(reply)
        return LLMResult(text=text, model=self.model, backend=self.backend, is_mock=True,
                         prompt_tokens=10, completion_tokens=5)

    @property
    def roles(self):
        return [c["role"] for c in self.calls]

    def texts(self, role):
        return [c["text"] for c in self.calls if c["role"] == role]


def run(model, retriever=None, question=QUESTION, **settings):
    retriever = retriever or MemoryRetriever()
    return run_team(question, retriever, model, settings=TeamSettings(**settings)), retriever


def big_library(count=30, source="big.txt"):
    return MemoryRetriever({source: [f"Passage number P{i:02d}. about meals" for i in range(count)]})


def nodes(result):
    return [e["node"] for e in result.trace]


def data(result, node, which=0):
    return [e["data"] for e in result.trace if e["node"] == node][which]


def names(result):
    return [a["name"] for a in result.agents]


# --- the plan and the researchers -------------------------------------------------

@pytest.mark.parametrize("questions", [[Q23], [Q23, Q24], [Q23, Q24, LEAVE]])
def test_one_to_three_researchers_each_work_on_their_own_question(questions):
    model = TeamModel(plan=[plan(*questions)])
    result, retriever = run(model)
    n = len(questions)
    assert result.status == "completed" and result.checker_verdict == "accepted" and not result.sent_back
    assert model.roles == ["plan"] + ["research"] * n + ["write", "check"]
    assert names(result) == ["lead", *(f"researcher {i}" for i in range(1, n + 1)), "lead", "checker"]
    assert retriever.queries == [(q["question"], tuple(q["documents"])) for q in questions]
    assert result.plan == [q["question"] for q in questions] and result.researchers == n
    assert result.failures == [] and result.error is None and result.revision_count == 0


def test_more_questions_than_researchers_are_cut_and_recorded():
    extra = {"question": "Who approves hotel stays?", "documents": []}
    result, _ = run(TeamModel(plan=[plan(Q23, Q24, LEAVE, extra)]))
    assert result.researchers == 3 and data(result, "plan")["not_used"] == [extra["question"]]
    result, _ = run(TeamModel(plan=[plan(Q23, Q24)]), max_researchers=1)
    assert result.plan == [Q23["question"]]


def test_the_same_smaller_question_is_not_researched_twice():
    result, _ = run(TeamModel(plan=[plan(Q23, Q23)]))
    assert result.researchers == 1


def test_invented_document_names_are_dropped_and_recorded():
    wrong = {"question": "What is the allowance?", "documents": ["../../etc/passwd", "policy_2024.txt"]}
    model = TeamModel(plan=[plan(wrong)])
    result, retriever = run(model)
    assert retriever.queries[0][1] == ("policy_2024.txt",) and "passwd" not in model.texts("research")[0]
    assert data(result, "plan")["unknown_documents"] == ["../../etc/passwd"]


def test_a_researcher_may_search_once_more_and_then_stops():
    model = TeamModel(plan=[plan(Q23)], write=["The allowance is 45 dollars [1]."],
                      research=[note("45", missing="hotels", again="hotel approval"), note("200", again="one more search")])
    result, retriever = run(model, passages_per_search=1)
    assert [q for q, _ in retriever.queries] == [Q23["question"], "hotel approval"]
    assert [e.chunk_id for e in result.evidence] == ["policy_2023.txt#0", "policy_2023.txt#1"]
    second = model.texts("research")[1]
    assert "ZNOTE about passage 1" in second and "Still missing: hotels" in second
    assert "daily meal allowance at 45" not in second        # only new passages, so the prompt stays short
    assert result.agents[1]["retrieval_calls"] == 2 and result.agents[1]["llm_calls"] == 2


def test_a_second_search_without_new_passages_is_not_read():
    model = TeamModel(plan=[plan(Q23)], research=[note("45", again="something else")])
    result, retriever = run(model)
    assert len(retriever.queries) == 2 and model.roles.count("research") == 1 and result.status == "completed"


def test_the_second_search_covers_all_documents_if_the_named_ones_held_nothing():
    model = TeamModel(plan=[plan(Q23)], research=[note(again="annual leave"), note("leave")])
    _, retriever = run(model)
    assert [d for _, d in retriever.queries] == [("policy_2023.txt",), ()]


def test_a_researcher_that_finds_nothing_is_not_a_failure():
    model = TeamModel(research=[note("45"), NOTHING])
    result, _ = run(model)
    assert result.status == "completed" and result.failures == []
    assert [e.chunk_id for e in result.evidence][0] == "policy_2023.txt#0"
    assert data(result, "select")["from_notes"] == 1


def test_if_nobody_names_a_passage_the_lead_reads_the_best_search_results():
    model = TeamModel(research=[NOTHING], write=[ABSTAIN_TEXT])
    result, _ = run(model)
    assert data(result, "select") == {"from_notes": 0, "from_search": 4}
    assert model.roles[-2:] == ["write", "check"] and result.status == "completed"
    assert model.texts("check")[0].count("<doc ") == 4       # a refusal is checked against all of them


@pytest.mark.parametrize("rules, refusal", [(None, ABSTAIN_TEXT), (SHARED_RULES, SHARED_RULES.refusal)])
def test_without_any_passage_the_refusal_needs_no_model(rules, refusal):
    model = TeamModel(plan=[plan(LEAVE)])
    result, _ = run(model, retriever=MemoryRetriever({}), answer_rules=rules)
    assert result.answer == refusal and result.status == "completed" and result.evidence == []
    assert model.roles == ["plan"] and result.citations.abstained and result.checker_verdict == "not_run"


# --- the passages for the answer ------------------------------------------------

def test_notes_about_passages_it_never_read_are_dropped_and_recorded():
    invented = {"notes": [{"passage": 99, "note": "x"}, {"passage": 1, "note": "y"}, {"passage": 0, "note": "z"}],
                "missing": "", "search_again": ""}
    result, _ = run(TeamModel(plan=[plan(Q23)], research=[invented]))
    research = data(result, "research")
    assert research["dropped_notes"] == [99, 0] and [n["note"] for n in research["notes"]] == ["y"]
    assert data(result, "select")["from_notes"] == 1


def test_the_answer_reads_the_original_text_numbered_from_one():
    model = TeamModel()
    result, _ = run(model)
    assert [e.eid for e in result.evidence] == ["1", "2", "3", "4"]
    assert [e.chunk_id for e in result.evidence][:2] == ["policy_2023.txt#0", "policy_2024.txt#0"]
    shown = DOC.findall(model.texts("write")[0])
    assert shown == [(e.eid, e.text) for e in result.evidence]


def test_places_are_shared_fairly_without_duplicates_and_never_more_than_the_limit():
    library = MemoryRetriever({"a.txt": [f"Meals A{i:02d}." for i in range(12)],
                               "b.txt": ["Meals B00.", "Meals B01."], "c.txt": ["Meals C00."]})
    tasks = [{"question": f"Meals {s}?", "documents": [f"{s}.txt"]} for s in "abc"]
    research = [note("A03", "A01", "A02", "A05"), note("B01"), note("C00")]
    result, _ = run(TeamModel(plan=[plan(*tasks)], research=research, write=["Meals [1]."]), library)
    order = [e.text[6:9] for e in result.evidence]
    assert order[:6] == ["A03", "B01", "C00", "A01", "A02", "A05"]      # notes first, one from each in turn
    assert order[6:8] == ["A00", "B00"] and len(order) == 12 == len(set(order))


def test_two_researchers_that_name_the_same_passage_use_one_place():
    same = [{**LEAVE, "question": "Leave one?"}, {**LEAVE, "question": "Leave two?"}]
    result, _ = run(TeamModel(plan=[plan(*same)], research=[note("leave")]))
    chunks = [e.chunk_id for e in result.evidence]
    assert len(chunks) == len(set(chunks)) == 5 and data(result, "select")["from_notes"] == 1


@pytest.mark.parametrize("limit", [1, 3, 12])
def test_no_prompt_and_no_result_has_more_passages_than_the_limit(limit):
    model = TeamModel(plan=[plan(Q23, LEAVE)], research=[note("P01", again="more meals")],
                      write=["Meals [1]."], check=[SEARCH_MORE])
    result, _ = run(model, big_library(), max_evidence=limit)
    assert len(result.evidence) <= limit
    assert all(text.count("<doc ") <= limit for role in ("write", "check") for text in model.texts(role))
    assert all(text.count("<doc ") <= 12 for text in model.texts("research"))


# --- the checker and the correction ---------------------------------------------------

def test_a_rejected_draft_is_rewritten_once_without_a_search():
    model = TeamModel(check=[REJECT], write=[DRAFT, "It rose from 45 [1] to 60 dollars [2] a day."])
    result, retriever = run(model)
    assert model.roles == ["plan", "research", "research", "write", "check", "write"]
    assert result.answer == "It rose from 45 [1] to 60 dollars [2] a day."
    assert (result.sent_back, result.checker_verdict, result.revision_count) == (True, "sent_back", 1)
    assert result.status == "completed_unverified" and len(retriever.queries) == 2
    rewrite = model.texts("write")[1]
    assert "ZPROBLEM" in rewrite and DRAFT in rewrite and "ZPROBLEM" not in model.texts("write")[0]


def test_a_correction_with_a_search_adds_what_the_new_researcher_names():
    model = TeamModel(plan=[plan(Q23)], check=[SEARCH_MORE], research=[note("45"), note("leave")],
                      write=["It is 45 dollars [1].", "It is 45 dollars [1], and 1.5 days of leave [3]."])
    result, retriever = run(model)
    assert retriever.queries[-1] == (SEARCH_MORE["search_for"], ())
    assert names(result) == ["lead", "researcher 1", "lead", "checker", "researcher 1", "lead"]
    assert [e.chunk_id for e in result.evidence][:3] == ["policy_2023.txt#0", "policy_2023.txt#1", "handbook.txt#0"]
    assert "Look again at evidence [3]" in model.texts("write")[1]
    assert result.researchers == 1 and result.citations.ok and result.status == "completed_unverified"


def test_new_passages_get_room_when_all_places_are_taken_and_cited_ones_stay():
    model = TeamModel(plan=[plan(LEAVE)], research=[NOTHING, note("P20", "P21")],
                      write=["Meals [2] and [12]."], check=[{**REJECT, "search_for": "P20 P21"}])
    library = big_library()
    library.search = lambda query, k=None, sources=None: (library.docs[19:29] if "P20" in query else library.docs[:k])
    result, _ = run(model, library)
    texts = {e.eid: e.text[15:18] for e in result.evidence}
    assert len(texts) == 12 and texts["2"] == "P01" and texts["12"] == "P11"    # cited, with the same numbers
    assert texts["11"] == "P20" and texts["10"] == "P21" and texts["9"] == "P08"
    assert [e.eid for e in result.evidence] == [str(i) for i in range(1, 13)]


def test_there_is_only_ever_one_correction():
    model = TeamModel(check=[SEARCH_MORE])
    result, _ = run(model, max_corrections=5)
    assert model.roles.count("check") == 1 and model.roles.count("write") == 2 and result.revision_count == 1


def test_without_corrections_a_rejected_answer_is_marked():
    model = TeamModel(check=[REJECT])
    result, _ = run(model, max_corrections=0)
    assert result.status == "qualified" and result.sent_back and result.revision_count == 0
    assert result.answer == DRAFT


def test_a_wrong_number_or_citation_is_sent_back_even_if_the_checker_accepts():
    for wrong, why in (("The allowance rose to 75 dollars [2].", "75"), ("It rose to 60 dollars [9].", "does not exist"),
                       ("The allowance rose to 60 dollars.", "no evidence citations")):
        model = TeamModel(write=[wrong, DRAFT])
        result, _ = run(model)
        assert result.checker_verdict == "sent_back" and result.answer == DRAFT and why in model.texts("write")[1]
        result, _ = run(TeamModel(write=[wrong]))
        assert result.status == "qualified"


def test_a_correction_gets_one_search_and_one_reading():
    model = TeamModel(plan=[plan(Q23)], check=[SEARCH_MORE], research=[note("45"), note("leave", again="and once more")])
    result, retriever = run(model)
    assert [q for q, _ in retriever.queries] == [Q23["question"], SEARCH_MORE["search_for"]]
    assert result.agents[4]["retrieval_calls"] == result.agents[4]["llm_calls"] == 1


@pytest.mark.parametrize("problem", ["broken", LLMResponseError("500")])
def test_what_code_found_is_corrected_even_if_the_checker_fails(problem):
    model = TeamModel(write=["The allowance rose to 75 dollars [2].", DRAFT], check=[problem])
    result, _ = run(model)
    assert result.answer == DRAFT and result.revision_count == 1 and "75" in model.texts("write")[1]
    assert result.checker_verdict == "failed" and [f["agent"] for f in result.failures] == ["checker"]
    assert result.sent_back and result.sent_back_by == "code" and result.checker_reply is None


WRONG = "The allowance rose to 75 dollars [2]."


@pytest.mark.parametrize("draft, reply, verdict, by", [
    (DRAFT, ACCEPT, "accepted", None),
    (DRAFT, {**REJECT, "verdict": "accept"}, "accepted", None),
    (DRAFT, REJECT, "sent_back", "checker"),
    (WRONG, ACCEPT, "sent_back", "code"),
    (WRONG, {**REJECT, "verdict": "accept"}, "sent_back", "code"),
    (WRONG, REJECT, "sent_back", "both"),
])
def test_what_the_checker_said_is_kept_next_to_the_outcome(draft, reply, verdict, by):
    result, _ = run(TeamModel(write=[draft], check=[reply]))
    assert result.checker_reply == reply and result.checker_verdict == verdict
    assert result.sent_back_by == by and result.sent_back == bool(by)
    assert json.loads(json.dumps(result.to_dict()))["checker_reply"] == reply


def test_the_checker_reply_is_empty_if_it_never_ran():
    result, _ = run(TeamModel(plan=["broken"]))
    assert result.checker_reply is None and result.sent_back_by is None and not result.sent_back


def test_an_invented_citation_does_not_become_real():
    # three passages, so [4] does not exist until the correction adds one
    library = big_library()
    library.search = lambda query, k=None, sources=None: library.docs[20:21] if "per month" in query else library.docs[:3]
    reply = {**SEARCH_MORE, "problems": ["Passage 4 does not exist.", "The leave is missing."]}
    draft = "Meals 00 cost 5 dollars more [1, 4]. Meals are served at noon [4]."
    model = TeamModel(plan=[plan(LEAVE)], research=[note("P00"), note("P20")], write=[draft, "Meals [1]."], check=[reply])
    result, _ = run(model, library)
    rewrite = model.texts("write")[1]
    assert [i for i, _ in DOC.findall(rewrite)] == ["1", "2", "3", "4"]
    feedback = rewrite.split("Your earlier answer was:")[1]
    assert "Meals 00 cost 5 dollars more [1]. Meals are served at noon." in feedback
    assert "The leave is missing." in feedback and "Look again at evidence [4]" in feedback
    assert re.findall(r"exist[^.]*", feedback) == ["exist"] and feedback.count("4") == 1
    assert result.sent_back_by == "both" and result.checker_reply["problems"] == reply["problems"]


def checker_example():
    """The example of a rejection in the checker's own instructions."""
    text = check_messages("q", "d", [], cited_only=True)[0]["content"]
    return json.JSONDecoder().raw_decode(text[text.rindex('{"problems"'):])[0]


def test_a_copied_example_starts_no_search_and_does_not_reach_the_lead():
    example = checker_example()
    model = TeamModel(check=[example])
    result, retriever = run(model)
    assert len(retriever.queries) == 2 and model.roles.count("write") == 1 and not result.sent_back
    assert result.checker_verdict == "failed" and result.status == "completed_unverified"
    assert result.checker_reply == example and result.failures[0]["agent"] == "checker"
    # its parts are ignored as well when they come with a real problem
    model = TeamModel(check=[{**example, "problems": [*example["problems"], REJECT["problems"][0]]}])
    result, retriever = run(model)
    assert "ZPROBLEM" in model.texts("write")[1] and len(retriever.queries) == 2
    assert not any(word in text for text in model.texts("write") for word in ("orchard", "harvest", "99"))


@pytest.mark.parametrize("problem", ["Passage 7 says 70.", "It ignores passages 1 and 7.", "This is wrong [7].", "See evidence [7]."])
def test_a_problem_about_a_passage_it_was_not_shown_is_ignored(problem):
    model = TeamModel(check=[{**SEARCH_MORE, "problems": [problem]}])
    result, retriever = run(model)
    assert not result.sent_back and len(retriever.queries) == 2


def test_a_problem_about_a_passage_it_was_shown_counts():
    problem = "According to passage 2, 45 dollars is wrong."
    model = TeamModel(check=[{**REJECT, "problems": [problem]}])
    result, _ = run(model)
    assert result.sent_back_by == "checker" and problem in model.texts("write")[1]


def test_the_instructions_do_not_point_at_years_or_editions():
    texts = [m[0]["content"] for m in (plan_messages("q", [], 3), research_messages("q", [], []),
                                       check_messages("q", "d", [], True))]
    for text in [*texts, correction_feedback("d", ["p"], ["1"])]:
        assert not re.search(r"\b(?:years?|editions?|versions?|(?:19|20)\d\d)\b", text, re.I)


def test_a_correct_refusal_is_accepted():
    model = TeamModel(write=[SHARED_RULES.refusal])
    result, _ = run(model, answer_rules=SHARED_RULES)
    assert result.status == "completed" and result.citations.abstained and "Answer:" not in model.texts("check")[0]


def test_a_refusal_in_other_words_is_left_to_the_checker():
    model = TeamModel(write=["The documents do not say what the allowance for interns is."])
    result, _ = run(model)
    assert result.status == "completed" and model.roles.count("write") == 1
    assert "All passages that the writer had" in model.texts("check")[0]


# --- separate contexts, asserted on the real prompts --------------------------------------

def separation_run(rules):
    model = TeamModel(plan=[plan(Q23, Q24)], check=[SEARCH_MORE],
                      research=[note("45", missing="ZMISSING", again="ZAGAIN hotel approval")],
                      write=[f"{DRAFT}\n\nAnswer: ZLINE from 45 to 60 dollars"])
    # one passage per search, so that every researcher reads twice
    result, _ = run(model, answer_rules=rules, passages_per_search=1)
    assert model.roles == ["plan"] + ["research"] * 4 + ["write", "check", "research", "write"]
    return model, result


@pytest.mark.parametrize("rules", [None, SHARED_RULES])
def test_every_agent_sees_only_what_is_handed_to_it(rules):
    model, _ = separation_run(rules)
    planning, research = model.texts("plan")[0], model.texts("research")
    writing, checking = model.texts("write"), model.texts("check")[0]
    assert QUESTION in planning and "<doc " not in planning

    for text in research:
        assert QUESTION not in text and DRAFT not in text and "ZPROBLEM" not in text
    for text, other in ((research[0], Q24), (research[1], Q24), (research[2], Q23), (research[3], Q23)):
        assert other["question"] not in text
    assert "ZNOTE" not in research[0] + research[2] + research[4]           # each one starts empty
    assert not any(q["question"] in t for q in (Q23, Q24) for t in research[4:])

    assert QUESTION in checking and DRAFT in checking
    for hidden in ("ZNOTE", "ZMISSING", "ZAGAIN", Q23["question"], Q24["question"]):
        assert hidden not in checking and not any(hidden in t for t in writing)
    if rules:
        assert "ZLINE" not in checking and "ZLINE" not in writing[1]


def test_the_checker_reads_only_the_cited_passages():
    model = TeamModel()
    run(model)
    assert [i for i, _ in DOC.findall(model.texts("check")[0])] == ["1", "2"]


def test_the_answering_prompt_is_the_one_every_approach_gets():
    from retriever import build_standard_messages
    for rules in (None, SHARED_RULES):
        model = TeamModel()
        result, _ = run(model, answer_rules=rules)
        (call,) = [c for c in model.calls if c["role"] == "write"]
        assert call["messages"] == build_standard_messages(QUESTION, result.evidence, rules)
        assert call["temperature"] is None and call["json_schema"] is None
        assert all(c["temperature"] == 0.0 and c["json_schema"] for c in model.calls if c["role"] != "write")


# --- failures ------------------------------------------------------------------------------

def test_a_broken_plan_fails_the_answer():
    for broken in ("no json", {"questions": []}, {"questions": [{"question": "  "}]}):
        model = TeamModel(plan=[broken])
        result, retriever = run(model)
        assert result.status == "failed" and model.roles == ["plan", "plan"] and retriever.queries == []
        assert result.failures[0]["agent"] == "lead" and result.citations is None and "could not complete" in result.answer


def test_a_plan_that_is_right_the_second_time_is_used():
    result, _ = run(TeamModel(plan=["no json", plan(Q23)]))
    assert result.status == "completed" and result.failures == [] and result.agents[0]["llm_calls"] == 2


@pytest.mark.parametrize("problem", [["broken", "broken"], [LLMResponseError("500")]])
def test_one_failed_researcher_is_recorded_and_the_team_goes_on(problem):
    result, _ = run(TeamModel(research=[*problem, note("60")]))
    assert result.status == "completed" and [f["agent"] for f in result.failures] == ["researcher 1"]
    assert result.agents[1]["failure"] == result.failures[0]["what"]
    assert result.evidence[0].chunk_id == "policy_2024.txt#0"


def test_a_researcher_that_fails_on_its_second_reading_keeps_its_first_notes():
    model = TeamModel(plan=[plan(Q23)], research=[note("45", again="hotel approval"), "broken"])
    result, _ = run(model, passages_per_search=1)
    assert result.status != "failed" and len(result.failures) == 1 and data(result, "select")["from_notes"] == 1


@pytest.mark.parametrize("problem", ["broken", LLMUnavailableError("down")])
def test_if_every_researcher_fails_the_answer_fails(problem):
    model = TeamModel(research=[problem])
    result, _ = run(model)
    assert result.status == "failed" and "write" not in model.roles and result.evidence == []
    assert [f["agent"] for f in result.failures] == ["researcher 1", "researcher 2"]
    assert result.checker_verdict == "not_run"


@pytest.mark.parametrize("problem", [LLMUnavailableError("down"), "", "   "])
def test_a_failed_answer_or_rewrite_fails_the_whole_answer(problem):
    result, _ = run(TeamModel(write=[problem]))
    assert result.status == "failed" and result.failures[-1]["agent"] == "lead"
    result, _ = run(TeamModel(write=[DRAFT, problem], check=[REJECT]))
    assert result.status == "failed" and DRAFT not in result.answer and result.sent_back


@pytest.mark.parametrize("problem", ["broken", LLMUnavailableError("down"), {**REJECT, "problems": []}])
def test_a_failed_checker_leaves_the_answer_unchecked(problem):
    result, _ = run(TeamModel(check=[problem]))
    assert result.status == "completed_unverified" and result.checker_verdict == "failed" and not result.sent_back
    assert result.answer == DRAFT and [f["agent"] for f in result.failures] == ["checker"]


def test_a_failed_researcher_in_the_correction_does_not_stop_the_rewrite():
    model = TeamModel(plan=[plan(Q23)], check=[SEARCH_MORE], research=[note("45"), "broken"],
                      write=["It is 45 dollars [1]."])
    result, _ = run(model)
    assert result.revision_count == 1 and [f["agent"] for f in result.failures] == ["researcher 1"]


def test_a_lost_server_never_raises():
    result, _ = run(TeamModel(plan=[LLMUnavailableError("down")]))
    assert result.status == "failed" and "down" in result.error and nodes(result) == ["plan", "finalize"]


def test_an_error_that_is_not_the_models_is_not_hidden():
    with pytest.raises(RuntimeError, match="prompt too long"):       # the test program stops on these
        run(TeamModel(research=[RuntimeError("prompt too long")]))
    library = MemoryRetriever()
    library.search = lambda *_, **__: (_ for _ in ()).throw(RuntimeError("reranker failed"))
    with pytest.raises(RuntimeError, match="reranker failed"):
        run(TeamModel(), library)


# --- time ----------------------------------------------------------------------------------

# Calls: 1 plan, 2 and 3 research, 4 write, 5 check, 6 research for the correction, 7 rewrite
@pytest.mark.parametrize("slow_call, roles, status, verdict", [
    (1, ["plan"], "timeout", "not_run"),
    (2, ["plan", "research"], "timeout", "not_run"),
    (3, ["plan", "research", "research"], "timeout", "not_run"),
    (4, ["plan", "research", "research", "write"], "completed_unverified", "not_run"),
    (5, ["plan", "research", "research", "write", "check"], "qualified", "sent_back"),
    (6, ["plan", "research", "research", "write", "check", "research"], "timeout", "sent_back"),
])
def test_when_the_time_is_up_no_other_call_is_made(clock, slow_call, roles, status, verdict):
    model = TeamModel(clock, {slow_call: 100}, check=[SEARCH_MORE])
    result, _ = run(model, time_budget_s=60)
    assert model.roles == roles and result.status == status and result.checker_verdict == verdict
    if slow_call >= 4:                           # the draft is kept, with the passages it was written from
        assert result.answer == DRAFT and result.citations.ok and result.evidence
        assert result.passages_read >= len(result.evidence) and result.revision_count == 0
    else:
        assert "ran out of time" in result.answer


def test_no_time_at_all_means_no_call_at_all():
    model = TeamModel()
    result, retriever = run(model, time_budget_s=0)
    assert result.status == "timeout" and model.calls == [] and retriever.queries == []


def test_every_call_gets_the_time_that_is_left_also_a_second_try(clock):
    model = TeamModel(clock, {1: 10, 2: 10, 3: 10}, plan=["broken", plan(Q23)])
    run(model, time_budget_s=60)
    assert [c["timeout_s"] for c in model.calls] == [60, 50, 40, 30, 30]


def test_no_second_try_after_the_deadline(clock):
    model = TeamModel(clock, {1: 100}, plan=["broken"])
    result, _ = run(model, time_budget_s=60)
    assert model.roles == ["plan"] and result.status == "timeout" and result.llm_calls == 1


def test_a_correction_needs_enough_time(clock):
    result, _ = run(TeamModel(clock, {5: 50}, check=[REJECT]), time_budget_s=60)
    assert result.revision_count == 0 and result.status == "qualified"


# --- counts and the result ---------------------------------------------------------------------

def test_the_counts_add_up():
    model = TeamModel(check=["broken", SEARCH_MORE], research=[note("meal"), note("meal"), note("leave")])
    result, retriever = run(model)
    assert result.llm_calls == len(model.calls) == sum(a["llm_calls"] for a in result.agents) == 8
    assert result.retrieval_calls == len(retriever.queries) == sum(a["retrieval_calls"] for a in result.agents) == 3
    assert (result.prompt_tokens, result.completion_tokens) == (80, 40)
    # researchers 2 and 2, the lead 4, the checker 2, the new researcher all 5, the lead 5
    assert [len(a["passages"]) for a in result.agents] == [0, 2, 2, 4, 2, 5, 5]
    assert result.passages_read == 5 and result.passage_reads == 20


def test_failed_calls_are_counted():
    result, _ = run(TeamModel(plan=[LLMUnavailableError("down")]))
    assert result.llm_calls == 1


def test_the_most_calls_one_answer_can_need():
    def twice(*replies):
        return [r for reply in replies for r in ("broken", reply)]
    reading = [note("P01", again="more meals"), note("P15")]
    library = big_library()
    library.search = lambda query, k=None, sources=None: library.docs[12:24] if "more" in query else library.docs[:12]
    model = TeamModel(plan=twice(plan(Q23, Q24, LEAVE)), research=twice(*reading * 4), write=["Meals [1]."],
                      check=twice(SEARCH_MORE))
    result, _ = run(model, library)
    assert result.llm_calls == 20 and result.retrieval_calls == 7 and result.failures == []


def test_the_trace_and_the_result_can_be_saved():
    result, _ = run(TeamModel(check=[SEARCH_MORE]))
    assert [e["step"] for e in result.trace] == list(range(1, len(result.trace) + 1))
    assert set(result.trace[0]) == {"step", "node", "summary", "data", "elapsed_s"}
    assert nodes(result) == ["plan", "research", "research", "select", "answer", "check", "correct", "answer", "finalize"]
    saved = json.loads(json.dumps(result.to_dict()))
    assert set(saved) == set(result.__dataclass_fields__) and saved["citations"]["evidence_count"] == len(saved["evidence"])


# --- replies ------------------------------------------------------------------------------------

def test_the_model_must_fill_in_every_field_but_a_missing_one_is_forgiven():
    for schema in (TeamPlan, SmallerQuestion, ResearchNotes, CheckReply):
        spec = schema.model_json_schema()
        assert spec["required"] == list(spec["properties"])
    reply = ResearchNotes.model_validate({"notes": [{"passage": "2", "note": "x" * 900}], "search_again": None})
    assert reply.notes[0].passage == 2 and len(reply.notes[0].note) == 300 and reply.search_again == ""


def test_a_smaller_question_that_is_too_long_is_not_cut():
    with pytest.raises(ValueError):
        SmallerQuestion(question="x" * 301)
