"""The public page's data file: in step with the recordings, and nothing in it reworded."""

from __future__ import annotations

import json
import re

import pytest

from scripts import export_benchmark_results, export_web_data

DATA = export_web_data.build()
RECORDED = {q["case_id"]: q for q in json.loads((export_web_data.DATA / "recorded_runs.json").read_text())["questions"]}
SAVED = json.loads(export_web_data.BENCHMARK.read_text())


def _squash(text: str) -> str:
    return re.sub(r"\s+", "", text)


def test_the_committed_file_is_up_to_date():
    assert export_web_data.OUT.read_text() == export_web_data.render(DATA)


def test_answers_are_the_recorded_words_in_the_recorded_order():
    for q in DATA["questions"]:
        for mode, run in q["runs"].items():
            answer = RECORDED[q["id"]]["runs"][mode]["answer"]
            body = "".join(line for line in answer.split("\n") if not line.startswith(">"))
            assert _squash("".join(s["text"] for s in run["sentences"])) == _squash(body)
            assert len(run["notes"]) == sum(line.startswith(">") for line in answer.split("\n"))


def test_times_and_costs_are_the_recorded_ones():
    for q in DATA["questions"]:
        for mode, run in q["runs"].items():
            metrics = RECORDED[q["id"]]["runs"][mode]["metrics"]
            assert (run["seconds"], run["modelCalls"], run["searches"]) == (
                metrics["latency_s"], metrics["llm_calls"], metrics["retrieval_calls"])


def test_passages_match_the_recorded_evidence_word_for_word():
    where = {p["id"]: (d["id"], d["text"][p["start"]:p["end"]]) for d in DATA["documents"] for p in d["passages"]}
    for q in DATA["questions"]:
        for mode, run in q["runs"].items():
            evidence = [(e["source"], e["text"]) for e in RECORDED[q["id"]]["runs"][mode]["evidence"]]
            assert [where[i] for i in run["found"]] == evidence


def test_sentences_the_agents_check_doubted_are_marked():
    runs = {q["id"]: q["runs"]["agentic"] for q in DATA["questions"]}
    assert [(s["check"], s["missing"]) for s in runs["V01"]["sentences"]] == [("unconfirmed", ["45"])]
    assert [s["check"] for s in runs["P01"]["sentences"]] == ["confirmed", "unconfirmed"]
    assert {s["check"] for s in runs["M01"]["sentences"]} == {"none"}  # simple route: no check ran


@pytest.mark.parametrize(("text", "expected"), [
    ("It is 60 dollars [1]. It was 45. [2]", ["It is 60 dollars [1].", "It was 45. [2]"]),
    ("From 0.02 to 0.07 percent. [1]", ["From 0.02 to 0.07 percent. [1]"]),
    ('He said "yes." Then left', ['He said "yes."', "Then left"]),
])
def test_sentence_splitting(text, expected):
    assert export_web_data.split_sentences(text) == expected


def test_benchmark_figures_match_the_published_evaluation():
    b = DATA["benchmark"]
    assert (b["questions"], b["repeats"], b["same"], b["onlyAgentCorrect"], b["onlySearchCorrect"]) == (42, 3, 39, 1, 2)
    assert b["approaches"] == {
        "standard": {"answers": 126, "correct": 104, "medianSeconds": 0.816, "modelCalls": 1.0},
        "agentic": {"answers": 126, "correct": 99, "medianSeconds": 1.772, "modelCalls": 3.4}}


def test_saved_benchmark_names_its_model_and_scoring():
    assert SAVED["model_digest"] and SAVED["commit"] and SAVED["scoring"]["labels"] == "1.3"
    assert len(SAVED["answers"]) == 378 and export_benchmark_results.m.SCORING_VERSION == SAVED["scoring"]["scorer"]
