"""The public page's data files: in step with the saved results, and nothing in them reworded."""

from __future__ import annotations

import copy
import json
import re

import pytest

from scripts import export_benchmark_results, export_web_data

DATA = export_web_data.build()
RESULTS = export_web_data.build_results()
RECORDED = {q["case_id"]: q for q in json.loads((export_web_data.DATA / "recorded_runs.json").read_text())["questions"]}
SAVED = json.loads(export_web_data.BENCHMARK.read_text())


def _squash(text: str) -> str:
    return re.sub(r"\s+", "", text)


def _view(answer: str = "Ten days [1].", **changes) -> dict:
    """A small recorded run with two passages, for cases the real recordings don't contain."""
    return {"answer": answer, "trace": [], "cited_ids": ["1"], "verification": None,
            "metrics": {"latency_s": 1.0, "llm_calls": 1, "retrieval_calls": 1},
            "evidence": [{"eid": "1", "source": "a.txt", "text": "Ten days."},
                         {"eid": "3", "source": "a.txt", "text": "Two weeks."}], **changes}


LOOKUP = {("a.txt", "Ten days."): "0.0", ("a.txt", "Two weeks."): "0.1"}


def _check(checked: int, verified: int = 0, status: str = "completed", **claims) -> dict:
    return {"llm_status": status, "claims_checked": checked, "claims_verified": verified, **claims}


def _checks(answer: str, verification: dict, **changes) -> list[str]:
    run = export_web_data.build_run(_view(answer, verification=verification, **changes), LOOKUP)
    return [s["check"] for s in run["sentences"]]


def test_the_committed_files_are_up_to_date():
    for name, data in (("race.json", DATA), ("results.json", RESULTS)):
        assert (export_web_data.OUT_DIR / name).read_text() == export_web_data.render(data)


def test_check_passes_on_fresh_files_and_fails_on_a_stale_or_missing_one(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(export_web_data, "OUT_DIR", tmp_path)

    def run(*args: str) -> int:
        monkeypatch.setattr("sys.argv", ["export_web_data.py", *args])
        return export_web_data.main()

    assert run() == 0 and run("--check") == 0
    results = tmp_path / "results.json"
    results.write_text(results.read_text().replace('"correct": 104', '"correct": 105'))
    stale = results.read_text()
    assert run("--check") == 1
    assert "results.json" in capsys.readouterr().err
    assert results.read_text() == stale  # a check never writes
    (tmp_path / "race.json").unlink()
    assert run("--check") == 1
    assert "race.json" in capsys.readouterr().err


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


def test_a_passage_that_does_not_match_the_documents_stops_the_export():
    view = _view(evidence=[{"eid": "1", "source": "a.txt", "text": "Eleven days."}])
    with pytest.raises(ValueError, match="does not match the documents"):
        export_web_data.build_run(view, LOOKUP)


def test_a_doubted_claim_that_matches_no_sentence_stops_the_export():
    view = _view("Leave is ten days [1].", verification=_check(1, unsupported_claims=["Nobody wrote this."]))
    with pytest.raises(ValueError, match="match no sentence"):
        export_web_data.build_run(view, LOOKUP)


A, B, C = "Leave is ten days [1].", "Sick leave is two weeks [3].", "Both need early approval [1]."


def test_a_sentence_past_the_claim_limit_is_not_shown_as_confirmed():
    # A and B were confirmed, but A's figure is missing from its passage. C was never checked.
    flagged = [f"{A} (not in cited evidence: 10)"]
    assert _checks(f"{A} {B} {C}", _check(3, 2, numeric_mismatches=flagged)) == ["unconfirmed", "confirmed", "none"]
    assert _checks(f"{A} {B} {C}", _check(3, 1, unverified_claims=[A])) == ["unconfirmed", "confirmed", "none"]


def test_the_same_words_with_an_unchecked_citation_are_not_shown_as_confirmed():
    assert _checks("Leave is ten days [1]. Leave is ten days [3].", _check(2, 1)) == ["none", "none"]


def test_a_check_that_does_not_fit_the_answer_stops_the_export():
    with pytest.raises(ValueError, match="covers 2 claims, the answer has 1"):
        _checks(A, _check(2, 2))


def test_text_the_check_never_sees_is_not_shown_as_confirmed():
    refusal = "I don't have enough information in the provided documents to answer that."
    assert _checks(refusal, _check(0, grounding="skipped", abstention_check="confirmed")) == ["none"]
    assert _checks("No. Approval is needed first [1].", _check(1, 1)) == ["none", "confirmed"]
    assert _checks(f"{A}\n\n> Note: about missing information.", _check(1, 1)) == ["confirmed"]


def test_a_sentence_that_starts_with_a_figure_keeps_its_check():
    # The agent records this claim without the leading 10.
    assert _checks("10 days are allowed [1].", _check(1, 1)) == ["confirmed"]
    assert _checks("10 days are allowed [1].", _check(1, unverified_claims=["days are allowed [1]."])) == ["unconfirmed"]


def test_a_failed_runs_error_message_is_not_shown_as_confirmed():
    message = "The agent could not complete this question: no reply"
    assert _checks(message, _check(1, 1), status="failed") == ["none"]


def test_a_figure_missing_from_the_passage_is_marked_even_if_the_claim_check_failed():
    claim = "Ten days [1]. (not in cited evidence: 10)"
    view = _view(verification=_check(1, status="failed", numeric_mismatches=[claim]))
    sentence = export_web_data.build_run(view, LOOKUP)["sentences"][0]
    assert (sentence["check"], sentence["missing"]) == ("unconfirmed", ["10"])


def test_an_unknown_trace_step_stops_the_export():
    with pytest.raises(ValueError, match="unknown step in the trace: dream"):
        export_web_data.build_run(_view(trace=[{"node": "dream", "data": {}, "elapsed_s": 0.5}]), LOOKUP)


def test_a_repeated_search_that_finds_nothing_new_is_still_shown():
    def search(end: float, new: int, added: list[str]) -> dict:
        return {"node": "retrieve", "elapsed_s": end,
                "data": {"searches": [{"sources": ["a.txt"], "new": new}], "added": added}}
    steps = export_web_data.build_run(_view(trace=[search(0.5, 2, ["1", "3"]), search(0.8, 0, [])]), LOOKUP)["steps"]
    assert steps[1] == {"start": 0.5, "end": 0.8, "kind": "search", "found": [],
                        "searches": [{"documents": ["a.txt"], "new": 0}]}
    assert steps[0]["found"] == ["0.0", "0.1"]


@pytest.mark.parametrize("change", [lambda order: order[1:], lambda order: [*order, order[0]]])
def test_page_order_must_list_every_question_once(change, tmp_path, monkeypatch):
    curation = json.loads(export_web_data.CURATION.read_text())
    curation["page_order"] = change(curation["page_order"])
    edited = tmp_path / "curation.json"
    edited.write_text(json.dumps(curation))
    monkeypatch.setattr(export_web_data, "CURATION", edited)
    with pytest.raises(ValueError, match="page_order"):
        export_web_data.build()


def test_overlapping_passages_keep_their_own_place():
    text = "one two three four five six seven eight nine ten eleven twelve"
    documents, lookup = export_web_data.build_documents(
        {"documents": [{"source": "a.txt", "sections": [{"text": text}]}]}, chunk_size=20, chunk_overlap=8)
    passages = documents[0]["passages"]
    assert any(b["start"] < a["end"] for a, b in zip(passages, passages[1:], strict=False))
    assert {lookup[("a.txt", text[p["start"]:p["end"]])] for p in passages} == {p["id"] for p in passages}
    assert passages[-1]["end"] == len(text)


def test_a_short_last_passage_is_not_placed_inside_an_earlier_one():
    text = "aa bb cc dd ee ff bb"
    documents, _ = export_web_data.build_documents(
        {"documents": [{"source": "a.txt", "sections": [{"text": text}]}]}, chunk_size=17, chunk_overlap=0)
    assert [(p["start"], p["end"]) for p in documents[0]["passages"]] == [(0, 17), (18, 20)]


def test_a_citation_of_two_passages_points_to_both():
    sentences = export_web_data.build_run(_view("Ten days or two weeks. [1, 3] Ask first."), LOOKUP)["sentences"]
    assert [(s["text"], s["cites"]) for s in sentences] == [
        ("Ten days or two weeks. [1, 3]", ["0.0", "0.1"]), ("Ask first.", [])]


@pytest.mark.parametrize(("text", "expected"), [
    ("Ten days. [1][3] Ask first.", ["Ten days. [1][3]", "Ask first."]),
    ("Ten days. [1] [3] Ask first.", ["Ten days. [1] [3]", "Ask first."]),
    ("Ten days. [1; 3] Ask first.", ["Ten days. [1; 3]", "Ask first."]),
    ("It is 60 dollars [1]. It was 45. [2]", ["It is 60 dollars [1].", "It was 45. [2]"]),
    ("From 0.02 to 0.07 percent. [1]", ["From 0.02 to 0.07 percent. [1]"]),
    ('He said "yes." Then left', ['He said "yes."', "Then left"]),
])
def test_sentence_splitting(text, expected):
    assert export_web_data.split_sentences(text) == expected


def test_benchmark_figures_match_the_published_evaluation():
    b = DATA["benchmark"]
    assert (b["questions"], b["repeats"], b["same"], b["onlyAgentCorrect"], b["onlySearchCorrect"]) == (42, 3, 39, 1, 2)
    assert b["verdict"] == "no clear difference"
    assert b["approaches"] == {
        "standard": {"answers": 126, "correct": 104, "medianSeconds": 0.817, "modelCalls": 1.0},
        "agentic": {"answers": 126, "correct": 99, "medianSeconds": 1.824, "modelCalls": 3.4}}


def test_saved_benchmark_names_its_model_and_scoring():
    assert SAVED["model_digest"] and SAVED["commit"] and SAVED["scoring"]["labels"] == "1.3"
    assert len(SAVED["answers"]) == 378 and export_benchmark_results.m.SCORING_VERSION == SAVED["scoring"]["scorer"]


def test_results_agree_with_the_race_page_and_with_their_own_questions():
    result, benchmark = RESULTS["results"][0], DATA["benchmark"]
    comparison = result["comparisons"][0]
    assert result["approaches"] == benchmark["approaches"] and len(result["questions"]) == benchmark["questions"]
    assert (comparison["same"], comparison["onlyApproachCorrect"], comparison["onlyAgainstCorrect"]) == (
        benchmark["same"], benchmark["onlyAgentCorrect"], benchmark["onlySearchCorrect"])
    for mode, total in result["approaches"].items():
        assert sum(q["approaches"][mode]["correct"] for q in result["questions"]) == total["correct"]
        assert all(q["approaches"][mode]["answers"] == result["repeats"] for q in result["questions"])


def test_every_question_keeps_its_own_text_and_category():
    # Read straight from the file, so a mistake in the loader or the export shows up.
    lines = (export_web_data.ROOT / "evals" / "cases.jsonl").read_text().splitlines()
    cases = [json.loads(line) for line in lines if line.strip()]
    questions = RESULTS["results"][0]["questions"]
    assert [(q["id"], q["category"], q["question"]) for q in questions] == [
        (c["id"], c["category"], c["question"]) for c in cases]
    assert len({q["question"] for q in questions}) == len(questions) == 42


def test_the_benchmark_shows_no_clear_difference():
    comparison = RESULTS["results"][0]["comparisons"][0]
    assert (comparison["low"], comparison["high"]) == (-0.111, 0.024)
    assert comparison["difference"] == round((99 - 104) / 126, 3)
    assert comparison["low"] < comparison["difference"] < comparison["high"]
    assert comparison["low"] < 0 < comparison["high"] and comparison["verdict"] == "no clear difference"


@pytest.mark.parametrize(("low", "high", "expected"), [
    (-0.1, 0.1, "no clear difference"), (0.0, 0.2, "no clear difference"), (-0.2, 0.0, "no clear difference"),
    (0.01, 0.2, "Agent was right more often"), (-0.2, -0.01, "Single search was right more often"),
])
def test_a_winner_is_named_only_when_the_range_leaves_out_zero(low, high, expected):
    assert export_web_data.verdict(low, high, "Agent", "Single search") == expected


def test_the_range_repeats_exactly_and_is_a_point_when_every_question_agrees():
    differences = [1.0, 0.0, -1 / 3, 0.0, 2 / 3]
    assert export_web_data.difference_range(differences) == export_web_data.difference_range(differences)
    assert export_web_data.difference_range([0.5] * 10) == (0.5, 0.5)


def test_the_range_covers_95_percent():
    # Half ones, half zeros, 100 times: the mean is 0.5 give or take 0.05, so 95% is 1.96 times that each way.
    # A 90% range would be 0.418 to 0.582.
    assert export_web_data.difference_range([0.0, 1.0] * 50) == pytest.approx((0.402, 0.598), abs=0.005)


def test_a_missing_benchmark_answer_stops_the_export():
    saved = copy.deepcopy(SAVED)
    saved["answers"].remove(next(a for a in saved["answers"] if a["mode"] == "agentic"))
    with pytest.raises(ValueError, match="one answer per approach and repeat"):
        export_web_data.build_result(saved, "test")


def test_a_failed_response_is_saved_with_its_error_and_counts_as_wrong(tmp_path):
    case = {"case_id": "F01", "category": "direct_factual", "repeat": 1, "llm_calls": 1, "retrieval_calls": 1}
    records = [{**case, "mode": "standard", "latency_s": 9.5, "error": "LLMError: no reply"},
               {**case, "mode": "agentic", "latency_s": 1.0, "error": None, "answer": "60 dollars [1].",
                "cited_ids": ["1"], "evidence": []}]
    environment = {"timestamp": "2026-01-01T00:00:00", "git_commit": "abc", "model_digests": {"m": "d"},
                   "ollama_version": "1", "corpus_version": "1", "corpus_checksum": "1"}
    (tmp_path / "config.json").write_text(json.dumps(
        {"config": {"generator_model": "m", "top_k": 5}, "environment": environment}))
    (tmp_path / "records.jsonl").write_text("".join(json.dumps(r) + "\n" for r in records))
    (tmp_path / "fixed_retrieval.jsonl").write_text("")

    saved = export_benchmark_results.export(tmp_path, None, "1.3", "1.2")
    answered, failed = saved["answers"]
    assert (failed["answer"], failed["error"], failed["correct"]) == ("", "LLMError: no reply", False)
    assert (failed["seconds"], failed["model_calls"], failed["searches"]) == (9.5, 1, 1)
    assert "error" not in answered and answered["correct"]

    result = export_web_data.build_result(saved, "test")
    assert result["approaches"]["standard"] == {"answers": 1, "correct": 0, "medianSeconds": 9.5, "modelCalls": 1.0}
    assert result["comparisons"][0]["onlyApproachCorrect"] == 1
