"""The public page's data files: in step with the saved results, and nothing in them reworded."""

from __future__ import annotations

import copy
import json
import re

import pytest

from evals import readings as rd
from scripts import export_benchmark_results, export_web_data

DATA = export_web_data.build()
RESULTS = export_web_data.build_results()
RECORDED = {q["case_id"]: q for q in json.loads((export_web_data.DATA / "recorded_runs.json").read_text())["questions"]}
SAVED = json.loads(rd.ANSWERS.read_text())
READINGS = json.loads(rd.READINGS.read_text())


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
    for name, data in (("race.json", DATA), ("results.json", RESULTS),
                       ("fair.json", export_web_data.build_fair())):
        assert (export_web_data.OUT_DIR / name).read_text() == export_web_data.render(data)


def test_check_passes_on_fresh_files_and_fails_on_a_stale_or_missing_one(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(export_web_data, "OUT_DIR", tmp_path)

    def run(*args: str) -> int:
        monkeypatch.setattr("sys.argv", ["export_web_data.py", *args])
        return export_web_data.main()

    assert run() == 0 and run("--check") == 0
    results = tmp_path / "results.json"
    results.write_text(results.read_text().replace('"correct": 107', '"correct": 108'))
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
    ten, two = "10 days are allowed [1].", "20 days are allowed [3]."
    assert _checks(ten, _check(1, 1)) == ["confirmed"]
    assert _checks(f"{ten} {two}", _check(2, 1, unverified_claims=[ten])) == ["unconfirmed", "confirmed"]
    assert _checks(f"- {ten}\n2) {two}", _check(2, 1, unverified_claims=[two])) == ["confirmed", "unconfirmed"]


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


def test_benchmark_figures_match_the_first_reading():
    b = DATA["benchmark"]
    assert (b["questions"], b["repeats"]) == (42, 3)
    assert b["verdict"] == {"winner": "standard", "clearIfPartlyRightIsWrong": "standard",
                            "clearIfPartlyRightIsRight": None}
    assert b["approaches"] == {
        "standard": {"answers": 126, "correct": 107, "medianSeconds": 0.817, "modelCalls": 1.0},
        "agentic": {"answers": 126, "correct": 89, "medianSeconds": 1.824, "modelCalls": 3.4}}


def test_saved_benchmark_names_its_model_and_scoring():
    assert SAVED["model_digest"] and SAVED["commit"] and SAVED["scoring"]["labels"] == "1.3"
    assert len(SAVED["answers"]) == 378 and export_benchmark_results.m.SCORING_VERSION == SAVED["scoring"]["scorer"]


def test_results_agree_with_the_race_page_and_with_their_own_questions():
    result, benchmark = RESULTS["results"][0], DATA["benchmark"]
    assert result["verdict"] == benchmark["verdict"]
    assert result["approaches"] == benchmark["approaches"] and len(result["questions"]) == benchmark["questions"]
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


def test_the_scorings_are_the_published_ones():
    """All five come from evals.readings, in the page's order, with the first reading marked as its own."""
    scorings = RESULTS["results"][0]["scorings"]
    counts = {None: None, "right": True, "wrong": False}
    published = {(s["scored_by"], s["mixed_counts"]): s for s in rd.summary()}
    for s in scorings:
        source = published[s["scoredBy"], counts[s["partlyRightCounts"]]]
        assert s["difference"] == round(source["difference"], 3)
        assert all(s[key] == source[key] for key in ("right", "low", "high", "p"))
    assert [(s["scoredBy"], s["partlyRightCounts"]) for s in scorings] == [
        ("keywords", None), ("reading_1", "wrong"), ("reading_2", "wrong"), ("reading_1", "right"), ("reading_2", "right")]
    assert [(s["scoredBy"], s["partlyRightCounts"]) for s in scorings if s["shown"]] == [("reading_1", "wrong")]


def test_the_order_of_the_scorings_does_not_change_the_files():
    assert export_web_data.build_result(SAVED, READINGS, rd.summary()[::-1]) == RESULTS["results"][0]


def _marks(case_id: str, mode: str) -> list[tuple[str, str, bool]]:
    """Read straight from the two files: each run's marks in both readings, and the keyword check's."""
    keywords = {a["repeat"]: a["correct"] for a in SAVED["answers"] if (a["case_id"], a["mode"]) == (case_id, mode)}
    return [(a["reading_1"]["mark"], a["reading_2"]["mark"], keywords[run["repeat"]])
            for a in READINGS["answers"] if a["case_id"] == case_id for run in a["runs"] if run["mode"] == mode]


def test_every_question_shows_its_own_marks():
    for q in RESULTS["results"][0]["questions"]:
        for mode, shown in q["approaches"].items():
            first, second, keywords = zip(*_marks(q["id"], mode), strict=True)
            assert shown["correct"] == first.count("right")
            for reading, marks in (("reading_1", first), ("reading_2", second)):
                assert shown["marks"][reading] == {m: marks.count(m) for m in ("right", "mixed", "wrong")}
            assert shown["marks"]["keywords"] == {"right": keywords.count(True), "mixed": 0,
                                                  "wrong": keywords.count(False)}
            # The page compares counts, so equal counts must mean equal marks.
            assert first == second or shown["marks"]["reading_1"] != shown["marks"]["reading_2"]
            assert [m == "right" for m in first] == list(keywords) or first.count("right") != keywords.count(True)


def test_the_keyword_check_passed_eight_agent_answers_that_both_readings_found_wrong():
    passed = {mode: sum(_marks(q["id"], mode).count(("wrong", "wrong", True)) for q in RESULTS["results"][0]["questions"])
              for mode in ("standard", "agentic")}
    assert RESULTS["results"][0]["keywordsPassedWrong"] == passed == {"standard": 0, "agentic": 8}


def _scorings(wrong: list[tuple], right: list[tuple]) -> list[dict]:
    """Made-up ranges (and exact tests, 0.01 if left out) for both readings: partly right as wrong, then as right."""
    return [{"scored_by": "keywords", "mixed_counts": None, "difference": 0.5, "low": 0.4, "high": 0.6, "p": 0.001},
            *({"scored_by": reading, "mixed_counts": mixed, "difference": (low + high) / 2, "low": low, "high": high,
               "p": p[0] if p else 0.01}
              for mixed, ranges in ((False, wrong), (True, right))
              for reading, (low, high, *p) in zip(rd.READING_IDS, ranges, strict=True))]


FEWER, UNCLEAR_FEWER, TOUCHES = (-0.2, -0.05), (-0.2, 0.05), (-0.2, 0.0)
MORE, UNCLEAR_MORE = (0.05, 0.2), (-0.05, 0.2)


@pytest.mark.parametrize(("wrong", "right", "winner", "if_wrong", "if_right"), [
    ([FEWER, FEWER], [FEWER, FEWER], "standard", "standard", "standard"),
    ([MORE, MORE], [MORE, MORE], "agentic", "agentic", "agentic"),
    ([FEWER, FEWER], [FEWER, UNCLEAR_FEWER], "standard", "standard", None),  # as published
    ([UNCLEAR_MORE, MORE], [MORE, MORE], "agentic", None, "agentic"),
    ([FEWER, UNCLEAR_FEWER], [UNCLEAR_FEWER, FEWER], None, None, None),  # one reading is never enough
    ([FEWER, TOUCHES], [FEWER, TOUCHES], None, None, None),  # a range that reaches zero is not clear
    ([FEWER, MORE], [FEWER, MORE], None, None, None),
    ([FEWER, FEWER], [MORE, MORE], None, "standard", "agentic"),
    ([FEWER, FEWER], [UNCLEAR_FEWER, UNCLEAR_MORE], None, "standard", None),  # one reading points the other way
    ([(0.0, 0.0, None)] * 2, [(0.0, 0.0, None)] * 2, None, None, None),
    # The ranges leave out zero, but the exact test doesn't agree, in both readings or in one, or has nothing to test.
    ([(*FEWER, 0.2)] * 2, [(*FEWER, 0.2)] * 2, None, None, None),
    ([FEWER, FEWER], [FEWER, (*FEWER, 0.05)], "standard", "standard", None),
    ([(*MORE, None), MORE], [MORE, (*MORE, 0.049)], "agentic", None, "agentic"),
])
def test_a_winner_needs_a_clear_gap_in_both_readings(wrong, right, winner, if_wrong, if_right):
    assert export_web_data.verdict(_scorings(wrong, right)) == {
        "winner": winner, "clearIfPartlyRightIsWrong": if_wrong, "clearIfPartlyRightIsRight": if_right}


def test_a_verdict_without_both_readings_stops_the_export():
    with pytest.raises(ValueError, match="needs both readings"):
        export_web_data.verdict(_scorings([FEWER, FEWER], [FEWER, FEWER])[:-1])


def test_the_range_repeats_exactly_and_is_a_point_when_every_question_agrees():
    differences = [1.0, 0.0, -1 / 3, 0.0, 2 / 3]
    assert rd.difference_range(differences) == rd.difference_range(differences)
    assert rd.difference_range([0.5] * 10) == (0.5, 0.5)


def test_the_range_covers_95_percent():
    # Half ones, half zeros, 100 times: the mean is 0.5 give or take 0.05, so 95% is 1.96 times that each way.
    # A 90% range would be 0.418 to 0.582.
    assert rd.difference_range([0.0, 1.0] * 50) == pytest.approx((0.402, 0.598), abs=0.005)


def test_an_answer_without_a_mark_or_a_mark_without_an_answer_stops_the_export():
    saved = copy.deepcopy(SAVED)
    saved["answers"].remove(next(a for a in saved["answers"] if a["mode"] == "agentic"))
    with pytest.raises(ValueError, match="mark every answer once"):
        export_web_data.build_result(saved, READINGS, [])
    with pytest.raises(ValueError, match="mark every answer once"):
        export_web_data.build_result(SAVED, {**READINGS, "answers": READINGS["answers"][1:]}, [])


def test_a_question_with_a_missing_repeat_stops_the_export():
    def kept(answer: dict) -> bool:
        return (answer["case_id"], answer["mode"], answer["repeat"]) != ("C02", "agentic", 1)
    readings = {**READINGS, "answers": [
        {**a, "runs": runs} for a in READINGS["answers"]
        if (runs := [r for r in a["runs"] if kept({"case_id": a["case_id"], **r})])]}
    with pytest.raises(ValueError, match="C02 does not have one answer per approach and repeat"):
        export_web_data.build_result({**SAVED, "answers": [a for a in SAVED["answers"] if kept(a)]}, readings, [])


def test_scorings_of_other_answers_stop_the_export():
    scorings = copy.deepcopy(rd.summary())
    next(s for s in scorings if (s["scored_by"], s["mixed_counts"]) == export_web_data.SHOWN)["right"]["agentic"] += 1
    with pytest.raises(ValueError, match="do not belong to these answers"):
        export_web_data.build_result(SAVED, READINGS, scorings)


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


    def marked(mode: str, mark: str) -> dict:
        return {"case_id": "F01", "runs": [{"mode": mode, "repeat": 1}], **{r: {"mark": mark} for r in rd.READING_IDS}}
    readings = {**READINGS, "answers": [marked("standard", "wrong"), marked("agentic", "right")]}
    scorings = [{**s, "right": {"standard": 0, "agentic": 1}} for s in rd.summary()]
    result = export_web_data.build_result(saved, readings, scorings)
    assert result["approaches"]["standard"] == {"answers": 1, "correct": 0, "medianSeconds": 9.5, "modelCalls": 1.0}
    assert result["approaches"]["agentic"]["correct"] == 1
