"""The fair test's report, on made-up records whose right conclusion is known beforehand."""

import json
import os
import random
import subprocess
from dataclasses import asdict
from itertools import product

import pytest

from evals import blind, fair_report, lock
from evals.__main__ import main as cli
from evals.metrics import paired_comparison
from evals.runner import EvalConfig
from scripts.export_benchmark_results import export
from tests.unit import eval_helpers as h

RIGHT = "The Alpha depot opens at 7 [1].\n\nAnswer: At 7 in the morning."
WRONG = "The Alpha depot opens at 9 [2].\n\nAnswer: At 9 in the morning."


@pytest.fixture
def questions(tmp_path, monkeypatch):
    """Replace the made-up set's questions with as many as a test needs."""
    h.make_set(tmp_path, monkeypatch)

    def write(count):
        cases = [h.case(f"Q{i:02}", f"When does Alpha open, version {i}?",
                        category=("two_step", "direct_factual")[i % 2]) for i in range(count)]
        (tmp_path / "sets/large/cases.jsonl").write_text("".join(json.dumps(c) + "\n" for c in cases))
        return [c["id"] for c in cases]

    return write


def make_run(folder, ids, agent, search, repeats=1, change=None, extra_modes=(), team=None, **config):
    """A saved run. agent, search and team say whether each question was answered right."""
    folder.mkdir()
    cfg = EvalConfig(out_dir=str(folder), question_set="large", modes=["standard", "agentic", *(["team"] if team else []), *extra_modes],
                     repeats=repeats, generator_model=folder.name, **config)
    (folder / "config.json").write_text(json.dumps({
        "config": asdict(cfg), "cases": ids, "app_time_limit_s": 180.0, "dataset_review_status": ["approved"],
        "environment": {"model": {"name": folder.name, "digest": folder.name}, "git_commit": "abc", "corpus_checksum": "c",
                        "backend": "ollama",                         "timestamp": "2026-12-24T00:00:00", "ollama_version": "1", "corpus_version": "1"}}))
    (folder / "fixed_retrieval.jsonl").write_text("")
    with open(folder / "records.jsonl", "w") as f:
        for n, (i, q), mode in product(range(1, repeats + 1), enumerate(ids), cfg.modes):
            ok = {"agentic": agent, "standard": search, "team": team}.get(mode, [False] * len(ids))[i]
            rec = {"mode": mode, "case_id": q, "repeat": n, "category": ("two_step", "direct_factual")[i % 2], "answer": RIGHT if ok else WRONG,
                   "status": "answered", "latency_s": 4.0 if mode == "agentic" else 1.0, "llm_calls": 3 if mode == "agentic" else 1,
                   "retrieval_calls": 1, "prompt_tokens": 100, "completion_tokens": 20, "evidence": [],
                   "cited_ids": [], "over_app_time_limit": False, "prompt_may_be_cut": False, "thinking_found": False}
            rec["calls"] = [{}] * {"agentic": 3, "team": 5}.get(mode, 1)
            if mode == "agentic":
                rec["route"] = "simple" if i % 4 == 0 else "complex"
            if mode == "team":
                rec |= {"latency_s": 9.0, "llm_calls": 5, "retrieval_calls": 2, "passages_read": 20, "passage_reads": 24,
                        "sent_back": i % 4 == 0, "sent_back_by": {0: "checker", 4: "code", 8: "both"}.get(i % 12), "researchers": 2, "failures": [], "agents": [
                            {"name": n, "llm_calls": c, "retrieval_calls": s, "seconds": 3.0, "passages": p, "failure": None}
                            for n, c, s, p in (("lead", 2, 0, 12), ("researcher 1", 1, 1, 12), ("researcher 2", 1, 1, 12),
                                               ("checker", 1, 0, 3))]}
            f.write(json.dumps(change(rec) if change else rec) + "\n")
    return folder


def outcome(count, wins, losses, both_right=10):
    """(agent, search) with this many questions that only the agent, or only the search, got right."""
    agent = [True] * wins + [False] * losses + [True] * both_right
    search = [False] * wins + [True] * losses + [True] * both_right
    return [x + [False] * (count - len(x)) for x in (agent, search)]


def said(result):
    """What one scoring says on its own, also while the report still waits for the readings."""
    return fair_report.agree([result["parts"]])


def two_readings(tmp_path, runs, marker=lambda a: "right" if "At 7" in a["answer"] else "wrong"):
    """The arguments for a report with two readings that agree, each with its own reasons."""
    _, key, marks = _blind(tmp_path, runs, marker)
    return {"key_file": key, "marks_files": [("r1", marks), ("r2", _second(tmp_path, marks))]}


def _second(tmp_path, marks):
    """Another reader who agrees on everything and says why."""
    path = tmp_path / "second-reader.json"
    path.write_text(json.dumps({i: {**(m if isinstance(m, dict) else {"mark": m}), "why": "I checked it."}
                                for i, m in json.loads(open(marks).read()).items()}))
    return str(path)


def one_model(tmp_path, questions, count, wins, losses, **kw):
    make_run(tmp_path / "m", questions(count), *outcome(count, wins, losses, **kw))
    return fair_report.build([("m", tmp_path / "m")], tmp_path / "out")


# --- statistics -------------------------------------------------------------

def test_the_exact_test_matches_the_usual_one_and_a_full_count():
    for wins, losses in ((4, 0), (6, 0), (12, 3), (0, 0), (5, 5)):
        rows = [{"case_id": f"{side}{i}", "category": "", "mode": mode, "keyword_correct": (mode == "a") == (side == "w")}
                for side, n in (("w", wins), ("l", losses)) for i in range(n) for mode in "ab"]
        usual = paired_comparison(rows, "a", "b")["sign_test_p"] if rows else None
        assert fair_report.exact_p([1] * wins + [-1] * losses + [0] * 9) == pytest.approx(usual or 1.0, abs=1e-4)
    units = [3, -1, 2, 2, 0, -3, 1, 1]                                # averages over three models
    signs = [sum(s * u for s, u in zip(way, units, strict=True)) for way in product((1, -1), repeat=len(units))]
    assert fair_report.exact_p(units) == sum(abs(t) >= abs(sum(units)) for t in signs) / len(signs)


def test_the_range_matches_a_separate_calculation():
    units, rng = [1] * 14 + [-1] * 6 + [0] * 60, random.Random(5)
    means = sorted(sum(rng.choices(units, k=80)) / 80 for _ in range(20_000))
    for level in (0.05, 0.05 / 3):
        low, high = fair_report.difference_range(units, 1, level)
        assert low == pytest.approx(means[int(20_000 * level / 2)], abs=0.0126)
        assert high == pytest.approx(means[int(20_000 * (1 - level / 2))], abs=0.0126)


# --- conclusions ------------------------------------------------------------

@pytest.mark.parametrize("wins,losses,conclusion", [
    (8, 8, "not shown"),                         # no difference, but a gain of 10 points is still possible
    (0, 0, "not worth it"),                      # no difference on any of 80 questions
    (4, 0, "not shown"),                         # the range leaves out zero, but the exact test doesn't agree
    (20, 2, "clear gain"),
    (2, 20, "clear loss, not worth it"),
    (7, 0, "clear gain"),                        # clear, but small, and more than 10 points is still possible
])
def test_the_conclusion_follows_the_rules(tmp_path, questions, wins, losses, conclusion):
    make_run(tmp_path / "m", questions(80), *outcome(80, wins, losses))
    runs = [("m", tmp_path / "m")]
    out = fair_report.build(runs, tmp_path / "out", **two_readings(tmp_path, runs))
    result = out["scorings"]["scoring 2.0"]["average"]
    assert out["conclusion"] == result["conclusion"] == conclusion
    assert result["difference"] == pytest.approx((wins - losses) / 80)
    assert (len(result["wins"]), len(result["losses"])) == (wins, losses)
    md = (tmp_path / "out/fair_report.md").read_text()
    assert f"**{conclusion[0].upper()}{conclusion[1:]}.**" in md and "equal" not in md.lower()


def test_four_wins_to_none_is_not_clear_although_the_range_leaves_out_zero(tmp_path, questions):
    result = one_model(tmp_path, questions, 80, 4, 0)["scorings"]["scoring 2.0"]["average"]
    assert result["low"] > 0 and result["exact_test_p"] == 0.125


def test_a_few_questions_without_a_difference_show_nothing(tmp_path, questions):
    assert said(one_model(tmp_path, questions, 20, 0, 0)["scorings"]["scoring 2.0"]["average"]) == "not shown"


@pytest.mark.parametrize("readings", [0, 1])
def test_nothing_is_concluded_before_both_readings_exist(tmp_path, questions, readings):
    ids = questions(80)
    make_run(tmp_path / "m", ids, *outcome(80, 20, 0), team=[True] * 80)
    runs = [("m", tmp_path / "m")]
    marks = two_readings(tmp_path, runs)
    marks["marks_files"] = marks["marks_files"][:readings]
    out = fair_report.build(runs, tmp_path / "out", **marks)
    everything = [out, *out["extras"].values()]
    assert {x["conclusion"] for x in everything} == {"waiting for the two readings"}
    assert {c for x in everything for c in x["model_conclusions"].values()} == {"waiting for the two readings"}
    result = out["scorings"]["scoring 2.0"]
    assert said(result["average"]) == "clear gain"                         # the numbers alone would have said so
    md = (tmp_path / "out/fair_report.md").read_text()
    assert "**Waiting for the two readings.**" in md
    before_rules = md.split("## How the conclusions are reached")[0].lower()
    assert "clear gain" not in before_rules and "not worth it" not in before_rules
    assert "clear gain" not in (tmp_path / "out/fair_report.json").read_text().replace('"clear": "clear gain"', "")


# --- the team ---------------------------------------------------------------

def test_the_team_gets_two_extra_comparisons_with_wider_ranges(tmp_path, questions):
    ids = questions(80)
    agent, search = outcome(80, 6, 0)
    team = [True] * 21 + [False] * 59                                      # 11 more than the search, 5 more than the agent
    for name in "abc":
        make_run(tmp_path / name, ids, agent, search, team=team)
    runs = [(n, tmp_path / n) for n in "abc"]
    marks = two_readings(tmp_path, runs)
    out = fair_report.build(runs, tmp_path / "out", **marks)
    extras = out["scorings"]["scoring 2.0"]["extras"]
    assert list(extras) == list(out["extras"]) == ["team_vs_search", "team_vs_agent"]
    assert [round(80 * extras[x]["average"]["difference"]) for x in extras] == [11, 5]
    for extra in extras.values():
        assert extra["average"]["range"] == "97.5%" and {r["range"] for r in extra["models"].values()} == {"99.2%"}
    # Six wins to none is clear at 5%, p = 0.031, and not at the 2.5% that each extra gets.
    assert out["conclusion"] == "clear gain" and fair_report.TEAM_LEVEL == 0.025
    assert fair_report._result(dict.fromkeys(ids[:6], 1) | dict.fromkeys(ids[6:], 0), 1, 0.025)["parts"]["clear"] == "not shown"
    assert out["extras"]["team_vs_search"]["conclusion"] == "clear gain"
    assert out["extras"]["team_vs_agent"]["conclusion"] == "not shown"
    md = (tmp_path / "out/fair_report.md").read_text()
    assert "Team minus single search" in md and "Team minus agent" in md and "each of the two gets 2.5%" in md


def test_the_main_result_is_the_same_with_and_without_the_team(tmp_path, questions):
    ids = questions(80)
    make_run(tmp_path / "with", ids, *outcome(80, 12, 3), team=[True] * 80)
    make_run(tmp_path / "without", ids, *outcome(80, 12, 3))
    a, b = (fair_report.build([("m", tmp_path / x)], tmp_path / f"out-{x}")["scorings"]["scoring 2.0"] for x in ("with", "without"))
    assert a["average"] == b["average"] and a["models"] == b["models"] and "extras" not in b
    md = (tmp_path / "out-without/fair_report.md").read_text()
    assert "team" not in md.lower()


def test_the_team_is_only_called_better_if_both_readings_show_it(tmp_path, questions):
    ids = questions(80)
    make_run(tmp_path / "m", ids, *outcome(80, 0, 0), team=[True] * 40 + [False] * 40)
    runs = [("m", tmp_path / "m")]
    marks = two_readings(tmp_path, runs)
    assert fair_report.build(runs, tmp_path / "out", **marks)["extras"]["team_vs_search"]["conclusion"] == "clear gain"
    key = json.loads(open(marks["key_file"]).read())
    second = json.loads(open(marks["marks_files"][0][1]).read())
    for i, a in key["answers"].items():                                    # the second reader sees no gain at all
        if [w["mode"] for w in a["written_by"]] == ["team"]:
            second[i] = "wrong"
    (tmp_path / "second.json").write_text(json.dumps(second))
    marks["marks_files"][1] = ("r2", tmp_path / "second.json")
    out = fair_report.build(runs, tmp_path / "out", **marks)["extras"]
    assert all("depends on the scoring" in x["conclusion"] and "clear gain" not in x["conclusion"] for x in out.values())


def test_the_teams_work_is_reported(tmp_path, questions):
    def change(rec):
        if rec["mode"] == "team" and rec["case_id"] in ("Q01", "Q02"):
            rec["failures"] = [{"agent": "researcher 2", "what": "LLMTimeoutError: slow"}]
        if rec["mode"] == "team" and rec["case_id"] == "Q03":
            rec |= {"failures": [{"agent": "lead", "what": "the plan came back broken"}], "error": "the plan came back broken",
                    "answer": "", "sent_back": False}
        return rec

    make_run(tmp_path / "m", questions(40), *outcome(40, 0, 0), team=[True] * 40, change=change)
    work = fair_report.build([("m", tmp_path / "m")], tmp_path / "out")["costs"]["m"]["team"]["team"]
    assert work == {"searches": 2, "passages_read": 20, "passage_reads": 24, "sent_back": 10, "sent_back_by_checker": 7,
                    "sent_back_by_code": 6, "answers_with_failures": 3,
                    "failures": {"lead": 1, "researcher 2": 2}, "what_failed": {
                        "lead: the plan came back broken": 1, "researcher 2: LLMTimeoutError": 2}}
    md = (tmp_path / "out/fair_report.md").read_text()
    assert "| m | 9.0 | 5.0 | 2.0 | 20.0 | 7/40 | 6/40 | lead (1), researcher 2 (2) |" in md
    assert "one after another" in md


def test_the_team_has_to_be_in_every_run_or_in_none(tmp_path, questions):
    ids = questions(40)
    make_run(tmp_path / "a", ids, *outcome(40, 0, 0), team=[True] * 40)
    make_run(tmp_path / "b", ids, *outcome(40, 0, 0))
    with pytest.raises(ValueError, match="b has no team"):
        fair_report.build([(n, tmp_path / n) for n in "ab"], tmp_path / "out")


def test_a_reading_that_leaves_out_an_approach_is_refused(tmp_path, questions):
    make_run(tmp_path / "m", questions(40), *outcome(40, 5, 0), team=[True] * 40, extra_modes=["no_documents"])
    runs = [("m", tmp_path / "m")]
    marks = two_readings(tmp_path, runs)
    assert json.loads(open(marks["key_file"]).read())["modes"] == ["standard", "agentic", "team"]
    fair_report.build(runs, tmp_path / "out", **marks)
    fair_report.export_blind(runs, tmp_path / "part", tmp_path / "part-key", ["standard", "agentic"])
    ids = [a["id"] for a in json.loads((tmp_path / "part/answers_to_mark.json").read_text())]
    (tmp_path / "part.json").write_text(json.dumps(dict.fromkeys(ids, "right")))
    with pytest.raises(ValueError, match="leave out the answers of team"):
        fair_report.build(runs, tmp_path / "out", key_file=tmp_path / "part-key/key.json",
                          marks_files=[("r1", tmp_path / "part.json")])
    key = json.loads(open(marks["key_file"]).read())                       # one answer missing from an otherwise good key
    lost = next(i for i, a in key["answers"].items() if len(a["written_by"]) > 1)
    key["answers"][lost]["written_by"].pop()
    (tmp_path / "bad-key.json").write_text(json.dumps(key))
    with pytest.raises(ValueError, match="key doesn't match"):
        fair_report.build(runs, tmp_path / "out", **{**marks, "key_file": tmp_path / "bad-key.json"})


def test_three_models_need_a_wider_range_each_and_share_the_average(tmp_path, questions):
    ids = questions(80)
    for name, (wins, losses) in {"a": (7, 0), "b": (6, 0), "c": (0, 0)}.items():
        make_run(tmp_path / name, ids, *outcome(80, wins, losses))
    out = fair_report.build([(n, tmp_path / n) for n in "abc"], tmp_path / "out")
    s = out["scorings"]["scoring 2.0"]
    assert s["average"]["difference"] == pytest.approx(13 / 240) and s["average"]["range"] == "95%"
    assert {r["range"] for r in s["models"].values()} == {"98.3%"}
    assert said(s["models"]["a"]).startswith("clear gain")                 # p = 0.016, below 0.05 / 3
    assert s["models"]["b"]["exact_test_p"] == 0.03125 and "clear" not in said(s["models"]["b"])
    # The three models agree on the same questions, so there are 7 questions of evidence, not 13.
    assert len(s["average"]["wins"]) == 7 and s["average"]["exact_test_p"] == pytest.approx(2 / 2 ** 7)


def test_repeats_count_as_a_share_of_each_question(tmp_path, questions):
    ids = questions(40)

    def one_of_three(rec):                       # the agent is right once in three tries on the first question
        return {**rec, "answer": RIGHT} if (rec["mode"], rec["case_id"], rec["repeat"]) == ("agentic", "Q00", 2) else rec

    make_run(tmp_path / "m", ids, *outcome(40, 0, 0, both_right=0), repeats=3, change=one_of_three)
    result = fair_report.build([("m", tmp_path / "m")], tmp_path / "out")["scorings"]["scoring 2.0"]["average"]
    assert result["difference"] == pytest.approx(1 / 120) and result["wins"] == ["Q00"]


# --- what is reported -------------------------------------------------------

def test_costs_and_problems_are_counted_per_approach(tmp_path, questions):
    def change(rec):
        if rec["mode"] == "everything":
            return {k: rec[k] for k in ("mode", "case_id", "repeat", "category")} | {
                "status": "does_not_fit", "estimated_tokens": 98_000, "window": 8192, "answer_room": 1024, "llm_calls": 0,
                "retrieval_calls": 0, "calls": [], "over_app_time_limit": False, "prompt_may_be_cut": False,
                "thinking_found": False}
        if rec["mode"] == "standard":
            i = int(rec["case_id"][1:])
            rec |= {0: {"answer": "It opens at 7."}, 1: {"answer": "Answer: At 7 " + "word " * 50},
                    2: {"error": "LLMTimeoutError: slow", "answer": ""}, 3: {"latency_s": 200.0, "over_app_time_limit": True}
                    }.get(i, {})
        return rec

    make_run(tmp_path / "m", questions(40), *outcome(40, 0, 0, both_right=40), change=change,
             extra_modes=["everything", "no_documents"])
    out = fair_report.build([("m", tmp_path / "m")], tmp_path / "out")
    search, agent = out["costs"]["m"]["standard"], out["costs"]["m"]["agentic"]
    assert (search["line_missing"], search["line_too_long"], search["errors"], search["over_time_limit"]) == (1, 1, 1, 1)
    assert (search["median_s"], search["p95_s"], search["simple_route"], search["right"]) == (1.0, 1.0, None, 39)
    assert (agent["median_s"], agent["model_calls"], agent["simple_route"], agent["answers"]) == (4.0, 3, 10, 40)
    assert search["wrong_because"] == {"error": 1}
    assert out["costs"]["m"]["everything"]["does_not_fit"] == {
        "answers": 40, "estimated_tokens": 98_000, "window": 8192, "answer_room": 1024}
    md = (tmp_path / "out/fair_report.md").read_text()
    main, bare = md.split("## What the models already know")
    assert "about 98,000 tokens, against a window of 8,192" in main and "No documents" not in main
    assert "| m | 0/40 | 1.0 |" in bare and "isn't compared" in bare
    assert "| direct_factual | m | 20/20 | 20/20 |" in main and "| two_step | m | 19/20 | 20/20 |" in main
    assert "used during development" in md and "Nobody has read the answers yet" in md


def test_failures_are_reported_by_their_kind(tmp_path, questions):
    kinds = {"Q00": {"error": "LLMTimeoutError: slow"}, "Q01": {"error": "ProgramError: KeyError"},
             "Q02": {"error": "LLMResponseError: the server failed twice", "server_failed": True}, "Q03": {"answer": " "},
             "Q04": {"error": "PromptTooLongError: x"}, "Q05": {"error": "odd"}, "Q06": {"error": "time budget exhausted", "status": "timeout"}}
    make_run(tmp_path / "m", questions(40), *outcome(40, 0, 0), change=lambda rec: rec | kinds.get(rec["case_id"], {})
             if rec["mode"] == "agentic" else rec)
    out = fair_report.build([("m", tmp_path / "m")], tmp_path / "out")
    agent = out["costs"]["m"]["agentic"]
    assert agent["failed"] == {"timeout": 2, "our own fault": 1, "server": 1, "broken reply": 1, "prompt too long": 1, "other": 1}
    assert out["costs"]["m"]["standard"]["failed"] == {}
    md = (tmp_path / "out/fair_report.md").read_text()
    assert "| m | Agent | 2 | 1 | 1 | 1 | 1 | 1 |" in md
    assert "1 answer failed because of a fault in this program, not because of a model" in md.split("##")[0]


def test_model_calls_are_counted_from_the_recorded_calls(tmp_path, questions):
    def change(rec):
        return rec | {"calls": [{}, {"error": "LLMTimeoutError"}], "llm_calls": 1} if rec["mode"] == "agentic" else rec

    make_run(tmp_path / "m", questions(40), *outcome(40, 0, 0), change=change)
    assert fair_report.build([("m", tmp_path / "m")], tmp_path / "out")["costs"]["m"]["agentic"]["model_calls"] == 2


def test_the_report_says_what_scored_it_and_how_many_models_are_missing(tmp_path, questions, monkeypatch):
    ids = questions(4)
    for name in "ab":
        make_run(tmp_path / name, ids, *outcome(4, 1, 0, both_right=1))
    runs = [(n, tmp_path / n) for n in "ab"]
    monkeypatch.setattr(lock, "_git", lambda *a: "" if a[0] == "status" else "5c0red")
    out = fair_report.build(runs, tmp_path / "out", labels="1.1")
    assert out["scored_with"] == {"labels": "1.1", "scoring": "2.0", "commit": "5c0red"}
    md = (tmp_path / "out/fair_report.md").read_text()
    assert "label version 1.1" in md and "commit `5c0red`" in md and "**Only 2 of the 3 models**" in md
    data = json.loads((tmp_path / "sets/large/corpus/MANIFEST.json").read_text())
    data["locked"]["models"] = 2
    (tmp_path / "sets/large/corpus/MANIFEST.json").write_text(json.dumps(data))
    fair_report.build(runs, tmp_path / "out")
    md = (tmp_path / "out/fair_report.md").read_text()
    assert "2 of the 2 models" in md and "**Only" not in md


def test_different_search_results_are_reported_and_not_refused(tmp_path, questions):
    ids = questions(4)
    for name in "ab":
        make_run(tmp_path / name, ids, *outcome(4, 1, 0, both_right=1))
        (tmp_path / name / "fixed_retrieval.jsonl").write_text("".join(json.dumps(
            {"case_id": q, "texts": ["one" if name == "a" or q != "Q02" else "two"], "sources": ["alpha.txt"]}) + "\n" for q in ids))
    path = tmp_path / "b/config.json"
    path.write_text(json.dumps(json.loads(path.read_text()) | {"search_changes": [
        {"at": "x", "case_ids": ["Q01"]}, {"at": "y", "case_ids": ["Q01", "Q03"]}]}))
    one = fair_report.build([("a", tmp_path / "a")], tmp_path / "out")
    assert one["search_differences"] == {} and "found the same passages" in (tmp_path / "out/fair_report.md").read_text()
    both = fair_report.build([(n, tmp_path / n) for n in "ab"], tmp_path / "out")
    assert both["search_differences"] == {"b": {"from_first_model": ["Q02"], "after_a_restart": ["Q01", "Q03"]}}
    md = (tmp_path / "out/fair_report.md").read_text().split("## What each approach cost")[0]
    assert "Search didn't always find the same passages" in md
    assert "b: 3 of 4 questions (1 other than for a, 2 changed after a restart)" in md


def test_the_report_names_the_search_settings_and_the_title_line(tmp_path, questions):
    ids = questions(4)
    make_run(tmp_path / "a", ids, *outcome(4, 1, 0, both_right=1), extra_modes=["everything"])
    make_run(tmp_path / "b", ids, *outcome(4, 1, 0, both_right=1), title_lines=False)
    a, b = ((fair_report.build([(n, tmp_path / n)], tmp_path / f"out-{n}"), (tmp_path / f"out-{n}/fair_report.md").read_text())[1]
            for n in "ab")
    for text in ("1,200 characters (150 of them shared with the next)", "50 candidates", "with the reranker", "window 12,288",
                 "on the cpu", "Every passage starts with its document's title and year"):
        assert text in a, text
    assert "Paste everything reads whole files, which already open with them" in a
    assert "title and year" not in b and "Paste everything reads whole files" not in b


def test_runs_that_cannot_be_compared_are_refused(tmp_path, questions):
    ids = questions(40)
    sides = outcome(40, 0, 0)

    def refused(*names):
        with pytest.raises(ValueError) as e:
            fair_report.build([(n, tmp_path / n) for n in names], tmp_path / "out")
        return str(e.value)

    for name, config in {"a": {}, "b": {"num_ctx": 16384}, "c": {"fair": False}}.items():
        make_run(tmp_path / name, ids, *sides, **config)
    assert "these differ: num_ctx" in refused("a", "b") and "fair conditions" in refused("c")
    assert "two runs are called a" in refused("a", "a")
    lines = (tmp_path / "a/records.jsonl").read_text().splitlines(keepends=True)
    (tmp_path / "a/records.jsonl").write_text("".join(lines[:-1]))
    assert "79 answers, 80 expected" in refused("a")


@pytest.mark.parametrize("field", ["commit", "ollama_version", "digest"])
def test_runs_from_different_versions_are_refused(tmp_path, questions, field):
    ids = questions(40)
    for name in "ab":
        make_run(tmp_path / name, ids, *outcome(40, 0, 0))

    def starts(name, *values):
        path = tmp_path / name / "config.json"
        same = {"commit": "c", "ollama_version": "1", "digest": name}
        path.write_text(json.dumps(json.loads(path.read_text()) | {"starts": [same | v for v in values]}))

    runs = [(n, tmp_path / n) for n in "ab"]
    starts("a", {}, {})
    starts("b", {}, {})
    fair_report.build(runs, tmp_path / "out")
    starts("b", {}, {field: "other"})                                      # one resumed on another version
    with pytest.raises(ValueError, match=field):
        fair_report.build(runs, tmp_path / "out")
    if field != "digest":
        starts("b", {field: "other"})
        with pytest.raises(ValueError, match=field):
            fair_report.build(runs, tmp_path / "out")


def test_answers_that_could_not_be_sent_or_needed_another_attempt_are_counted(tmp_path, questions):
    def change(rec):
        if rec["mode"] == "agentic" and rec["case_id"] in ("Q00", "Q01"):
            return rec | {"error": "PromptTooLongError: a prompt of about 9,000 tokens", "answer": ""}
        return rec | {"failed_attempts": [{"http_status": 500}]} if rec["case_id"] == "Q02" else rec

    make_run(tmp_path / "m", questions(40), *outcome(40, 0, 0), change=change)
    out = fair_report.build([("m", tmp_path / "m")], tmp_path / "out")
    agent = out["costs"]["m"]["agentic"]
    assert (agent["errors"], agent["prompt_too_long"], agent["asked_again"]) == (2, 2, 1)
    md = (tmp_path / "out/fair_report.md").read_text()
    assert "Prompt too long" in md and "the agent was asked again for 1 answer" in md
    assert "runs out of time while improving an answer" in md and "isn't asked again" in md


# --- blind readings ---------------------------------------------------------

def _export(tmp_path, runs, folder="blind"):
    fair_report.export_blind(runs, tmp_path / folder, tmp_path / f"{folder}-key")


def _blind(tmp_path, runs, marker):
    _export(tmp_path, runs)
    answers = json.loads((tmp_path / "blind/answers_to_mark.json").read_text())
    path = tmp_path / "marks.json"
    path.write_text(json.dumps({a["id"]: marker(a) for a in answers}))
    return answers, str(tmp_path / "blind-key/key.json"), str(path)


def test_the_reader_sees_each_different_answer_once_and_not_who_wrote_it(tmp_path, questions):
    ids = questions(40)

    def notes(rec):
        if rec["mode"] in ("agentic", "team"):
            rec["answer"] = rec["answer"].replace("[1]", "[4, 11]") + "\n\n> ⚠ Verification: 1 statement(s) could not be confirmed."
        return rec

    for name in ("llama", "qwen"):
        make_run(tmp_path / name, ids, *outcome(40, 5, 0), change=notes, team=[True] * 40)
    runs = [(n, tmp_path / n) for n in ("llama", "qwen")]
    answers, key_file, _ = _blind(tmp_path, runs, lambda a: "right")
    assert len(answers) == 70                    # 10 questions that all got right, and 30 with a right and a wrong answer
    assert set(answers[0]) == {"id", "question", "reference_answer", "evidence", "answer"}
    assert [a["id"].split("-")[0] for a in answers] == [f"A{i:03}" for i in range(1, 71)]
    assert [a["question"] for a in answers] != sorted(a["question"] for a in answers)
    text = (tmp_path / "blind/answers_to_mark.json").read_text()
    assert not any(x in text for x in ("agentic", "standard", "team", "researcher", "llama", "qwen", "Verification", "[4", "Q00", "correct"))
    key = json.loads(open(key_file).read())
    assert sum(len(a["written_by"]) for a in key["answers"].values()) == 240
    _export(tmp_path, runs[::-1], "again")
    assert (tmp_path / "again/answers_to_mark.json").read_text() == text


def test_a_reading_that_disagrees_makes_the_conclusion_depend_on_the_scoring(tmp_path, questions):
    make_run(tmp_path / "m", questions(80), *outcome(80, 20, 2))
    runs = [("m", tmp_path / "m")]
    # This reader finds a contradiction in every answer that scoring 2.0 calls right.
    _, key, marks = _blind(tmp_path, runs, lambda a: {"mark": "mixed", "why": "x"} if "At 7" in a["answer"] else "wrong")
    out = fair_report.build(runs, tmp_path / "out", key_file=key, marks_files=[("reading 1", marks), ("reading 2", _second(tmp_path, marks))])
    assert {k: s["average"]["conclusion"] for k, s in out["scorings"].items()} == {
        "scoring 2.0": "clear gain", "reading 1, partly right counts as right": "clear gain",
        "reading 1, partly right counts as wrong": "not worth it", "reading 2, partly right counts as right": "clear gain",
        "reading 2, partly right counts as wrong": "not worth it"}
    assert out["conclusion"] == out["model_conclusions"]["m"] == "depends on the scoring"

    md = (tmp_path / "out/fair_report.md").read_text()
    assert "**Depends on the scoring.**" in md and "Nobody has read" not in md and md.count("Agent minus single search, in points:") == 5


def test_a_reading_that_agrees_keeps_the_conclusion_and_errors_need_no_mark(tmp_path, questions):
    def fail_one(rec):
        return rec | {"error": "LLMTimeoutError: slow", "answer": ""} if rec["case_id"] == "Q79" else rec

    make_run(tmp_path / "m", questions(80), *outcome(80, 20, 2), change=fail_one)
    runs = [("m", tmp_path / "m")]
    answers, key, marks = _blind(tmp_path, runs, lambda a: "right" if "At 7" in a["answer"] else "wrong")
    assert all(a["answer"] for a in answers)
    out = fair_report.build(runs, tmp_path / "out", key_file=key, marks_files=[("r1", marks), ("r2", _second(tmp_path, marks))])
    assert out["conclusion"] == "clear gain" and len(out["scorings"]) == 5
    assert out["scorings"]["r1, partly right counts as right"]["right"]["m"]["agentic"] == [30, 80]


def test_incomplete_or_foreign_marks_are_refused(tmp_path, questions):
    make_run(tmp_path / "m", questions(40), *outcome(40, 5, 0))
    runs = [("m", tmp_path / "m")]
    _, key, marks = _blind(tmp_path, runs, lambda a: "right")

    def refused(**kw):
        with pytest.raises(ValueError) as e:
            fair_report.build(runs, tmp_path / "out", **{"key_file": key, "marks_files": [("r", marks)], **kw})
        return str(e.value)

    good = json.loads(open(marks).read())
    first, second = list(good)[:2]
    for change, message in (({first: "maybe"}, "aren't one of right, mixed, wrong"), ({"A999": "right"}, "unknown answers")):
        (tmp_path / "bad.json").write_text(json.dumps(good | change))
        assert message in refused(marks_files=[("r", tmp_path / "bad.json")])
    (tmp_path / "bad.json").write_text(json.dumps({k: v for k, v in good.items() if k != second}))
    assert f"1 answers have no mark ({second})" in refused(marks_files=[("r", tmp_path / "bad.json")])
    (tmp_path / "bad.json").write_text(json.dumps(good)[:-1] + f', "{first}": "wrong"}}')
    assert f"{first} is marked twice" in refused(marks_files=[("r", tmp_path / "bad.json")])
    assert "key file" in refused(key_file=None)
    records = (tmp_path / "m/records.jsonl").read_text()
    (tmp_path / "m/records.jsonl").write_text(records.replace("The Alpha depot opens at 9", "It opens at 9"))
    assert "key doesn't match" in refused()


@pytest.mark.parametrize("copy", [lambda t: t, lambda t: json.dumps(json.loads(t), indent=3),
                                  lambda t: json.dumps(dict(reversed(json.loads(t).items())))])
def test_one_reading_cannot_count_as_two(tmp_path, questions, capsys, copy):
    make_run(tmp_path / "m", questions(40), *outcome(40, 5, 0))
    runs = [("m", tmp_path / "m")]
    _, key, marks = _blind(tmp_path, runs, lambda a: "right")
    (tmp_path / "copy.json").write_text(copy(open(marks).read()))
    for second in (marks, tmp_path / "copy.json"):
        with pytest.raises(ValueError, match="r1 and r2 are the same reading"):
            fair_report.build(runs, tmp_path / "out", key_file=key, marks_files=[("r1", marks), ("r2", second)])
        assert cli(["blind-differences", "--answers", str(tmp_path / "blind/answers_to_mark.json"), "--marks", marks,
                    "--marks", str(second)]) == 3
        assert "same reading" in capsys.readouterr().err


@pytest.mark.parametrize("content,message", [
    ("not json", "isn't valid JSON"), ('[{"id": "A001", "mark": "right"}]', 'one object like {"A001-'),
    ('{"%s": {"why": "x"}}', "%s has no mark"), ('{"%s": ["right"]}', "aren't one of right, mixed, wrong"),
    ('{"%s": "Right"}', "aren't one of right, mixed, wrong"), (None, "no file")])
def test_wrong_marks_get_a_clear_message(tmp_path, questions, capsys, content, message):
    make_run(tmp_path / "m", questions(40), *outcome(40, 5, 0))
    answers, key, marks = _blind(tmp_path, [("m", tmp_path / "m")], lambda a: "right")
    first = answers[0]["id"]
    if content is None:
        os.unlink(marks)
    elif "%s" in content:
        wrong = json.loads(content.replace("%s", first))
        with open(marks) as f:
            good = json.load(f)
        with open(marks, "w") as f:
            json.dump(good | wrong, f)
    else:
        with open(marks, "w") as f:
            f.write(content)
    assert cli(["fair-report", "--run", f"m={tmp_path / 'm'}", "--out", str(tmp_path / "o"), "--key", key, "--marks", f"r={marks}"]) == 3
    err = capsys.readouterr().err
    assert message.replace("%s", first) in err and "marks.json" in err
    assert cli(["blind-differences", "--answers", str(tmp_path / "blind/answers_to_mark.json"), "--marks", f"r1={marks}",
                "--marks", f"r2={marks}"]) == 3
    assert "without a name" in capsys.readouterr().err


def test_marks_cannot_be_used_for_the_answers_of_another_export(tmp_path, questions):
    ids = questions(40)
    make_run(tmp_path / "first", ids, *outcome(40, 5, 0))
    make_run(tmp_path / "second", ids, *outcome(40, 5, 0),
             change=lambda rec: rec | {"answer": rec["answer"].replace("The Alpha", "Our Alpha")})
    _, _, marks = _blind(tmp_path, [("m", tmp_path / "first")], lambda a: "right")
    _export(tmp_path, [("m", tmp_path / "second")])                        # as many answers, in the same order
    with pytest.raises(ValueError, match="have no mark"):
        fair_report.build([("m", tmp_path / "second")], tmp_path / "out",
                          key_file=tmp_path / "blind-key/key.json", marks_files=[("r", marks)])


def test_the_key_is_kept_apart_from_what_the_reader_gets(tmp_path, questions):
    make_run(tmp_path / "m", questions(4), *outcome(4, 1, 0, both_right=1))
    runs = [("m", tmp_path / "m")]
    for key_dir in (tmp_path / "blind", tmp_path / "blind/key", tmp_path):
        with pytest.raises(ValueError, match="key"):
            fair_report.export_blind(runs, tmp_path / "blind", key_dir)
    _export(tmp_path, runs)
    assert [p.name for p in (tmp_path / "blind").iterdir()] == ["answers_to_mark.json"]


def test_locked_answers_are_only_written_where_git_ignores_them(tmp_path):
    repo = tmp_path / "repo"
    (repo / "results").mkdir(parents=True)
    (tmp_path / "outside").mkdir()
    subprocess.run(["git", "init", "-q", str(repo)], check=True)
    (repo / ".gitignore").write_text("results/\n")
    blind.check_private(repo / "results/new/folder")
    blind.check_private(tmp_path / "outside/new")
    with pytest.raises(ValueError, match="git doesn't ignore"):
        blind.check_private(repo / "new/folder")


def test_a_locked_export_checks_both_folders(tmp_path, questions, monkeypatch):
    make_run(tmp_path / "m", questions(4), *outcome(4, 1, 0, both_right=1))
    metas, rows = fair_report.load([("m", tmp_path / "m")], "1.0", None)
    metas["m"]["config"]["part"] = "locked"
    monkeypatch.setattr(fair_report, "load", lambda *a: (metas, rows))
    monkeypatch.setattr(fair_report, "run_cases", lambda *a, **k: {})
    seen = []
    monkeypatch.setattr(blind, "check_private", seen.append)
    monkeypatch.setattr(blind, "export", lambda *a: 0)
    _export(tmp_path, [])
    assert seen == [tmp_path / "blind", tmp_path / "blind-key"]


# --- settling what two readings disagree on ---------------------------------

def test_a_person_settles_only_the_answers_on_which_the_readings_differ(tmp_path, questions, capsys):
    make_run(tmp_path / "m", questions(80), *outcome(80, 20, 2))
    runs = [("m", tmp_path / "m")]
    answers, key, first = _blind(tmp_path, runs, lambda a: "right" if "At 7" in a["answer"] else "wrong")
    good = json.loads(open(first).read())
    unsure = [i for i, mark in good.items() if mark == "right"][:3]
    (tmp_path / "two.json").write_text(json.dumps(good | dict.fromkeys(unsure, "mixed")))
    args = ["--answers", str(tmp_path / "blind/answers_to_mark.json"), "--marks", first, "--marks", str(tmp_path / "two.json")]
    assert cli(["blind-differences", *args]) == 0 and "3 of 102" in capsys.readouterr().out
    to_settle = json.loads((tmp_path / "blind/answers_to_settle.json").read_text())
    assert to_settle == [a for a in answers if a["id"] in unsure]          # as the reader saw them, without any mark

    marks = [("reading 1", first), ("reading 2", tmp_path / "two.json")]
    unsettled = fair_report.build(runs, tmp_path / "out", key_file=key, marks_files=marks)
    assert unsettled["readings"] == {"answers": 102, "differ": 3, "settled": 0}
    assert "The two readings differ on 3 of 102 answers. Nobody has settled them yet." in (tmp_path / "out/fair_report.md").read_text()
    (tmp_path / "settled.json").write_text(json.dumps(dict.fromkeys(unsure, "wrong")))
    code = cli(["fair-report", "--run", f"m={tmp_path / 'm'}", "--out", str(tmp_path / "out"), "--key", key,
                "--marks", f"reading 1={first}", "--marks", f"reading 2={tmp_path / 'two.json'}",
                "--settled", str(tmp_path / "settled.json")])
    out = json.loads((tmp_path / "out/fair_report.json").read_text())
    assert code == 0 and out["readings"] == {"answers": 102, "differ": 3, "settled": 3} and len(out["scorings"]) == 7
    right = [out["scorings"][f"settled, partly right counts as {w}"]["right"]["m"] for w in ("right", "wrong")]
    before = unsettled["scorings"]["reading 1, partly right counts as right"]["right"]["m"]
    assert right[0] == right[1] and sum(x[0] for x in right[0].values()) < sum(x[0] for x in before.values())
    assert "A person settled those 3" in (tmp_path / "out/fair_report.md").read_text()


def test_settling_needs_two_readings_and_exactly_the_answers_that_differ(tmp_path, questions):
    make_run(tmp_path / "m", questions(40), *outcome(40, 5, 0))
    runs = [("m", tmp_path / "m")]
    _, key, marks = _blind(tmp_path, runs, lambda a: "right")
    good = json.loads(open(marks).read())
    a, b = list(good)[:2]
    (tmp_path / "two.json").write_text(json.dumps(good | {a: "wrong"}))
    for settled, readings, message in (({a: "right"}, 1, "two readings"), ({}, 2, "no mark"), ({a: "right", b: "right"}, 2, "unknown")):
        (tmp_path / "settled.json").write_text(json.dumps(settled))
        with pytest.raises(ValueError, match=message):
            fair_report.build(runs, tmp_path / "out", key_file=key, settled_file=tmp_path / "settled.json",
                              marks_files=[("one", marks), ("two", tmp_path / "two.json")][:readings])


@pytest.mark.parametrize("parts,said", [
    ([("clear gain", False), ("clear gain", True)], "clear gain, whether it is worth it depends on the scoring"),
    ([("clear gain", True), ("not shown", True)], "whether there is a clear difference depends on the scoring, not worth it"),
    ([("clear gain", False), ("clear loss", True)], "depends on the scoring"),
    ([("not shown", False), ("not shown", True)], "whether it is worth it depends on the scoring"),
    ([("clear loss", True), ("clear loss", True)], "clear loss, not worth it"),
    ([("not shown", False), ("not shown", False)], "not shown"),
])
def test_the_two_parts_of_a_conclusion_are_compared_separately(parts, said):
    assert fair_report.agree([{"clear": c, "not_worth_it": w} for c, w in parts]) == said


def test_only_the_approaches_that_were_read_get_a_figure_from_a_reading(tmp_path, questions):
    make_run(tmp_path / "m", questions(40), *outcome(40, 5, 0), extra_modes=["no_documents"])
    runs = [("m", tmp_path / "m")]
    _, key, marks = _blind(tmp_path, runs, lambda a: "right")
    fair_report.build(runs, tmp_path / "out", key_file=key, marks_files=[("r", marks)])
    assert "| m | 0/40 | — | — | 1.0 |" in (tmp_path / "out/fair_report.md").read_text()


def test_answers_that_may_show_their_writer_are_listed_for_the_one_who_exports_them(tmp_path, questions, capsys):
    def slip(rec):
        if rec["mode"] == "team" and rec["case_id"] == "Q03":
            rec["answer"] = "As the checker pointed out, my earlier answer was wrong. " + rec["answer"]
        return rec

    make_run(tmp_path / "m", questions(8), *outcome(8, 1, 0, both_right=1), team=[True] * 8, change=slip)
    assert cli(["blind-export", "--run", f"m={tmp_path / 'm'}", "--out", str(tmp_path / "b"), "--key-dir", str(tmp_path / "k")]) == 0
    printed = capsys.readouterr().out
    assert "1 answer may show who wrote it" in printed
    ids = json.loads((tmp_path / "k/key.json").read_text())["may_show_its_writer"]
    assert len(ids) == 1 and ids[0] in printed and "may_show" not in (tmp_path / "b/answers_to_mark.json").read_text()


def test_text_to_read_drops_citations_and_notes():
    assert blind.text_to_read("It opens at 7 [1, 2].\nAnswer: At 7. [3]\n\n> Note: x") == "It opens at 7.\nAnswer: At 7."


def test_text_to_read_keeps_every_line_that_the_model_wrote():
    for text in ("> Answer: 60 dollars", "The limit is:\n> 60 dollars\n\nAnswer: 60 dollars"):
        assert blind.text_to_read(text) == text
        notes = "\n\n> ⚠ Verification: 2 statement(s) could not be confirmed.\n\n> Note: statements that information is missing"
        assert blind.text_to_read(text + notes) == text


@pytest.mark.parametrize("text", [
    "I apologize for the confusion. It is 60.", "My apologies, it is 60.", "Thank you for the feedback.", "Here is the updated answer: 60",
    "This is the corrected version.", "Correction: it is 60", "As my previous response said", "I fixed the problem with the draft"])
def test_words_that_only_a_rewrite_uses_are_listed(text):
    assert blind._TELLS_RE.search(text)
    assert not blind._TELLS_RE.search("The previous edition required 8 characters, and a correction is allowed.")


# --- commands and the published file ----------------------------------------

@pytest.mark.parametrize("command,texts", [
    ("run", ["--part locked --locked-file", "--label official", "standard,agentic,team,everything,no_documents", "--resume-reason",
             "--accept-failures", "If it stops", "locked_runs.json", "Ollama version", "commit"]),
    ("fair-report", ["NAME=DIR", "NAME=FILE", '"mixed"', '"why"']),
    ("blind-export", ["NAME=DIR", '"right"']),
    ("blind-differences", ["without a name", '"why"']),
    ("locked-block", ["MANIFEST.json", "--num-ctx"])])
def test_the_help_shows_the_whole_command_and_the_marks_format(capsys, command, texts):
    with pytest.raises(SystemExit):
        cli([command, "--help"])
    shown = capsys.readouterr().out
    assert all(text in shown for text in texts), [t for t in texts if t not in shown]


def test_the_commands_work_from_end_to_end(tmp_path, questions, capsys):
    make_run(tmp_path / "m", questions(40), *outcome(40, 5, 0))
    run = ["--run", f"m={tmp_path / 'm'}"]
    assert cli(["blind-export", *run, "--out", str(tmp_path / "blind"), "--key-dir", str(tmp_path / "key")]) == 0
    answers = json.loads((tmp_path / "blind/answers_to_mark.json").read_text())
    for n in (1, 2):
        (tmp_path / f"marks{n}.json").write_text(json.dumps({a["id"]: {"mark": "right", "why": f"reader {n}"} for a in answers}))
    assert cli(["fair-report", *run, "--out", str(tmp_path / "out"), "--key", str(tmp_path / "key/key.json"),
                *(x for n in (1, 2) for x in ("--marks", f"reading {n}={tmp_path / f'marks{n}.json'}"))]) == 0
    assert "Conclusion: whether it is worth it depends on the scoring" in capsys.readouterr().out and (tmp_path / "out/fair_report.md").exists()
    assert cli(["fair-report", "--run", "nonsense", "--out", str(tmp_path / "out")]) == 3
    assert "NAME=PATH" in capsys.readouterr().err


def test_the_set_decides_the_scoring_and_reasons_reach_the_report_and_the_export(tmp_path, questions):
    from evals import report

    make_run(tmp_path / "m", questions(40), *outcome(40, 5, 0))
    out = report.build(tmp_path / "m", tmp_path / "scored")
    assert out["meta"]["scoring"]["scoring_version"] == "2.0"
    md = (tmp_path / "scored/report.md").read_text()
    assert "First reason for each wrong answer" in md and "missing_fact 25" in md and "Answer line missing" in md
    row = json.loads((tmp_path / "scored/scored_rows.jsonl").read_text().splitlines()[-1])
    assert row["score_reason"].startswith("missing_fact: f1") and row["scored_text"] == "At 9 in the morning."
    published = export(tmp_path / "m", None, "1.0", None)
    assert published["scoring"]["scorer"] == "2.0" and published["model_digest"] == "m"
    assert {a["reason"] for a in published["answers"] if a["correct"]} == {"right"}
    assert all(a["reason"].startswith("missing_fact") for a in published["answers"] if not a["correct"])
