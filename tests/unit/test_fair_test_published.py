"""The published results of the fair test: every number agrees with the others, and no question is in them."""

import importlib.util
import json
from pathlib import Path

import pytest

from evals import fair_report

ROOT = Path(__file__).resolve().parents[2]
SAVED = json.loads((ROOT / "evals/published/2026-12-29_fair-test.json").read_text())
PAIRS = {"agent_vs_search": ("agentic", "standard"), "team_vs_search": ("team", "standard"), "team_vs_agent": ("team", "agentic")}
PARTS = pytest.mark.parametrize("part", [SAVED["main"], SAVED["small"]], ids=["main", "small"])

spec = importlib.util.spec_from_file_location("export_fair_test", ROOT / "scripts" / "export_fair_test.py")
export_fair_test = importlib.util.module_from_spec(spec)
spec.loader.exec_module(export_fair_test)


@PARTS
def test_every_difference_follows_from_the_right_answers(part):
    for scoring in part["scorings"]:
        for name, (one, other) in PAIRS.items():
            gaps = {model: (right[one] - right[other]) / part["questions"] for model, right in scoring["right"].items()}
            for model, gap in gaps.items():
                assert scoring[name]["models"][model]["difference"] == pytest.approx(gap)
            assert scoring[name]["average"]["difference"] == pytest.approx(sum(gaps.values()) / len(gaps))


@PARTS
def test_every_conclusion_follows_from_its_range_and_exact_test(part):
    def conclude(found: dict, level: float) -> dict:
        return fair_report.conclude(found["low"], found["high"], found["exact_test_p"], level, part["questions"])

    for name in PAIRS:
        level = fair_report.LEVEL if name == "agent_vs_search" else fair_report.TEAM_LEVEL
        overall = part["conclusions"][name]
        found = [([s[name]["average"] for s in part["scorings"]], level, overall["average"]),
                 *(([s[name]["models"][model] for s in part["scorings"]], level / 3, overall["models"][model])
                   for model in SAVED["models"])]
        for by_scoring, share, said in found:
            parts = [conclude(f, share) for f in by_scoring]
            assert [f["conclusion"] for f in by_scoring] == [fair_report.agree([p]) for p in parts]
            assert said == fair_report.agree(parts)


@PARTS
def test_partly_right_answers_only_ever_add_to_the_right_ones(part):
    by = {(s["scored_by"], s["partly_right_counts"]): s["right"] for s in part["scorings"]}
    for reader in ("reading_1", "reading_2", "settled"):
        for model, right in by[reader, "right"].items():
            assert all(by[reader, "wrong"][model][mode] <= n <= part["questions"] for mode, n in right.items())


def test_the_settled_answers_add_up():
    s = SAVED["settling"]
    assert s["settled_by_two_more_language_models"] + s["settled_by_the_author"] == s["different_texts_marked_differently"] == 36
    assert sum(SAVED[part]["read"]["marked_differently"] for part in ("main", "small")) == s["of_these_in_a_comparison"]


def test_the_export_leaves_out_which_questions_were_won():
    found = {"difference": 0.1, "low": 0.0, "high": 0.2, "range": "95%", "exact_test_p": 0.5, "wins": ["secret-01"],
             "losses": ["secret-02", "secret-03"], "conclusion": "not shown"}
    kept = export_fair_test._comparison({"average": found, "models": {"m": found}})
    assert (kept["average"]["questions_won"], kept["models"]["m"]["questions_lost"]) == (1, 2)
    assert "secret" not in json.dumps(kept)


def test_an_unread_report_is_refused():
    report = {"scorings": {"scoring 2.0": {}}, "models": dict.fromkeys(export_fair_test.MODELS)}
    with pytest.raises(ValueError, match="both readings and the settled marks"):
        export_fair_test.build(report, report)
