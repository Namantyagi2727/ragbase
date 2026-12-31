"""
scripts/export_fair_test.py — Save the results of the fair test in evals/published/, without a question or an answer.

    python scripts/export_fair_test.py REPORT_DIR

REPORT_DIR holds main/fair_report.json (all 80 questions) and slice/fair_report.json (19 of them again, on documents short
enough to paste whole), both written by `python -m evals fair-report`. The questions aren't published, so only
counts, scores, times and conclusions are copied. How many questions an approach won is kept, but not which ones.

The report calls every settled answer settled by a person. SETTLED says who really did it.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "evals" / "published" / "2026-12-29_fair-test.json"

MODELS = {"llama3.2": "llama3.2 3B", "qwen3.5": "qwen3.5 9B", "gemma4": "gemma4 12B"}
APPROACHES = {"standard": "Single search", "agentic": "Agent", "team": "Team", "everything": "Paste everything"}
BARE = "no_documents"

# The report's names for the scorings, as (who scored, how partly right answers count).
SCORINGS = {"scoring 2.0": ("keywords", None)} | {
    f"{reader}, partly right counts as {counts}": (name, counts)
    for reader, name in (("reading1", "reading_1"), ("reading2", "reading_2"), ("settled", "settled"))
    for counts in ("right", "wrong")}

# Counted over all answers that were read: the 80 questions, the 19 again, and both without documents.
SETTLED = {
    "answers_read": 1245, "different_texts_marked_differently": 36,
    "settled_by_two_more_language_models": 26, "settled_by_the_author": 10,
    "of_these_in_a_comparison": 19,
    "called_a_judgement_call_by_each_of_the_two": [32, 33],
    "author_matches_neither_of_the_two": 2,
}


def _compared(found: dict) -> dict:
    return {"difference": found["difference"], "low": found["low"], "high": found["high"], "range": found["range"],
            "exact_test_p": found["exact_test_p"], "questions_won": len(found["wins"]),
            "questions_lost": len(found["losses"]), "conclusion": found["conclusion"]}


def _comparison(compared: dict) -> dict:
    return {"average": _compared(compared["average"]),
            "models": {name: _compared(found) for name, found in compared["models"].items()}}


def _overall(found: dict) -> dict:
    return {"average": found["conclusion"], "models": found["model_conclusions"]}


def _cost(cost: dict) -> dict:
    if (unfit := cost["does_not_fit"]):
        return {"answers": 0, "does_not_fit": unfit["answers"], "estimated_tokens": unfit["estimated_tokens"],
                "window": unfit["window"]}
    kept = {"answers": cost["answers"], "median_s": cost["median_s"], "p95_s": cost["p95_s"],
            "model_calls": cost["model_calls"], "prompt_tokens": cost["prompt_tokens"],
            "answer_tokens": cost["answer_tokens"], "errors": cost["errors"]}
    if cost["simple_route"] is not None:
        kept["simple_route"] = cost["simple_route"]
    if "team" in cost:
        kept["answers_with_a_failed_check"] = cost["team"]["answers_with_failures"]
    return kept


def part(report: dict) -> dict:
    """One report, without the IDs of its questions."""
    keywords = report["scorings"]["scoring 2.0"]
    return {
        "questions": report["questions"]["count"], "repeats": report["questions"]["repeats"],
        "read": {"different_texts": report["readings"]["answers"], "marked_differently": report["readings"]["differ"]},
        "conclusions": {"agent_vs_search": _overall(report),
                        **{name: _overall(found) for name, found in report["extras"].items()}},
        "scorings": [{
            "scored_by": SCORINGS[label][0], "partly_right_counts": SCORINGS[label][1],
            "right": {model: {mode: right[mode][0] for mode in APPROACHES if mode in right}
                      for model, right in scoring["right"].items()},
            "agent_vs_search": _comparison(scoring),
            **{name: _comparison(found) for name, found in scoring["extras"].items()},
        } for label, scoring in report["scorings"].items()],
        "costs": {model: {mode: _cost(cost) for mode, cost in costs.items() if mode in APPROACHES}
                  for model, costs in report["costs"].items()},
        "right_without_documents_by_keywords": {model: right[BARE][0] for model, right in keywords["right"].items()},
    }


def build(main: dict, small: dict) -> dict:
    for report in (main, small):
        if list(report["scorings"]) != list(SCORINGS) or list(report["models"]) != list(MODELS):
            raise ValueError("the report needs all three models, both readings and the settled marks")
    return {
        "what": "Results of the fair test: counts, scores, times and conclusions. The questions and answers aren't published.",
        "finished": "2026-12-29", "commit": main["scored_with"]["commit"],
        "models": {name: {"name": MODELS[name], "ollama": x["name"], "digest": x["digest"]}
                   for name, x in main["models"].items()},
        "approaches": APPROACHES, "settling": SETTLED,
        "main": part(main), "small": part(small),
    }


def main(argv: list[str]) -> int:
    if len(argv) != 1:
        print("usage: python scripts/export_fair_test.py REPORT_DIR", file=sys.stderr)
        return 2
    reports = [json.loads((Path(argv[0]) / name / "fair_report.json").read_text()) for name in ("main", "slice")]
    OUT.write_text(json.dumps(build(*reports), indent=1) + "\n")
    print(f"Wrote {OUT.relative_to(ROOT)} ({OUT.stat().st_size // 1024} KB)")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
