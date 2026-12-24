"""
evals/readings.py — Compare the keyword check with the two readings of the published answers.

    python -m evals.readings

The keyword check looks for expected facts and known-wrong statements, so it can pass an answer that
says the opposite of the truth. A language model therefore read each different answer against the
source documents, twice, without seeing which approach wrote it or how it was scored. The marks are in
evals/published/. "mixed" means partly right: the right answer is there, but it is contradicted,
incomplete or mixed with something false. So the figures are given both ways: counted as wrong and
counted as right.
"""

from __future__ import annotations

import json
import math
import random
from pathlib import Path

from evals.metrics import paired_comparison, percentile

PUBLISHED = Path(__file__).resolve().parent / "published"
ANSWERS = PUBLISHED / "2026-10-15_llama3.2-3b.json"
READINGS = PUBLISHED / "2026-10-15_llama3.2-3b_readings.json"
READING_IDS = ("reading_1", "reading_2")
RESAMPLES = 100_000
SEED = 20261222


def keyword_rows(saved: dict, modes: list[str]) -> list[dict]:
    return [{"case_id": a["case_id"], "mode": a["mode"], "repeat": a["repeat"], "correct": a["correct"]}
            for a in saved["answers"] if a["mode"] in modes]


def reading_rows(readings: dict, reading: str, mixed_counts: bool) -> list[dict]:
    """One row per answer, scored by one reading. mixed_counts: count partly right answers as right."""
    right = {"right", "mixed"} if mixed_counts else {"right"}
    return [{"case_id": a["case_id"], **run, "correct": a[reading]["mark"] in right}
            for a in readings["answers"] for run in a["runs"]]


def difference_range(differences: list[float]) -> tuple[float, float]:
    """95% range for the mean of per-question differences: a bootstrap over questions."""
    rng = random.Random(SEED)
    count = len(differences)
    means = [math.fsum(rng.choices(differences, k=count)) / count for _ in range(RESAMPLES)]
    return percentile(means, 2.5) + 0.0, percentile(means, 97.5) + 0.0  # + 0.0 turns -0.0 into 0.0


def compare(rows: list[dict], approach: str = "agentic", against: str = "standard") -> dict:
    """The two approaches on the same questions, with the difference as a share of answers."""
    right: dict[str, dict[str, list[bool]]] = {}
    for row in rows:
        right.setdefault(row["case_id"], {approach: [], against: []})[row["mode"]].append(row["correct"])
    differences = [sum(r[approach]) / len(r[approach]) - sum(r[against]) / len(r[against]) for r in right.values()]
    pairs = paired_comparison([{**r, "category": ""} for r in rows], approach, against, metric="correct")
    low, high = difference_range(differences)
    return {"answers": len(rows) // 2,
            "right": {m: sum(r["correct"] for r in rows if r["mode"] == m) for m in (approach, against)},
            "difference": math.fsum(differences) / len(differences), "low": low, "high": high,
            "only_approach": pairs["wins"], "only_against": pairs["losses"], "p": pairs["sign_test_p"]}


def summary() -> list[dict]:
    """Every way of scoring the published answers, from the same two files."""
    saved, readings = json.loads(ANSWERS.read_text()), json.loads(READINGS.read_text())
    out = [{"scored_by": "keywords", "mixed_counts": None, **compare(keyword_rows(saved, readings["modes"]))}]
    return out + [{"scored_by": reading, "mixed_counts": mixed, **compare(reading_rows(readings, reading, mixed))}
                  for mixed in (False, True) for reading in READING_IDS]


def main() -> None:
    print("| Scored by | Partly right answers | Agentic | Standard | Difference (95% range), points "
          "| Only Agentic / only Standard right | Exact test |")
    print("|---|---|---|---|---|---|---|")
    for s in summary():
        partly_right = {None: "not detected", True: "count as right", False: "count as wrong"}[s["mixed_counts"]]
        print(f"| {s['scored_by']} | {partly_right} | {s['right']['agentic']}/{s['answers']} "
              f"| {s['right']['standard']}/{s['answers']} "
              f"| {100 * s['difference']:+.1f} ({100 * s['low']:+.1f} to {100 * s['high']:+.1f}) "
              f"| {len(s['only_approach'])} / {len(s['only_against'])} | {s['p']:.3f} |")


if __name__ == "__main__":
    main()
