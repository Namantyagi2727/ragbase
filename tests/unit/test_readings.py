"""The two readings of the published answers cover every answer and give the published figures."""

import json
from pathlib import Path

from evals import readings as rd

ROOT = Path(__file__).resolve().parents[2]


def _load(path):
    return json.loads(path.read_text())


def test_each_reading_marks_every_answer_once():
    saved, readings = _load(rd.ANSWERS), _load(rd.READINGS)
    expected = sorted((a["case_id"], a["mode"], a["repeat"]) for a in saved["answers"] if a["mode"] in readings["modes"])
    runs = sorted((a["case_id"], r["mode"], r["repeat"]) for a in readings["answers"] for r in a["runs"])
    assert runs == expected and len(runs) == 252
    assert {a[r]["mark"] for a in readings["answers"] for r in rd.READING_IDS} == {"right", "mixed", "wrong"}


def test_a_shared_mark_only_covers_identical_answers():
    text = {(a["case_id"], a["mode"], a["repeat"]): "\n".join(
        x for x in a["answer"].split("\n") if not x.strip().startswith(">")).strip() for a in _load(rd.ANSWERS)["answers"]}
    for a in _load(rd.READINGS)["answers"]:
        assert len({text[a["case_id"], r["mode"], r["repeat"]] for r in a["runs"]}) == 1


def test_published_figures(monkeypatch):
    monkeypatch.setattr(rd, "RESAMPLES", 2_000)
    got = [(s["scored_by"], s["mixed_counts"], s["right"]["agentic"], s["right"]["standard"],
            len(s["only_approach"]), len(s["only_against"]), s["p"]) for s in rd.summary()]
    assert got == [("keywords", None, 99, 104, 1, 2, 1.0),
                   ("reading_1", False, 89, 107, 0, 8, 0.0078), ("reading_2", False, 91, 108, 0, 7, 0.0156),
                   ("reading_1", True, 99, 113, 1, 5, 0.2188), ("reading_2", True, 105, 116, 1, 5, 0.2188)]



def test_the_tables_in_the_docs_match_the_published_files():
    names = {"keywords": "Keyword check", "reading_1": "First reading", "reading_2": "Second reading"}
    partly_right = {None: "not detected", True: "count as right", False: "count as wrong"}
    rows = [f"| {names[s['scored_by']]} | {partly_right[s['mixed_counts']]} "
            f"| {s['right']['agentic']}/{s['answers']} | {s['right']['standard']}/{s['answers']} "
            f"| {100 * s['difference']:+.1f} ({100 * s['low']:+.1f} to {100 * s['high']:+.1f}) "
            f"| {len(s['only_approach'])} / {len(s['only_against'])} | {s['p']:.3f} |" for s in rd.summary()]
    for doc in ("README.md", "docs/EVALUATION.md"):
        assert "\n".join(rows) in (ROOT / doc).read_text(), doc


def test_the_category_table_matches_the_published_files():
    saved, readings = _load(rd.ANSWERS), _load(rd.READINGS)
    category = {a["case_id"]: a["category"] for a in saved["answers"]}
    text = (ROOT / "docs/EVALUATION.md").read_text()

    def right(rows, name, mode):
        return sum(r["correct"] for r in rows if r["mode"] == mode and category[r["case_id"]] == name)

    for name in set(category.values()):
        cells = []
        for mode in ("standard", "agentic"):
            cells.append(str(right(rd.keyword_rows(saved, readings["modes"]), name, mode)))
            cells += [f"{right(rd.reading_rows(readings, r, False), name, mode)} "
                      f"({right(rd.reading_rows(readings, r, True), name, mode)})" for r in rd.READING_IDS]
        label = {"two_step": "Two-step", "multi_document": "Multi-document"}.get(name, name.replace("_", " ").capitalize())
        answers = 3 * list(category.values()).count(name)
        assert f"| {label} ({answers}) | {' | '.join(cells)} |" in text, name


def test_the_eight_wrong_answers_the_keyword_check_passed():
    passed = {(a["case_id"], a["mode"], a["repeat"]): a["correct"] for a in _load(rd.ANSWERS)["answers"]}
    for reading in rd.READING_IDS:
        wrong = sorted((a["case_id"], r["mode"]) for a in _load(rd.READINGS)["answers"] for r in a["runs"]
                       if a[reading]["mark"] == "wrong" and passed[a["case_id"], r["mode"], r["repeat"]])
        assert wrong == [("C04", "agentic")] * 3 + [("FP03", "agentic")] * 2 + [("V03", "agentic")] * 3


def test_the_command_prints_every_scoring(monkeypatch, capsys):
    monkeypatch.setattr(rd, "RESAMPLES", 2_000)
    rd.main()
    lines = capsys.readouterr().out.splitlines()
    assert len(lines) == 2 + 5
    assert lines[2].startswith("| keywords | not detected | 99/126 | 104/126 |")
    assert lines[3].startswith("| reading_1 | count as wrong | 89/126 | 107/126 |")
