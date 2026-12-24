"""The two readings of the published answers cover every answer and give the published figures."""

import json

from evals import readings as rd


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
                   ("reading_1", True, 99, 113, 1, 5, 0.2188), ("reading_2", True, 105, 116, 1, 5, 0.2188),
                   ("reading_1", False, 89, 107, 0, 8, 0.0078), ("reading_2", False, 91, 108, 0, 7, 0.0156)]

