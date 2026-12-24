"""
evals/blind.py — Answers for a reader who can't tell who wrote them, and the reader's marks.

    python -m evals blind-export --run NAME=DIR ... --out DIR

writes two files. answers_to_mark.json goes to the reader: every different answer once, in random
order, with its question, the reference answer and the evidence. key.json says who wrote each one
and stays away from the reader. A marks file, one per reader, gives every answer one mark:

    {"A001": "right", "A002": {"mark": "wrong", "why": "The limit is 8, not 15."}, ...}

"mixed" means partly right: the right answer is there, but it is contradicted, incomplete or mixed with
something false. The report counts these both ways.
"""

from __future__ import annotations

import hashlib
import json
import random
import re
from pathlib import Path

from citations import CITE_RE
from evals.dataset import Case

MARKS = ("right", "mixed", "wrong")
SEED = 20261223
_CITATION_RE = re.compile(rf"\s*{CITE_RE.pattern}")


def text_to_read(answer: str) -> str:
    """The answer without what gives its approach away: citation numbers and the agent's notes (">" lines)."""
    lines = [line for line in answer.splitlines() if not line.lstrip().startswith(">")]
    return _CITATION_RE.sub("", "\n".join(lines)).strip()


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def _needs_a_mark(row: dict, modes: list[str]) -> bool:
    """Failed answers count as wrong without reading, and "does_not_fit" has no answer at all."""
    return row["mode"] in modes and not row.get("error") and row.get("status") != "does_not_fit"


def export(rows: dict[str, list[dict]], cases: dict[str, Case], modes: list[str], out_dir: Path) -> int:
    """Write the two files for the scored rows of each run. Returns the number of answers to mark."""
    written_by: dict[tuple[str, str], list[dict]] = {}
    for run, run_rows in rows.items():
        for row in run_rows:
            if _needs_a_mark(row, modes):
                written_by.setdefault((row["case_id"], text_to_read(row["answer"])), []).append(
                    {"run": run, "mode": row["mode"], "case_id": row["case_id"], "repeat": row["repeat"]})
    order = sorted(written_by)                   # so the shuffle doesn't depend on the order of the runs
    random.Random(SEED).shuffle(order)
    answers, key = [], {}
    for n, (case_id, text) in enumerate(order, start=1):
        case, answer_id = cases[case_id], f"A{n:03d}"
        answers.append({"id": answer_id, "question": case.question, "reference_answer": case.reference_answer,
                        "evidence": [e.model_dump() for f in case.expected_facts for e in f.evidence], "answer": text})
        key[answer_id] = {"answer_sha256": _sha(text), "written_by": written_by[case_id, text]}
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "answers_to_mark.json").write_text(json.dumps(answers, indent=1, ensure_ascii=False) + "\n")
    (out_dir / "key.json").write_text(json.dumps({"modes": modes, "answers": key}, indent=1) + "\n")
    return len(answers)


def load_marks(path: Path, key: dict) -> dict[str, str]:
    """{answer ID: mark}. Every answer in the key needs exactly one known mark."""
    raw = json.loads(Path(path).read_text())
    marks = {i: m["mark"] if isinstance(m, dict) else m for i, m in raw.items()}
    problems = [f"{len(ids)} {what} ({', '.join(sorted(ids)[:5])})" for what, ids in (
        ("answers have no mark", key["answers"].keys() - marks.keys()),
        ("marks are for unknown answers", marks.keys() - key["answers"].keys()),
        (f"marks aren't one of {', '.join(MARKS)}", {i for i, m in marks.items() if m not in MARKS})) if ids]
    if problems:
        raise ValueError(f"{path}: {'; '.join(problems)}")
    return marks


def apply_marks(rows: dict[str, list[dict]], key: dict, marks: dict[str, str], mixed_counts: bool) -> dict:
    """{(run, mode, case, repeat): right?} for every answer of the approaches that were read."""
    ids = {(w["run"], w["mode"], w["case_id"], w["repeat"]): i for i, a in key["answers"].items() for w in a["written_by"]}
    right = {"right", "mixed"} if mixed_counts else {"right"}
    out = {}
    for run, run_rows in rows.items():
        for row in run_rows:
            who = (run, row["mode"], row["case_id"], row["repeat"])
            if _needs_a_mark(row, key["modes"]):
                if who not in ids or key["answers"][ids[who]]["answer_sha256"] != _sha(text_to_read(row["answer"])):
                    raise ValueError(f"the key doesn't match the answers of {run}. Were they marked from another run?")
                out[who] = marks[ids[who]] in right
            elif row["mode"] in key["modes"] and row.get("error"):
                out[who] = False
    return out
