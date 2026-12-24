"""
evals/blind.py — Answers for a reader who can't tell who wrote them, and the reader's marks.

    python -m evals blind-export --run NAME=DIR ... --out DIR --key-dir OTHER_DIR

writes two files. answers_to_mark.json goes to the reader: every different answer once, in random
order, with its question, the reference answer and the evidence. key.json says who wrote each one
and goes to another folder, away from the reader. A marks file, one per reader, gives every answer
one mark:

    {"A001-5f0c2b7e": {"mark": "right", "why": "Both limits are given."},
     "A002-91d3aa04": {"mark": "wrong", "why": "The limit is 8, not 15."}, ...}

"mixed" means partly right: the right answer is there, but it is contradicted, incomplete or mixed with
something false. The report counts these both ways. The second half of an ID comes from the answer
itself, so marks can't be used for other answers by mistake. The reasons ("why") may be left out, as
in {"A001-5f0c2b7e": "right"}, but without them a second reader who agrees on everything looks like a
copy of the first, and a copy is refused.

    python -m evals blind-differences --answers answers_to_mark.json --marks FILE --marks FILE

writes the answers that two readers marked differently to answers_to_settle.json, next to the first
file and in the same format. A person marks those, and fair-report takes that file as --settled.
"""

from __future__ import annotations

import hashlib
import json
import random
import os
import re
import subprocess
from pathlib import Path
from typing import Iterable

from answer_rules import _AGENT_NOTE_RE       # the notes that the scorer leaves out too
from citations import CITE_RE
from evals.dataset import Case

MARKS = ("right", "mixed", "wrong")
SEED = 20261223
_CITATION_RE = re.compile(rf"\s*{CITE_RE.pattern}")
# Words that a single search has no reason to use, because nobody checks or helps it.
_TELLS_RE = re.compile(r"\b(?:researchers?\b|(?:the|a) checker\b|(?:earlier|previous|first) (?:answer|draft|response)\b|"
                       r"(?:corrected|revised|rewritten|updated) (?:answer|version|response)\b|correction:|apolog|feedback\b|"
                       r"fixed the problem|sub-?questions?\b)", re.I)


def text_to_read(answer: str) -> str:
    """The answer without what gives its approach away: citation numbers and the agent's own notes."""
    lines = [line for line in answer.splitlines() if not _AGENT_NOTE_RE.match(line)]
    return _CITATION_RE.sub("", "\n".join(lines)).strip()


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def needs_a_mark(row: dict, modes: list[str]) -> bool:
    """Failed answers count as wrong without reading, and "does_not_fit" has no answer at all."""
    return row["mode"] in modes and not row.get("error") and row.get("status") != "does_not_fit"


class PrivateFolderError(ValueError):
    """Something with locked questions would be written where git could pick it up."""


def check_private(folder: Path) -> None:
    """Refuse a folder where git would pick up the locked questions. Outside a repository, any folder will do."""
    folder = Path(folder).resolve()
    existing = next(p for p in (folder, *folder.parents) if p.is_dir())
    git = subprocess.run(["git", "check-ignore", "-q", str(folder / "answers.json")], cwd=existing, capture_output=True,
                         text=True, env={**os.environ, "LC_ALL": "C"})
    if git.returncode != 0 and "not a git repository" not in git.stderr:
        raise PrivateFolderError(f"what is written there can show locked questions, and git doesn't ignore {folder}. Use another "
                                 "folder, such as one in evals/results")


def check_output(meta: dict, *folders: Path) -> None:
    """The same for whatever is made from a run, if it is a locked one."""
    if meta["config"].get("part") == "locked":
        for folder in folders:
            check_private(folder)


def export(rows: dict[str, list[dict]], cases: dict[str, Case], modes: list[str], out_dir: Path, key_dir: Path) -> int:
    """Write the two files for the scored rows of each run. Returns the number of answers to mark.

    The key also lists the answers whose own words may show who wrote them. They aren't changed, because
    the readers must see what was written, but whoever exports them should look before passing them on.
    """
    out, key_folder = Path(out_dir).resolve(), Path(key_dir).resolve()
    if out == key_folder or out in key_folder.parents or key_folder in out.parents:
        raise ValueError("the key says who wrote what, so its folder and the reader's can't be the same or inside "
                         "each other")
    written_by: dict[tuple[str, str], list[dict]] = {}
    for run, run_rows in rows.items():
        for row in run_rows:
            if needs_a_mark(row, modes):
                written_by.setdefault((row["case_id"], text_to_read(row["answer"])), []).append(
                    {"run": run, "mode": row["mode"], "case_id": row["case_id"], "repeat": row["repeat"]})
    order = sorted(written_by)                   # so the shuffle doesn't depend on the order of the runs
    random.Random(SEED).shuffle(order)
    answers, key = [], {}
    for n, (case_id, text) in enumerate(order, start=1):
        case, answer_id = cases[case_id], f"A{n:03d}-{_sha(f'{case_id} {text}')[:8]}"
        answers.append({"id": answer_id, "question": case.question, "reference_answer": case.reference_answer,
                        "evidence": [e.model_dump() for f in case.expected_facts for e in f.evidence], "answer": text})
        key[answer_id] = {"answer_sha256": _sha(text), "written_by": written_by[case_id, text]}
    out.mkdir(parents=True, exist_ok=True)
    key_folder.mkdir(parents=True, exist_ok=True)
    _write_answers(out / "answers_to_mark.json", answers)
    (key_folder / "key.json").write_text(json.dumps(
        {"modes": modes, "may_show_its_writer": [a["id"] for a in answers if _TELLS_RE.search(a["answer"])],
         "answers": key}, indent=1) + "\n")
    return len(answers)


def _write_answers(path: Path, answers: list[dict]) -> None:
    path.write_text(json.dumps(answers, indent=1, ensure_ascii=False) + "\n")


def _read_marks(path: Path) -> dict:
    def once(pairs: list[tuple]) -> dict:
        names = [name for name, _ in pairs]
        if (twice := sorted({n for n in names if names.count(n) > 1})):
            raise ValueError(f"{path}: {', '.join(twice[:5])} is marked twice")
        return dict(pairs)

    if not Path(path).is_file():
        raise ValueError(f"there is no file {path}")
    try:
        raw = json.loads(Path(path).read_text(), object_pairs_hook=once)
    except (json.JSONDecodeError, UnicodeDecodeError) as e:
        raise ValueError(f"{path} isn't valid JSON: {e}") from None
    if not isinstance(raw, dict):
        raise ValueError(f'{path} needs one object like {{"A001-5f0c2b7e": "right", ...}}, not a list')
    return raw


def two_readings(first: Path, second: Path, names: str = "these files") -> None:
    """Refuse one reading that is passed twice, also as a copy with other spacing or another order."""
    if _read_marks(first) == _read_marks(second):
        raise ValueError(f"{names} are the same reading: {first} and {second} say exactly the same. Two readers differ at "
                         'least in their reasons, so let each one write a "why".')


def load_marks(path: Path, ids: Iterable[str]) -> dict[str, str]:
    """{answer ID: mark}. Each of these answers needs exactly one known mark."""
    ids, raw = set(ids), _read_marks(path)
    if (empty := sorted(i for i, m in raw.items() if isinstance(m, dict) and "mark" not in m)):
        raise ValueError(f'{path}: {", ".join(empty[:5])} has no mark. Write {{"mark": "right", "why": "..."}}')
    marks = {i: m["mark"] if isinstance(m, dict) else m for i, m in raw.items()}
    problems = [f"{len(ids)} {what} ({', '.join(sorted(ids)[:5])})" for what, ids in (
        ("answers have no mark", ids - marks.keys()),
        ("marks are for unknown answers", marks.keys() - ids),
        (f"marks aren't one of {', '.join(MARKS)}", {i for i, m in marks.items() if str(m) not in MARKS})) if ids]
    if problems:
        raise ValueError(f"{path}: {'; '.join(problems)}")
    return marks


def differences(first: dict[str, str], second: dict[str, str]) -> list[str]:
    """The answers that two readers marked differently."""
    return sorted(i for i, mark in first.items() if second[i] != mark)


def export_differences(answers_file: Path, marks_files: list) -> tuple[Path, int, int]:
    """Write those answers as the readers saw them, without the marks. Returns the file, their number and the total."""
    if len(marks_files) != 2:
        raise ValueError("this compares exactly two marks files")
    if any("=" in str(path) and not Path(path).exists() for path in marks_files):
        raise ValueError("blind-differences takes the two marks files without a name: --marks FILE --marks FILE")
    check_private(Path(answers_file).parent)     # it doesn't say whether its questions are locked ones
    two_readings(*marks_files)
    answers = json.loads(Path(answers_file).read_text())
    differ = differences(*(load_marks(path, (a["id"] for a in answers)) for path in marks_files))
    path = Path(answers_file).with_name("answers_to_settle.json")
    _write_answers(path, [a for a in answers if a["id"] in differ])
    return path, len(differ), len(answers)


def apply_marks(rows: dict[str, list[dict]], key: dict, marks: dict[str, str], mixed_counts: bool) -> dict:
    """{(run, mode, case, repeat): right?} for every answer of the approaches that were read."""
    ids = {(w["run"], w["mode"], w["case_id"], w["repeat"]): i for i, a in key["answers"].items() for w in a["written_by"]}
    right = {"right", "mixed"} if mixed_counts else {"right"}
    out = {}
    for run, run_rows in rows.items():
        for row in run_rows:
            who = (run, row["mode"], row["case_id"], row["repeat"])
            if needs_a_mark(row, key["modes"]):
                if who not in ids or key["answers"][ids[who]]["answer_sha256"] != _sha(text_to_read(row["answer"])):
                    raise ValueError(f"the key doesn't match the answers of {run}. Were they marked from another run?")
                out[who] = marks[ids[who]] in right
            elif row["mode"] in key["modes"] and row.get("error"):
                out[who] = False
    return out
