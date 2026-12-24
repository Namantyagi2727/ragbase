"""
evals/lock.py — The rules for running a set's locked questions.

The locked questions run once per model, after everything else is final. Their
file is private until then. RUNS_FILE is a local record, ignored by git, of
which models have started or finished a locked run.
"""

from __future__ import annotations

import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from evals.dataset import EVALS, Case, LockedQuestionsError, question_set

RUNS_FILE = EVALS / "results" / "locked_runs.json"


def _git(*args: str) -> str:
    """Output of a git command. Fails instead of returning nothing, which would look like a clean tree."""
    try:
        return subprocess.run(["git", *args], cwd=EVALS, capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError) as e:
        raise LockedQuestionsError("git couldn't show whether the code has uncommitted changes.") from e


def _runs() -> list[dict]:
    return json.loads(RUNS_FILE.read_text()) if RUNS_FILE.exists() else []


def _save(runs: list[dict]) -> None:
    RUNS_FILE.parent.mkdir(parents=True, exist_ok=True)
    partial = RUNS_FILE.with_suffix(".partial")
    partial.write_text(json.dumps(runs, indent=2))
    partial.replace(RUNS_FILE)


def _find(runs: list[dict], set_name: str, model: dict) -> Optional[dict]:
    """The model's locked run on this set. The digest is what counts: one model can have several names."""
    return next((x for x in runs if x["set"] == set_name
                 and (x["digest"] == model["digest"] or x["model"] == model["name"])), None)


def check(cfg, locked_file: str | Path | None, model: dict, resume_reason: Optional[str] = None) -> list[Case]:
    """The locked questions, or LockedQuestionsError with the rule that forbids the run.

    cfg: the run's EvalConfig. model: its exact name and digest, from runner.model_identity().
    """
    def refuse(why: str):
        raise LockedQuestionsError(why)

    if cfg.label != "official":
        refuse("Locked questions only run with --label official.")
    if not cfg.fair:
        refuse("Locked questions only run under the fair conditions, so leave out --no-fair.")
    if cfg.case_ids or cfg.tags:
        refuse("Locked questions run all together, so leave out --cases and --tags.")
    cases = question_set(cfg.question_set).cases("locked", locked_file=locked_file)
    unapproved = sum(c.review_status != "approved" for c in cases)
    if unapproved:
        refuse(f"{unapproved} of the {len(cases)} locked questions have labels that aren't approved.")
    if _git("status", "--porcelain", "--untracked-files=no"):
        refuse("The code has uncommitted changes. Commit them first, so the results belong to one exact version.")
    if not model["digest"]:
        refuse(f"Ollama doesn't list the model {model['name']}, so its exact version can't be recorded. "
               "Is Ollama running?")

    out_dir = Path(cfg.out_dir).resolve()
    earlier = _find(_runs(), cfg.question_set, model)
    if earlier is None:
        if (out_dir / "records.jsonl").exists():
            refuse(f"{out_dir} already holds answers, but {RUNS_FILE.name} has no locked run for this model. "
                   "Use an empty folder.")
    elif earlier["completed"]:
        refuse(f"{earlier['model']} finished its locked run on {earlier['completed']}. Each model gets only one.")
    elif Path(earlier["out_dir"]) != out_dir:
        refuse(f"{earlier['model']} has an unfinished locked run. Resume it with --out {earlier['out_dir']}.")
    elif not (resume_reason or "").strip():
        refuse("This locked run was interrupted. Say why with --resume-reason, and it continues where it stopped.")
    return cases


def record_start(cfg, model: dict, resume_reason: Optional[str] = None) -> dict:
    runs = _runs()
    entry = _find(runs, cfg.question_set, model)
    if entry is None:
        entry = {"set": cfg.question_set, "model": model["name"], "digest": model["digest"],
                 "locked_sha256": question_set(cfg.question_set).locked_sha256(),
                 "out_dir": str(Path(cfg.out_dir).resolve()), "starts": [], "completed": None}
        runs.append(entry)
    entry["starts"].append({"at": _now(), "commit": _git("rev-parse", "HEAD"),
                            "resume_reason": resume_reason if entry["starts"] else None})
    _save(runs)
    return entry


def record_finish(cfg, model: dict) -> dict:
    runs = _runs()
    entry = _find(runs, cfg.question_set, model)
    entry["completed"] = _now()
    _save(runs)
    return entry


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")
