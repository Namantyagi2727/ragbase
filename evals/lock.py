"""
evals/lock.py — The rules for running a set's locked questions.

The locked questions run once per model, after everything else is final. Their
file is private until then. The set's manifest says which approaches run, how
often, and with which settings. Every model also uses the versions of the first one.
RUNS_FILE is a local record, ignored by git, of which models have started or
finished a locked run.

A locked run can't be repeated, so everything that can stop one has a way forward
that needs no code change. `python -m evals run --help` lists them all. A new
refusal or exception after the first saved answer belongs in that list.
"""

from __future__ import annotations

import fcntl
import hashlib
import json
import subprocess
from contextlib import ExitStack, contextmanager
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

from evals.blind import check_private
from evals.dataset import (
    EVALS,
    Case,
    LockedQuestionsError,
    corpus_manifest,
    parse_locked,
    question_set,
)

RUNS_FILE = EVALS / "results" / "locked_runs.json"


def _git(*args: str) -> str:
    """Output of a git command. Fails instead of returning nothing, which would look like a clean tree."""
    try:
        return subprocess.run(["git", *args], cwd=EVALS, capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError) as e:
        raise LockedQuestionsError("git couldn't show whether the code has uncommitted changes.") from e


def _runs() -> list[dict]:
    return json.loads(RUNS_FILE.read_text()) if RUNS_FILE.exists() else []


def save_json(path: Path, data: Any) -> None:
    """Replace a file in one step, so that a crash leaves the old one or the new one."""
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(".partial")
    partial.write_text(json.dumps(data, indent=2))
    partial.replace(path)


@contextmanager
def only_one(*paths: Path):
    """Hold these lock files, or raise ValueError if another process has one. A crash releases them."""
    with ExitStack() as stack:
        for path in paths:
            path.parent.mkdir(parents=True, exist_ok=True)
            file = stack.enter_context(open(path, "a"))
            try:
                fcntl.flock(file, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                raise ValueError(f"Another run is using {path}. Wait for it to finish.") from None
        yield


def new_start(env: dict, resume_reason: Optional[str] = None, accept_failures: bool = False) -> dict:
    """One start of a run and the versions it uses. env: from runner.environment()."""
    return {"at": now(), "commit": env["git_commit"], "digest": env["model"]["digest"],
            "ollama_version": env["ollama_version"], "resume_reason": resume_reason, "accept_failures": accept_failures}


# What describes one run, not how its answers are made. The manifest has "modes" and "repeats" of their own.
_NOT_SETTINGS = {"out_dir", "generator_model", "modes", "repeats", "case_ids", "tags", "label", "part", "question_set",
                 "original_ref"}


def locked_settings(cfg) -> dict:
    """Every setting that can change an answer. They have to be the same for every model."""
    return {k: v for k, v in json.loads(json.dumps(asdict(cfg))).items() if k not in _NOT_SETTINGS}


def locked_block(cfg, locked_file: str | Path, models: int) -> tuple[dict, list[Case]]:
    """The manifest's block for locked questions that run with cfg, and the questions."""
    if not Path(locked_file).is_file():
        raise LockedQuestionsError(f"There is no locked question file at {locked_file}.")
    data = Path(locked_file).read_bytes()
    return {"sha256": hashlib.sha256(data).hexdigest(), "repeats": cfg.repeats, "modes": cfg.modes, "models": models,
            "settings": locked_settings(cfg)}, parse_locked(data)


def _find(runs: list[dict], set_name: str, model: dict) -> Optional[dict]:
    """The model's locked run on this set. The digest is what counts: one model can have several names."""
    return next((x for x in runs if x["set"] == set_name
                 and (x["digest"] == model["digest"] or x["model"] == model["name"])), None)


def check(cfg, locked_file: str | Path | None, env: dict, resume_reason: Optional[str] = None) -> list[Case]:
    """The locked questions, or LockedQuestionsError with the rule that forbids the run.

    cfg: the run's EvalConfig. env: the versions in use, from runner.environment().
    """
    model = env["model"]

    def refuse(why: str):
        raise LockedQuestionsError(why)

    if cfg.label != "official":
        refuse("Locked questions only run with --label official.")
    if not cfg.fair:
        refuse("Locked questions only run under the fair conditions, so leave out --no-fair.")
    if cfg.case_ids or cfg.tags:
        refuse("Locked questions run all together, so leave out --cases and --tags.")
    questions = question_set(cfg.question_set)
    cases = questions.cases("locked", locked_file=locked_file)
    required = corpus_manifest(questions.corpus_dir)["locked"]
    for name in ("modes", "repeats"):
        if name not in required:
            refuse(f"The set's manifest doesn't say which {name} its locked questions need.")
        if getattr(cfg, name) != required[name]:
            refuse(f"The set's manifest asks for {name} {required[name]}, not {getattr(cfg, name)}.")
    if "settings" not in required:
        refuse("The set's manifest doesn't say which settings its locked questions need. "
               "`python -m evals locked-block` prints the whole block.")
    wanted, used = required["settings"], locked_settings(cfg)
    differ = [name for name in sorted({*wanted, *used})
              if name not in wanted or name not in used or wanted[name] != used[name]]
    if differ:
        refuse("These settings aren't what the set's manifest asks for: " + ", ".join(
            f"{name} (manifest: {wanted.get(name, 'missing')}, this run: {used.get(name, 'missing')})" for name in differ))
    try:
        check_private(Path(cfg.out_dir))
    except ValueError as e:
        refuse(f"{e}")
    unapproved = sum(c.review_status != "approved" for c in cases)
    if unapproved:
        refuse(f"{unapproved} of the {len(cases)} locked questions have labels that aren't approved.")
    if _git("status", "--porcelain", "--untracked-files=no"):
        refuse("The code has uncommitted changes. Commit them first, so the results belong to one exact version.")
    if not model["digest"]:
        refuse(f"Ollama doesn't list the model {model['name']}, so its exact version can't be recorded. "
               "Is Ollama running?")
    if not env["ollama_version"]:
        refuse("Ollama doesn't say which version it is, so it can't be recorded.")

    out_dir = Path(cfg.out_dir).resolve()
    runs = _runs()
    earlier = _find(runs, cfg.question_set, model)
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

    first = earlier or next((x for x in runs if x["set"] == cfg.question_set), None)
    if first:
        then = {**first["settings"], **first["starts"][0], "locked_sha256": first["locked_sha256"]}
        now = {**locked_settings(cfg), **new_start(env), "locked_sha256": questions.locked_sha256()}
        ignore = {"at", "resume_reason", "accept_failures"} | (set() if earlier else {"digest"})
        changed = [name for name in now if name not in ignore and now[name] != then.get(name)]
        if changed:
            refuse(f"The first locked run on this set ({first['model']}) started with other settings or versions "
                   f"({', '.join(f'{name}: {then.get(name)}' for name in changed)}). Use the same ones.")
    return cases


def record_start(cfg, env: dict, resume_reason: Optional[str] = None, accept_failures: bool = False) -> dict:
    runs, model = _runs(), env["model"]
    entry = _find(runs, cfg.question_set, model)
    if entry is None:
        entry = {"set": cfg.question_set, "model": model["name"], "digest": model["digest"],
                 "locked_sha256": question_set(cfg.question_set).locked_sha256(),
                 "out_dir": str(Path(cfg.out_dir).resolve()), "settings": locked_settings(cfg), "starts": [],
                 "completed": None}
        runs.append(entry)
    entry["starts"].append(new_start(env, resume_reason if entry["starts"] else None, accept_failures))
    save_json(RUNS_FILE, runs)
    return entry


def record_finish(cfg, env: dict) -> dict:
    runs = _runs()
    entry = _find(runs, cfg.question_set, env["model"])
    entry["completed"] = now()
    save_json(RUNS_FILE, runs)
    return entry


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")
