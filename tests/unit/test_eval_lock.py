"""The rules that keep the locked questions locked."""

import json
import logging

import pytest

from evals import dataset, lock, report, runner
from evals.__main__ import main as cli
from evals.dataset import LockedQuestionsError
from llm.base import LLMUnavailableError
from tests.unit import eval_helpers as h


@pytest.fixture
def locked_file(tmp_path, monkeypatch):
    yield h.make_set(tmp_path, monkeypatch)
    logging.disable(logging.NOTSET)                  # the command line turns warnings off


def _config(tmp_path, **fields):
    return h.config_for(tmp_path, **{"part": "locked", "label": "official", **fields})


def _refusal(tmp_path, locked_file, resume_reason=None, **fields):
    server = h.Server()
    with pytest.raises(LockedQuestionsError) as e:
        h.run(_config(tmp_path, **fields), server, locked_file=locked_file, resume_reason=resume_reason)
    assert not server.prompts and h.SECRET not in str(e.value)
    return str(e.value)


def test_a_locked_run_that_follows_the_rules_goes_ahead_and_is_recorded(locked_file, tmp_path):
    cfg = _config(tmp_path)
    h.run(cfg, locked_file=locked_file)
    assert {r["case_id"] for r in h.records(cfg)} == {"L1", "L2", "L3"}
    entry, = json.loads(lock.RUNS_FILE.read_text())
    assert entry["model"] == "tiny:latest" and entry["digest"] == "d" * 64 and entry["completed"]
    assert [s["resume_reason"] for s in entry["starts"]] == [None] and entry["starts"][0]["commit"] == "abc1234"
    meta = json.loads((tmp_path / "run/config.json").read_text())
    assert meta["locked"]["sha256"] == dataset.question_set("large").locked_sha256()


# --- one test per rule ------------------------------------------------------

def test_refused_without_the_official_label(locked_file, tmp_path):
    assert "--label official" in _refusal(tmp_path, locked_file, label="development")


def test_refused_when_a_label_is_not_approved(locked_file, tmp_path):
    h.write_locked(tmp_path / "sets/large", locked_file, [*h.LOCKED, h.case("L9", h.SECRET, review_status="proposed")])
    assert "1 of the 4 locked questions have labels that aren't approved" in _refusal(tmp_path, locked_file)


def test_refused_when_the_file_was_changed(locked_file, tmp_path):
    locked_file.write_text(locked_file.read_text() + "\n")
    assert "doesn't match the checksum" in _refusal(tmp_path, locked_file)


def test_refused_with_uncommitted_changes(locked_file, tmp_path, monkeypatch):
    monkeypatch.setattr(lock, "_git", lambda *a: " M agent/nodes.py")
    assert "uncommitted changes" in _refusal(tmp_path, locked_file)


def test_refused_when_git_cannot_answer(locked_file, tmp_path, monkeypatch):
    monkeypatch.undo()
    monkeypatch.setattr(lock, "EVALS", tmp_path)                           # not a git repository
    with pytest.raises(LockedQuestionsError, match="git couldn't show"):
        lock._git("status", "--porcelain", "--untracked-files=no")


def test_refused_a_second_time_for_the_same_model_under_any_name(locked_file, tmp_path, monkeypatch):
    h.run(_config(tmp_path), locked_file=locked_file)
    other = str(tmp_path / "other")
    assert "gets only one" in _refusal(tmp_path, locked_file)
    assert "gets only one" in _refusal(tmp_path, locked_file, out_dir=other)
    monkeypatch.setattr(runner, "_installed_models", lambda timeout=3: [{"name": "alias:latest", "digest": "d" * 64}])
    assert "gets only one" in _refusal(tmp_path, locked_file, out_dir=other, generator_model="alias")
    monkeypatch.setattr(runner, "_installed_models", lambda timeout=3: [{"name": "big:latest", "digest": "e" * 64}])
    h.run(_config(tmp_path, out_dir=other, generator_model="big"), locked_file=locked_file)


def test_refused_when_the_exact_model_is_unknown(locked_file, tmp_path, monkeypatch):
    monkeypatch.setattr(runner, "_installed_models", h.no_network)
    assert "exact version can't be recorded" in _refusal(tmp_path, locked_file)


def test_refused_without_the_file_or_with_only_some_questions(locked_file, tmp_path):
    assert "--locked-file" in _refusal(tmp_path, None)
    assert "no locked question file" in _refusal(tmp_path, tmp_path / "missing.jsonl")
    assert "all together" in _refusal(tmp_path, locked_file, case_ids=["L1"])
    assert "fair conditions" in _refusal(tmp_path, locked_file, fair=False)
    assert "no locked questions" in _refusal(tmp_path, locked_file, question_set="small", fair=True)


# --- resuming ---------------------------------------------------------------

def _interrupt(tmp_path, locked_file):
    cfg = _config(tmp_path)
    with pytest.raises(LLMUnavailableError):
        h.run(cfg, h.Server(fail_at=7, error=LLMUnavailableError("down")), locked_file=locked_file)
    return cfg


def test_an_interrupted_run_resumes_with_a_reason_and_repeats_no_answer(locked_file, tmp_path):
    cfg = _interrupt(tmp_path, locked_file)
    saved = h.records(cfg)
    assert saved and "--resume-reason" in _refusal(tmp_path, locked_file)
    h.run(cfg, locked_file=locked_file, resume_reason="the server crashed")
    recs = h.records(cfg)
    assert recs[:len(saved)] == saved and len(recs) == len({(r["mode"], r["case_id"]) for r in recs}) == 9
    entry, = json.loads(lock.RUNS_FILE.read_text())
    assert [s["resume_reason"] for s in entry["starts"]] == [None, "the server crashed"] and entry["completed"]
    assert json.loads((tmp_path / "run/config.json").read_text())["locked"]["starts"] == entry["starts"]


def test_an_interrupted_run_cannot_start_over_elsewhere_or_with_other_settings(locked_file, tmp_path):
    cfg = _interrupt(tmp_path, locked_file)
    assert f"--out {tmp_path / 'run'}" in _refusal(tmp_path, locked_file, "again", out_dir=str(tmp_path / "new"))
    for change in ({"num_ctx": 16384}, {"modes": ["standard"]}, {"repeats": 2}):
        with pytest.raises(ValueError, match=next(iter(change))):
            h.run(_config(tmp_path, **change), locked_file=locked_file, resume_reason="again")
    lock.RUNS_FILE.unlink()
    assert "already holds answers" in _refusal(tmp_path, locked_file)
    assert h.records(cfg)


def test_a_problem_before_the_first_question_does_not_use_up_the_run(locked_file, tmp_path):
    with pytest.raises(LLMUnavailableError):                               # the warm-up fails
        h.run(_config(tmp_path), h.Server(fail_at=1, error=LLMUnavailableError("down")), locked_file=locked_file)
    assert not lock.RUNS_FILE.exists()
    h.run(_config(tmp_path), locked_file=locked_file)


# --- nothing shows the questions --------------------------------------------

def test_listing_and_loading_never_return_locked_questions(locked_file, tmp_path):
    large = dataset.question_set("large")
    assert not any(c.id.startswith("L") for c in large.cases())
    assert not any(c.id.startswith("L") for c in runner.select_cases(_config(tmp_path)))
    with pytest.raises(LockedQuestionsError):
        large.cases("locked")


def test_a_broken_file_is_refused_without_quoting_it(locked_file, tmp_path):
    h.write_locked(tmp_path / "sets/large", locked_file, [{"question": h.SECRET}])
    with pytest.raises(LockedQuestionsError) as e:
        dataset.question_set("large").cases("locked", locked_file=locked_file)
    assert h.SECRET not in str(e.value) and e.value.__suppress_context__


def test_a_locked_run_and_its_report_never_print_or_save_a_question(locked_file, tmp_path, capsys):
    lines = []
    h.run(_config(tmp_path), locked_file=locked_file, progress=lines.append)
    with pytest.raises(LockedQuestionsError):
        report.build(tmp_path / "run")
    assert cli(["report", str(tmp_path / "run")]) == 2
    assert "Give the path of their file with --locked-file" in capsys.readouterr().err
    assert cli(["report", str(tmp_path / "run"), "--locked-file", str(locked_file)]) == 0
    saved = [p.read_text() for p in (tmp_path / "run").iterdir() if p.suffix in (".json", ".jsonl", ".md", ".csv")]
    assert len(saved) >= 6 and not any("zanzibar" in text for text in (*saved, *lines, capsys.readouterr().out))


def test_the_command_line_prints_the_refusal(locked_file, tmp_path, capsys):
    code = cli(["run", "--set", "large", "--part", "locked", "--model", "tiny", "--out", str(tmp_path / "x"),
                "--locked-file", str(locked_file)])
    assert code == 2 and "Refusing the locked questions: Locked questions only run with" in capsys.readouterr().err
