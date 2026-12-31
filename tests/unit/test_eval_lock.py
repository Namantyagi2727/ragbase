"""The rules that keep the locked questions locked."""

import json
import logging
import subprocess
from pathlib import Path

import httpx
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
    assert [s["resume_reason"] for s in entry["starts"]] == [None] and entry["starts"][0]["commit"]
    assert entry["starts"][0]["digest"] == "d" * 64 and entry["starts"][0]["ollama_version"] == "test"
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


def test_refused_unless_the_manifest_says_which_approaches_and_how_often(locked_file, tmp_path):
    assert "modes" in _refusal(tmp_path, locked_file, modes=["standard", "agentic"])
    assert "repeats" in _refusal(tmp_path, locked_file, repeats=3)
    manifest = tmp_path / "sets/large/corpus/MANIFEST.json"
    data = json.loads(manifest.read_text())
    del data["locked"]["repeats"]
    manifest.write_text(json.dumps(data))
    assert "manifest doesn't say" in _refusal(tmp_path, locked_file) and not lock.RUNS_FILE.exists()


def test_the_manifest_can_ask_for_the_team(locked_file, tmp_path):
    modes = ["standard", "agentic", "team"]
    h.write_locked(tmp_path / "sets/large", locked_file, h.LOCKED, modes=modes)
    assert "modes" in _refusal(tmp_path, locked_file)
    cfg = _config(tmp_path, modes=modes)
    h.run(cfg, locked_file=locked_file)
    assert {r["mode"] for r in h.records(cfg)} == set(modes)


@pytest.mark.parametrize("field,value", [
    ("max_revisions", 0), ("temperature", 0.9), ("base_seed", 7), ("think", True), ("sampling", {"top_k": 1}),
    ("call_timeout_s", 60.0), ("agent_timeout_s", 60.0), ("reranking", True), ("title_lines", False), ("search_device", "mps"),
    ("num_ctx", 16384), ("answer_tokens", 800), ("chunk_size", 800), ("candidate_pool", 20), ("top_k", 10)])
def test_the_first_model_is_already_held_to_the_manifests_settings(locked_file, tmp_path, field, value):
    limits = {"max_evidence": value} if field == "top_k" else {}
    message = _refusal(tmp_path, locked_file, **{field: value}, **limits)
    assert field in message and "manifest" in message and not lock.RUNS_FILE.exists()


def test_refused_when_the_manifest_leaves_out_a_setting(locked_file, tmp_path):
    manifest = tmp_path / "sets/large/corpus/MANIFEST.json"
    whole = json.loads(manifest.read_text())
    assert {"max_revisions", "temperature", "base_seed", "think", "sampling", "reranking", "title_lines", "search_device",
            "embed_model", "rerank_model"} <= set(whole["locked"]["settings"])
    assert whole["locked"]["settings"]["temperature"] is not None                     # never "the app's own"
    for change in ({"think"}, set(whole["locked"]["settings"])):
        data = json.loads(json.dumps(whole))
        for name in change:
            del data["locked"]["settings"][name]
        manifest.write_text(json.dumps(data))
        assert "think" in _refusal(tmp_path, locked_file)
    del data["locked"]["settings"]
    manifest.write_text(json.dumps(data))
    assert "locked-block" in _refusal(tmp_path, locked_file)


def test_the_command_prints_a_block_that_the_run_accepts(locked_file, tmp_path, capsys):
    manifest = tmp_path / "sets/large/corpus/MANIFEST.json"
    data = json.loads(manifest.read_text())
    before = manifest.read_text()
    args = ["locked-block", "--set", "large", "--locked-file", str(locked_file)]
    assert cli([*args, "--num-ctx", "24576", "--modes", "standard,agentic"]) == 0
    printed = capsys.readouterr()
    assert manifest.read_text() == before and h.SECRET not in printed.out + printed.err and "3 questions" in printed.err
    block = json.loads(printed.out)["locked"]
    assert block["sha256"] == data["locked"]["sha256"] and block["models"] == 3 and block["repeats"] == 1
    fair = runner.EvalConfig(out_dir="x", question_set="large")
    assert block["settings"] == lock.locked_settings(fair) | {"num_ctx": 24576}
    manifest.write_text(json.dumps(data | {"locked": block}))
    model = runner.EvalConfig(out_dir=str(tmp_path / "run"), question_set="large", part="locked", label="official", repeats=1,
                              modes=["standard", "agentic"], generator_model="tiny", num_ctx=24576)
    assert lock.check(model, locked_file, runner.environment(model))
    h.write_locked(tmp_path / "sets/large", locked_file, [{"question": h.SECRET}])
    assert cli(args) == 2 and h.SECRET not in capsys.readouterr().err


def _repository(tmp_path):
    """tmp_path becomes a repository that ignores only "ignored/"."""
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
    (tmp_path / ".gitignore").write_text("ignored/\nlocked_runs*\n")


def test_locked_runs_and_everything_made_from_them_stay_where_git_ignores_them(locked_file, tmp_path, capsys):
    _repository(tmp_path)
    assert "git doesn't ignore" in _refusal(tmp_path, locked_file)
    cfg = _config(tmp_path, out_dir=str(tmp_path / "ignored/run"))
    h.run(cfg, locked_file=locked_file)
    run, private = Path(cfg.out_dir), ["--locked-file", str(locked_file)]
    for args in (["report", str(run)], ["compare", "--labels", "1.0", "--run", f"a={run}"], ["fair-report", "--run", f"a={run}"]):
        assert cli([*args, "--out", str(tmp_path / "open"), *private]) == 3, args
        assert "git doesn't ignore" in capsys.readouterr().err and not (tmp_path / "open").exists()
        assert cli([*args, "--out", str(tmp_path / "ignored/out"), *private]) == 0, args
    assert cli(["blind-export", "--run", f"a={run}", "--out", str(tmp_path / "ignored/b"), "--key-dir", str(tmp_path / "open"),
                *private]) == 3
    assert cli(["blind-export", "--run", f"a={run}", "--out", str(tmp_path / "ignored/b"), "--key-dir", str(tmp_path / "ignored/k"),
                *private]) == 0
    listed = subprocess.run(["git", "ls-files", "--others", "--exclude-standard"], cwd=tmp_path, capture_output=True, text=True)
    seen = {name for name in listed.stdout.splitlines() if h.SECRET in (tmp_path / name).read_text(errors="ignore")}
    assert seen == {locked_file.name}                                      # git sees none of what the commands wrote
    answers = tmp_path / "ignored/b/answers_to_mark.json"                  # a copy in the open is noticed too
    (tmp_path / "copy").mkdir()
    (tmp_path / "copy/answers_to_mark.json").write_text(answers.read_text())
    assert cli(["blind-differences", "--answers", str(tmp_path / "copy/answers_to_mark.json"), "--marks", "x", "--marks", "y"]) == 3
    assert "git doesn't ignore" in capsys.readouterr().err


def test_refused_with_duplicate_ids(locked_file, tmp_path):
    h.write_locked(tmp_path / "sets/large", locked_file, [*h.LOCKED, h.LOCKED[0]])
    assert "same ID" in _refusal(tmp_path, locked_file)


def _model(monkeypatch, name="tiny", digest="d" * 64, commit="one", version="test"):
    """What the machine looks like at the next start."""
    monkeypatch.setattr(runner, "_installed_models", lambda timeout=3: [{"name": f"{name}:latest", "digest": digest}])
    monkeypatch.setattr(runner, "_git", lambda *a: commit if a[0] == "rev-parse" else "")
    monkeypatch.setattr(runner.httpx, "get", lambda *a, **k: httpx.Response(200, json={"version": version}))


def test_the_next_model_must_run_under_the_same_conditions_as_the_first(locked_file, tmp_path, monkeypatch):
    _model(monkeypatch)
    h.run(_config(tmp_path), locked_file=locked_file)
    second = {"generator_model": "big", "out_dir": str(tmp_path / "big")}
    for field, machine, fields in (("answer_tokens", {}, {"answer_tokens": 800}), ("title_lines", {}, {"title_lines": False}),
                                   ("search_device", {}, {"search_device": "mps"}), ("chunk_size", {}, {"chunk_size": 800}),
                                   ("commit", {"commit": "two"}, {}),
                                   ("ollama_version", {"version": "0.2"}, {})):
        _model(monkeypatch, "big", "e" * 64, **machine)
        assert field in _refusal(tmp_path, locked_file, **second, **fields)
    assert len(json.loads(lock.RUNS_FILE.read_text())) == 1
    _model(monkeypatch, "big", "e" * 64)
    h.run(_config(tmp_path, **second), locked_file=locked_file)


# --- one run at a time ------------------------------------------------------

@pytest.mark.parametrize("part", ["dev", "locked"])
def test_two_copies_cannot_write_to_one_run(locked_file, tmp_path, part):
    cfg = _config(tmp_path) if part == "locked" else h.config_for(tmp_path)
    refused = []

    class Second(h.Server):
        def complete(self, *args, **kwargs):
            if len(self.prompts) == 1:
                with pytest.raises(ValueError, match="Another run is using") as e:
                    h.run(cfg, locked_file=locked_file, resume_reason="looked dead")
                refused.append(e)
            return super().complete(*args, **kwargs)

    h.run(cfg, Second(), locked_file=locked_file)
    recs = h.records(cfg)
    assert refused and len(recs) == len({(r["mode"], r["case_id"]) for r in recs})
    h.run(h.config_for(tmp_path), locked_file=locked_file) if part == "dev" else None    # the folder is free again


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
    assert json.loads((tmp_path / "run/config.json").read_text())["starts"] == entry["starts"]


def test_an_interrupted_run_cannot_start_over_elsewhere_or_with_other_settings(locked_file, tmp_path):
    cfg = _interrupt(tmp_path, locked_file)
    assert f"--out {tmp_path / 'run'}" in _refusal(tmp_path, locked_file, "again", out_dir=str(tmp_path / "new"))
    for change in ({"num_ctx": 16384}, {"modes": ["standard"]}, {"repeats": 2}):
        assert next(iter(change)) in _refusal(tmp_path, locked_file, "again", **change)
    lock.RUNS_FILE.unlink()
    assert "already holds answers" in _refusal(tmp_path, locked_file)
    assert h.records(cfg)


@pytest.mark.parametrize("field,change", [("commit", {"commit": "two"}), ("ollama_version", {"version": "0.2"}),
                                          ("digest", {"digest": "e" * 64}), ("locked_sha256", {})])
def test_an_interrupted_run_only_resumes_on_exactly_the_same_versions(locked_file, tmp_path, monkeypatch, field, change):
    _model(monkeypatch)
    cfg = _interrupt(tmp_path, locked_file)
    _model(monkeypatch, **change)
    if field == "locked_sha256":
        h.write_locked(tmp_path / "sets/large", locked_file, [h.case(f"L{i}", f"Another one {i}?") for i in range(1, 4)])
    saved = h.records(cfg)
    assert field in _refusal(tmp_path, locked_file, "crash") and h.records(cfg) == saved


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


@pytest.mark.parametrize("part", ["dev", "locked"])
@pytest.mark.parametrize("updates", [{"f1": {"keywords": "zanzibar"}}, {"zanzibar": {}}, "zanzibar"])
def test_a_broken_revision_is_refused_without_quoting_it(locked_file, tmp_path, part, updates):
    (tmp_path / "sets/large/label_revisions.jsonl").write_text(json.dumps(
        {"version": "1.0", "case_id": "L1", "kind": "keywords", "review_status": "approved", "rationale": "zanzibar",
         "fact_updates": updates}) + "\n")
    if part == "dev" and updates != "zanzibar":
        return dataset.question_set("large").cases()                       # only a line that can't be read concerns both
    with pytest.raises((LockedQuestionsError, ValueError), match="label revision") as e:
        dataset.question_set("large").cases(part, locked_file=locked_file)
    assert "zanzibar" not in str(e.value) and e.value.__suppress_context__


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
