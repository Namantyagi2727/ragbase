"""
RAGBase evaluation command line.

    python -m evals run --out evals/results/dev1 --modes standard,agentic --repeats 1 --tags ci_subset
    python -m evals report evals/results/dev1 [--out DIR --labels 1.1 --original-from BASELINE_DIR]
    python -m evals verifier --out evals/results/verifier.json
    python -m evals tabular --out evals/results/tabular.json
    python -m evals judge evals/results/dev1 --max-items 10 [--estimate] [--rubric 2 --out DIR]
    python -m evals judge-calibrate --out evals/results/judge_calibration.json

Another question set (evals/sets/<name>/) runs under fair conditions, with limits you can set:

    python -m evals run --set large --modes standard,agentic,team,everything --repeats 3 --model NAME \\
        --passages 12 --num-ctx 12288 --answer-tokens 1024 --timeout 600 --out evals/results/large-dev

The final run has its own rules (evals/lock.py), and its reports need --locked-file. In order, with
the whole commands in the help of each (python -m evals COMMAND --help):

    locked-block        the block for the set's manifest, before anything runs
    run                 once per model
    blind-export        the answers for two readers, and the key (evals/blind.py)
    blind-differences   the answers that the two readers marked differently, for a person
    fair-report         the result, over one finished run per model

Official runs (--label official) are refused unless every selected case has
review_status "approved".
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import config
from evals.blind import PrivateFolderError
from evals.dataset import LABEL_VERSIONS, LockedQuestionsError, question_set
from evals.metrics import SCORING_VERSIONS
from llm import LLMError


MODES_HELP = "standard,agentic,team,everything,no_documents"
LOCKED_RUN_HELP = f"""The final run on locked questions, once for each model:

    python -m evals run --set nist --part locked --locked-file PATH --label official \\
        --modes {MODES_HELP} --repeats 1 \\
        --model NAME --out evals/results/locked-NAME

The approaches, the repeats and every setting have to match "locked" in the set's MANIFEST.json (see
locked-block). The folder has to be one that git ignores.

Before the first model, turn off Ollama's automatic updates, and keep a copy of every model
(ollama cp NAME NAME-locked) and of evals/results/locked_runs.json after each start.

If it stops: every saved answer stays, and an answer that is saved is never asked again. Use the same
command with --resume-reason "what happened". What it can say, and the way forward:

  the model server failed, took too long,   Check or restart Ollama, then the same command. An answer that
  or doesn't answer a neutral prompt        keeps failing on a server that works is saved as an error or a
                                            timeout, after two or three starts.
  a fault in this program or its search     The same command. The same rule, and the report shows it as ours.
  search doesn't work                       Free memory or restart the Mac, then the same command.
  different questions in a row              Look for the cause. If it can't be removed, add --accept-failures.
  another run is using ...                  Wait for it, or end it. A crash frees the folder by itself.
  no --resume-reason                        Add it.
  uncommitted changes, another commit       git stash, then git switch --detach COMMIT, with the commit it names.
                                            That also brings back the manifest, the documents and the settings.
  other settings, modes or repeats          Leave out what you added to the command.
  another Ollama version                    Install the version it names (ollama.com/download, older ones on GitHub).
  another digest, model not listed          ollama cp NAME-locked NAME brings back the exact model.
  the locked file is missing or changed     Bring back the file with that checksum. Nothing else is accepted.
  unfinished, resume with --out ...         Use that folder. If it was moved, move it back.
  holds answers, but no locked run          Bring back your copy of evals/results/locked_runs.json.
  the index has other settings, is broken   Delete only the folder "index" in the run's folder. It is built again. If
  or wasn't built in full                   search then finds other passages, the run goes on and the report says so.
  git doesn't ignore the folder             Use the commit of the first start, or bring back .gitignore.
  a model that can't be downloaded          The search models are cached: set HF_HUB_OFFLINE=1.
  no space left                             Free some. A half-written last line is removed at the next start.

Once all answers are saved, only the reports can stop. They change nothing, so they can be repeated."""
REPORT_STOPS_HELP = """If it stops, nothing is lost, and it can be repeated. The way forward:

  isn't finished                            Finish that run (see: python -m evals run --help).
  the locked file is missing or changed     Bring back the file with that checksum.
  git doesn't ignore the folder             Write to a folder in evals/results.
  the key doesn't match, or is lost         Run blind-export again with the same names. The IDs stay the same.
  the readings leave out answers            Export without --modes, and have the missing answers read.
  a mark is missing, unknown or twice       Correct the marks file.
  the same reading                          Let each reader write reasons ("why").
  more than one commit, version or digest   The lock doesn't let this happen to locked runs."""
MARKS_HELP = """A marks file is one JSON object, with one mark for every answer in answers_to_mark.json:

    {"A001-5f0c2b7e": {"mark": "right", "why": "Both limits are given."},
     "A002-91d3aa04": {"mark": "wrong", "why": "The limit is 8, not 15."}}

The marks are "right", "mixed" (partly right) and "wrong". "why" may be left out, but two files that say
exactly the same are refused as one reading passed twice."""
SCORING_HELP = "scoring version (default: 1.2 for the small set, 2.0 for any other)"


def _csv(value: str) -> list[str]:
    return [v.strip() for v in value.split(",") if v.strip()] if value else []


def _pairs(specs: list[str]) -> list[tuple[str, str]]:
    """NAME=PATH arguments. A path may contain "="."""
    if any("=" not in spec for spec in specs):
        raise ValueError(f"expected NAME=PATH, not {next(spec for spec in specs if '=' not in spec)}")
    return [tuple(spec.split("=", 1)) for spec in specs]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m evals")
    sub = ap.add_subparsers(dest="cmd", required=True)
    plain = argparse.RawDescriptionHelpFormatter

    run = sub.add_parser("run", help="run benchmark cases", epilog=LOCKED_RUN_HELP, formatter_class=plain)
    run.add_argument("--out", required=True)
    run.add_argument("--modes", default="standard,agentic", help="any of original,standard,agentic,team,everything,no_documents")
    run.add_argument("--repeats", type=int, default=3)
    run.add_argument("--tags", default="")
    run.add_argument("--cases", default="")
    run.add_argument("--label", default="development", choices=["development", "official"])
    run.add_argument("--temperature", type=float, default=None, help="override generation temperature (e.g. 0 for debugging)")
    run.add_argument("--seed", type=int, default=1000, help="base seed; repeat i uses seed+i")
    run.add_argument("--no-rerank", action="store_true")
    run.add_argument("--set", default="small", help="question set: small, or a folder in evals/sets")
    run.add_argument("--part", default="dev", choices=["dev", "locked"])
    run.add_argument("--locked-file", default=None, help="the private file with the locked questions")
    run.add_argument("--resume-reason", default=None, help="why an interrupted locked run is being continued")
    run.add_argument("--accept-failures", action="store_true",
                     help="save answers that keep failing as errors, even for many questions in a row (see below)")
    run.add_argument("--fair", action=argparse.BooleanOptionalAction, default=None,
                     help="equal limits, approaches in turn, one warm-up (default for every set except small)")
    run.add_argument("--passages", type=int, default=None,
                     help="passages the single search and the agent may each read")
    run.add_argument("--candidate-pool", type=int, default=None)
    run.add_argument("--chunk-size", type=int, default=None)
    run.add_argument("--chunk-overlap", type=int, default=None)
    run.add_argument("--title-lines", action=argparse.BooleanOptionalAction, default=None,
                     help="start every passage with its document's title (fair runs do)")
    run.add_argument("--search-device", default=None, help="where the search models run, e.g. cpu (fair runs use the cpu)")
    run.add_argument("--num-ctx", type=int, default=None, help="context window, the same for every approach")
    run.add_argument("--answer-tokens", type=int, default=None, help="longest reply to any model call")
    run.add_argument("--timeout", type=float, default=None, help="seconds for one model call, and for a whole agent run")
    run.add_argument("--think", action=argparse.BooleanOptionalAction, default=None,
                     help="turn a model's thinking on or off (fair runs turn it off)")
    run.add_argument("--model", default=config.OLLAMA_MODEL)
    run.add_argument("--labels", default="1.0", choices=LABEL_VERSIONS,
                     help="label version for the report written after the run")
    run.add_argument("--scoring", default=None, choices=SCORING_VERSIONS,
                     help=SCORING_HELP)

    rep = sub.add_parser("report", help="score a run and write report.md / summary.csv")
    rep.add_argument("run_dir")
    rep.add_argument("--out", default=None, help="write the report here instead of into run_dir")
    rep.add_argument("--labels", default="1.0", choices=LABEL_VERSIONS,
                     help="label version to score against (1.0 = as approved)")
    rep.add_argument("--include-proposed", action="store_true", help="also apply proposed, unapproved label revisions")
    rep.add_argument("--original-from", default=None, help="take original-mode records from this earlier run")
    rep.add_argument("--scoring", default=None, choices=SCORING_VERSIONS,
                     help=SCORING_HELP)

    rep.add_argument("--locked-file", default=None, help="the locked questions, for a report on a locked run")

    ver = sub.add_parser("verifier", help="verifier challenge set")
    ver.add_argument("--out", required=True)
    ver.add_argument("--model", default=config.OLLAMA_MODEL)
    ver.add_argument("--repeats", type=int, default=1)

    tab = sub.add_parser("tabular", help="tabular regression suite (with security checks)")
    tab.add_argument("--out", required=True)
    tab.add_argument("--model", default=config.OLLAMA_MODEL)

    jud = sub.add_parser("judge", help="optional LLM judge over a run")
    jud.add_argument("run_dir")
    jud.add_argument("--model", default="gemma3:12b")
    jud.add_argument("--max-items", type=int, default=10, help="0 = all")
    jud.add_argument("--judgments", type=int, default=1)
    jud.add_argument("--modes", default="standard,agentic")
    jud.add_argument("--cases", default="")
    jud.add_argument("--estimate", action="store_true", help="time 3 items and project the full workload")
    jud.add_argument("--rubric", default="3", choices=["1", "2", "3"], help="1 = initial benchmark rubric")
    jud.add_argument("--labels", default="1.0")
    jud.add_argument("--out", default=None, help="write judge outputs here instead of into run_dir")

    cmp_ = sub.add_parser("compare", help="compare runs under one scoring version")
    cmp_.add_argument("--run", action="append", required=True, help="name=run_dir, in order; repeatable")
    cmp_.add_argument("--out", required=True)
    cmp_.add_argument("--labels", default="1.3", choices=LABEL_VERSIONS)
    cmp_.add_argument("--scoring", default=None, choices=SCORING_VERSIONS, help=SCORING_HELP)

    cmp_.add_argument("--locked-file", default=None, help="the locked questions, to compare locked runs")

    block = sub.add_parser("locked-block", help="the manifest's block for a set's locked questions", formatter_class=plain,
                           epilog="Prints the block and changes nothing. Put it into the set's MANIFEST.json, next to \"files\", and "
                                  "commit it.\nRun this again whenever the file with the locked questions changes, also when labels are "
                                  "approved.\nEvery setting is the default of a fair run. Only what is given here differs, for "
                                  "example\n--num-ctx for a set that needs a larger window.")
    block.add_argument("--set", required=True)
    block.add_argument("--locked-file", required=True, help="the private file with the locked questions")
    block.add_argument("--modes", default=MODES_HELP, help=f"the approaches, in order (default: {MODES_HELP})")
    block.add_argument("--num-ctx", type=int, default=None, help="another context window than a fair run's default")
    block.add_argument("--models", type=int, default=3, help="how many models will run (default: 3)")

    fair = sub.add_parser("fair-report", help="the agent against a single search, over one run per model", formatter_class=plain,
                          epilog="    python -m evals fair-report --run NAME=DIR --run NAME=DIR --run NAME=DIR --locked-file PATH \\\n"
                                 "        --out DIR --key KEY_DIR/key.json --marks NAME=FILE --marks NAME=FILE [--settled FILE]\n\n"
                                 "--run and --marks take NAME=..., --key and --settled don't. The NAMEs of the runs have to be those "
                                 "from\nblind-export.\n\n" + MARKS_HELP + "\n\n" + REPORT_STOPS_HELP)
    exp = sub.add_parser("blind-export", help="answers for a reader who can't tell who wrote them, and the key",
                         formatter_class=plain,
                         epilog="    python -m evals blind-export --run NAME=DIR --run NAME=DIR --run NAME=DIR --locked-file PATH \\\n"
                                "        --out DIR --key-dir OTHER_DIR\n\nGive the readers answers_to_mark.json and nothing else. "
                                + MARKS_HELP)
    for cmd in (fair, exp):
        cmd.add_argument("--run", action="append", required=True, help="name=run_dir, one per model; repeatable")
        cmd.add_argument("--out", required=True)
        cmd.add_argument("--labels", default="1.0", choices=LABEL_VERSIONS)
        cmd.add_argument("--locked-file", default=None, help="the locked questions, for locked runs")
    fair.add_argument("--key", default=None, help="key.json from blind-export")
    fair.add_argument("--marks", action="append", default=[], help="name=marks.json, one per reader; repeatable")
    fair.add_argument("--settled", default=None, help="a person's marks for the answers from blind-differences")
    exp.add_argument("--key-dir", required=True, help="folder for the key, which the reader must not see")
    exp.add_argument("--modes", default="", help="whose answers to read (default: every approach, which the report needs)")

    dif = sub.add_parser("blind-differences", help="the answers that two readers marked differently, for a person",
                         formatter_class=plain,
                         epilog="    python -m evals blind-differences --answers DIR/answers_to_mark.json --marks FILE --marks FILE\n\n"
                                "The marks files come without a name here. The answers go to answers_to_settle.json in the same "
                                "folder. A person\nmarks them in a file of the same form, for fair-report --settled.\n\n" + MARKS_HELP)
    dif.add_argument("--answers", required=True, help="answers_to_mark.json from blind-export")
    dif.add_argument("--marks", action="append", required=True, help="a marks file; give two")

    cal = sub.add_parser("judge-calibrate", help="judge known-correct and known-incorrect answers")
    cal.add_argument("--out", required=True)
    cal.add_argument("--model", default="gemma3:12b")
    cal.add_argument("--rubric", default="3", choices=["1", "2", "3"])

    args = ap.parse_args(argv)
    logging.disable(logging.WARNING)
    try:
        return _dispatch(args)
    except LockedQuestionsError as e:
        print(f"Refusing the locked questions: {e}", file=sys.stderr)
        return 2
    except PrivateFolderError as e:
        print(f"Stopped: {e}", file=sys.stderr)
        return 3


def _dispatch(args: argparse.Namespace) -> int:
    if args.cmd == "run":
        from evals import lock, runner
        from evals.meter import PromptTooLongError

        limits = {"top_k": args.passages, "max_evidence": args.passages} if args.passages else {}
        cfg = runner.EvalConfig(out_dir=args.out, modes=_csv(args.modes), repeats=args.repeats,
                                tags=_csv(args.tags), case_ids=_csv(args.cases), label=args.label,
                                temperature=args.temperature, base_seed=args.seed,
                                reranking=False if args.no_rerank else None, generator_model=args.model,
                                question_set=args.set, part=args.part, fair=args.fair,
                                candidate_pool=args.candidate_pool, chunk_size=args.chunk_size,
                                chunk_overlap=args.chunk_overlap, title_lines=args.title_lines,
                                search_device=args.search_device, num_ctx=args.num_ctx,
                                answer_tokens=args.answer_tokens, call_timeout_s=args.timeout,
                                agent_timeout_s=args.timeout, think=args.think, **limits)
        try:
            if args.part == "locked":
                selected = lock.check(cfg, args.locked_file, runner.environment(cfg), args.resume_reason)
            else:
                selected = runner.select_cases(cfg)
            unapproved = [c.id for c in selected if c.review_status != "approved"]
            if args.label == "official" and unapproved:
                print(f"Refusing an official run: {len(unapproved)} selected case(s) are not approved "
                      f"(e.g. {', '.join(unapproved[:5])}).", file=sys.stderr)
                return 2
            problem = runner.preflight(cfg)
            if problem:
                print(f"Cannot start the run: {problem}", file=sys.stderr)
                return 3
            runner.run(cfg, locked_file=args.locked_file, resume_reason=args.resume_reason,
                       accept_failures=args.accept_failures)
        except (LLMError, PromptTooLongError, runner.RunStopped, ValueError) as e:
            print(f"The run stopped: {e}", file=sys.stderr)
            return 3
        from evals import report

        report.build(Path(args.out), labels=args.labels, scoring=args.scoring,
                     locked_file=args.locked_file)
        print(f"Report: {Path(args.out) / 'report.md'}")
        return 0

    if args.cmd == "locked-block":
        from evals import lock, runner

        try:
            cfg = runner.EvalConfig(out_dir="", question_set=args.set, modes=_csv(args.modes), repeats=1, num_ctx=args.num_ctx,
                                    fair=True)
            if (problem := runner.config_problem(cfg)):
                raise ValueError(problem)
            block, cases = lock.locked_block(cfg, args.locked_file, args.models)
            corpus_dir = question_set(args.set).corpus_dir
        except ValueError as e:
            print(f"No block: {e}", file=sys.stderr)
            return 3
        print(json.dumps({"locked": block}, indent=2))
        waiting = sum(c.review_status != "approved" for c in cases)
        print(f"{len(cases)} questions, {waiting} of them with labels that aren't approved yet. This goes into "
              f"{corpus_dir / 'MANIFEST.json'}", file=sys.stderr)
        return 0

    if args.cmd == "report":
        from evals import report

        out_dir = Path(args.out) if args.out else Path(args.run_dir)

        report.build(Path(args.run_dir), out_dir, labels=args.labels, include_proposed=args.include_proposed,
                     original_from=Path(args.original_from) if args.original_from else None,
                     scoring=args.scoring, locked_file=args.locked_file)
        print(f"Report: {out_dir / 'report.md'}")
        return 0

    if args.cmd == "compare":
        from evals import compare

        runs = [(spec.split("=", 1)[0], Path(spec.split("=", 1)[1])) for spec in args.run]
        compare.build(runs, Path(args.out), args.labels, args.scoring,
                      locked_file=args.locked_file)
        print(f"Comparison: {Path(args.out) / 'comparison.md'}")
        return 0

    if args.cmd in ("fair-report", "blind-export", "blind-differences"):
        from evals import blind, fair_report

        try:
            if args.cmd == "blind-differences":
                path, differ, count = blind.export_differences(args.answers, args.marks)
                print(f"The two readers differ on {differ} of {count} answers: {path}")
                return 0
            out_dir = Path(args.out)
            if args.cmd == "blind-export":
                key_dir = Path(args.key_dir)
                count = fair_report.export_blind(_pairs(args.run), out_dir, key_dir, _csv(args.modes), args.labels,
                                                 args.locked_file)
                print(f"{count} answers to mark: {out_dir / 'answers_to_mark.json'}\n"
                      f"Keep this away from the reader: {key_dir / 'key.json'}")
                if (tells := json.loads((key_dir / "key.json").read_text())["may_show_its_writer"]):
                    print(f"{len(tells)} answer{'s' if len(tells) > 1 else ''} may show who wrote it. Look before passing them "
                          f"on: {', '.join(tells)}")
            else:
                out = fair_report.build(_pairs(args.run), out_dir, args.labels, args.locked_file, args.key,
                                        _pairs(args.marks), args.settled)
                print(f"Conclusion: {out['conclusion']}\nReport: {out_dir / 'fair_report.md'}")
        except (ValueError, OSError) as e:
            print(f"Stopped: {e}", file=sys.stderr)
            return 3
        return 0

    from llm.ollama import OllamaChatModel

    if args.cmd == "verifier":
        from evals import verifier_eval
        from evals.dataset import load_verifier_cases

        out = verifier_eval.run(load_verifier_cases(), OllamaChatModel(model=args.model), args.repeats)
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(out, indent=2))
        print(json.dumps(out["summary"], indent=2))
        return 0

    if args.cmd == "tabular":
        from evals import tabular_eval
        from evals.dataset import load_tabular_cases

        model = OllamaChatModel(model=args.model)
        results = [tabular_eval.run_case(c, model).to_dict() for c in load_tabular_cases()]
        summary = {"passed": sum(r["passed"] for r in results), "total": len(results),
                   "security_violations": sum(bool(r["security_violations"]) for r in results)}
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps({"model": args.model, "summary": summary, "results": results}, indent=2))
        print(json.dumps(summary, indent=2))
        return 0

    if args.cmd == "judge":
        from evals import judge

        out = judge.run(Path(args.run_dir), OllamaChatModel(model=args.model, timeout_s=600), args.max_items,
                        args.judgments, tuple(_csv(args.modes)), tuple(_csv(args.cases)), estimate_only=args.estimate,
                        rubric=args.rubric, labels=args.labels, out_dir=Path(args.out) if args.out else None)
        print(json.dumps({k: v for k, v in out.items() if k != "disagreements"}, indent=2))
        return 0

    if args.cmd == "judge-calibrate":
        from evals import judge

        out = judge.calibrate(OllamaChatModel(model=args.model, timeout_s=600), rubric=args.rubric)
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(out, indent=2))
        print(json.dumps({k: v for k, v in out.items() if k != "results"}, indent=2))
        return 0
    return 1


if __name__ == "__main__":
    sys.exit(main())
