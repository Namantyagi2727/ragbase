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
    python -m evals run --set large --part locked --locked-file PATH --label official ... --out DIR

The second form is the final run: evals/lock.py has its rules. If it is interrupted, repeat it with
--resume-reason. Reports on it also need --locked-file. The fair test's own report takes one finished
run per model, and optionally the marks of people or models who read the answers blind (evals/blind.py):

    python -m evals blind-export --run NAME=DIR --run NAME=DIR ... --out DIR --key-dir OTHER_DIR
    python -m evals blind-differences --answers DIR/answers_to_mark.json --marks FILE --marks FILE
    python -m evals fair-report --run NAME=DIR --run NAME=DIR ... --out DIR [--key FILE --marks NAME=FILE ...
        [--settled FILE]]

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
from evals.dataset import LABEL_VERSIONS, LockedQuestionsError
from evals.metrics import SCORING_VERSIONS
from llm import LLMError


SCORING_HELP = "scoring version (default: 1.2 for the small set, 2.0 for any other)"


def _csv(value: str) -> list[str]:
    return [v.strip() for v in value.split(",") if v.strip()] if value else []


def _pairs(specs: list[str]) -> list[tuple[str, str]]:
    """NAME=PATH arguments. A path may contain "="."""
    if any("=" not in spec for spec in specs):
        raise ValueError("expected NAME=PATH")
    return [tuple(spec.split("=", 1)) for spec in specs]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m evals")
    sub = ap.add_subparsers(dest="cmd", required=True)

    run = sub.add_parser("run", help="run benchmark cases")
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

    fair = sub.add_parser("fair-report", help="the agent against a single search, over one run per model")
    exp = sub.add_parser("blind-export", help="answers for a reader who can't tell who wrote them, and the key")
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

    dif = sub.add_parser("blind-differences", help="the answers that two readers marked differently, for a person")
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


def _dispatch(args: argparse.Namespace) -> int:
    if args.cmd == "run":
        from evals import lock, runner
        from evals.meter import PromptTooLongError
        from retriever import RerankingError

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
            runner.run(cfg, locked_file=args.locked_file, resume_reason=args.resume_reason)
        except (LLMError, PromptTooLongError, RerankingError, ValueError) as e:
            print(f"The run stopped: {e}", file=sys.stderr)
            return 3
        from evals import report

        report.build(Path(args.out), labels=args.labels, scoring=args.scoring,
                     locked_file=args.locked_file)
        print(f"Report: {Path(args.out) / 'report.md'}")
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
        except ValueError as e:
            print(f"No report: {e}", file=sys.stderr)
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
