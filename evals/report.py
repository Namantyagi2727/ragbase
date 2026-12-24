"""
evals/report.py — Score run records and write summary.csv, scored_rows.jsonl and report.md.

    python -m evals report <run_dir>
"""

from __future__ import annotations

import csv
import json
from collections import Counter
from pathlib import Path

from citations import _NON_EVIDENCE_RE, is_abstention
from evals import metrics as m
from evals.blind import check_output
from evals.dataset import Case, question_set
from evals.verifier_eval import summarize_unique

MODES = ["original", "standard", "agentic", "team", "everything", "no_documents"]
# no_documents is never compared: it only shows what the model knew already.
COMPARISONS = [("agentic", "standard"), ("standard", "original"), ("agentic", "everything"),
               ("everything", "standard"), ("team", "standard"), ("team", "agentic")]
# Reported only for runs that recorded them (every run since December 2026).
MEASURES = [("answer_line_missing_rate", "Answer line missing"), ("answer_line_too_long_rate", "Answer line too long"),
            ("score_unclear_rate", "Score to check by hand"), ("does_not_fit", "Doesn't fit the window (not scored)"), ("prompt_may_be_cut", "Prompt may have been cut"),
            ("hit_answer_limit", "Reply stopped at the answer limit"), ("thinking_found", "Thinking found"),
            ("over_app_time_limit", "Took longer than the app allows"), ("search_p50_s", "Searching p50 (s)"),
            ("model_p50_s", "Model p50 (s)"), ("first_read_p50_s", "First read of the documents p50 (s)"),
            ("reread_p50_s", "Reading them again p50 (s)")]


def _fixed_retrieval(run_dir: Path) -> dict:
    fixed = {}
    for line in (run_dir / "fixed_retrieval.jsonl").read_text().splitlines():
        entry = json.loads(line)
        fixed[entry["case_id"]] = [{"source": src, "text": txt} for src, txt in zip(entry["sources"], entry["texts"], strict=True)]
    return fixed


def run_cases(meta: dict, labels: str = "1.0", include_proposed: bool = False,
              locked_file: str | Path | None = None) -> dict[str, Case]:
    """The cases a run was made from, by ID. A locked run needs the path of its question file."""
    cfg = meta["config"]
    cases = question_set(cfg.get("question_set", "small")).cases(
        cfg.get("part", "dev"), labels=labels, include_proposed=include_proposed, locked_file=locked_file)
    return {c.id: c for c in cases}


def load_rows(run_dir: Path, labels: str = "1.0", include_proposed: bool = False,
              original_from: Path | None = None, scoring: str | None = None,
              locked_file: str | Path | None = None) -> tuple[dict, list[dict]]:
    """Score a run's records. Reads only; nothing in run_dir is modified.

    original_from: take the original-mode records from another run (e.g. the
    pre-fix baseline, when the original code and its conditions are unchanged).
    scoring: None means the version that belongs to the run's question set.
    A "does_not_fit" record is neither right nor wrong, so all its scores are None.
    """
    meta = json.loads((run_dir / "config.json").read_text())
    cases = run_cases(meta, labels, include_proposed, locked_file)
    scoring = scoring or m.default_scoring(meta["config"].get("question_set", "small"))
    k = meta["config"]["top_k"]
    sources = [(run_dir, lambda rec: original_from is None or rec["mode"] != "original")]
    if original_from is not None:
        sources.append((Path(original_from), lambda rec: rec["mode"] == "original"))
    rows = []
    for src_dir, keep in sources:
        fixed = _fixed_retrieval(src_dir)
        shared: dict[str, list] = {}             # evidence files, read once
        for line in (src_dir / "records.jsonl").read_text().splitlines():
            rec = json.loads(line)
            if not keep(rec):
                continue
            if meta["config"].get("fair") and "calls" in rec:
                rec["llm_calls"] = len(rec["calls"])     # an approach's own count can leave out failed calls
            case = cases[rec["case_id"]]
            if rec["mode"] == "original":
                rec["abstained"] = is_abstention(rec.get("answer") or "")
                rec["free_form_references"] = len(_NON_EVIDENCE_RE.findall(rec.get("answer") or ""))
            if (name := rec.get("evidence_file")):
                if name not in shared:
                    shared[name] = [json.loads(e) for e in (src_dir / name).read_text().splitlines()]
                rec["evidence"] = shared[name]
            scores = m.score_record(case, rec, fixed.get(case.id, []), k, scoring=scoring)
            if rec.get("status") == "does_not_fit":
                scores = dict.fromkeys(scores)
            elif rec["mode"] in ("everything", "no_documents"):      # they retrieve nothing
                scores.update({key: None for key in scores if key.startswith("mode_") or key == "pool_recall"})
            rows.append({**rec, **scores, "answerable": case.answerable, "required": case.required})
    meta = {**meta, "scoring": {"labels": labels, "include_proposed_revisions": include_proposed,
                                "scoring_version": scoring,
                                "original_from": str(original_from) if original_from else None}}
    return meta, rows


def _fmt(v) -> str:
    if v is None:
        return "—"
    if isinstance(v, float):
        return f"{v:.2f}"
    return str(v)


def _measures(rows: list[dict], unfit: int) -> dict:
    """What the runner measured about these answers; empty for runs saved before it did."""
    if not unfit and not any("calls" in r for r in rows):
        return {}

    def median(values) -> float | None:
        return m.percentile([v for v in values if v is not None], 50)

    reread = [r for r in rows if r.get("reread")]
    return {
        "does_not_fit": unfit,
        "prompt_may_be_cut": sum(bool(r.get("prompt_may_be_cut")) for r in rows),
        "hit_answer_limit": sum(any(c.get("stop_reason") == "length" for c in r.get("calls", [])) for r in rows),
        "thinking_found": sum(bool(r.get("thinking_found")) for r in rows),
        "over_app_time_limit": sum(bool(r.get("over_app_time_limit")) for r in rows),
        "search_p50_s": median(r.get("search_s") for r in rows),
        "model_p50_s": median(r.get("model_s") for r in rows),
        "first_read_p50_s": median(r["calls"][0].get("prompt_s") for r in reread),
        "reread_p50_s": median(r["reread"].get("prompt_s") for r in reread),
    }


def build(run_dir: Path, out_dir: Path | None = None, labels: str = "1.0", include_proposed: bool = False,
          original_from: Path | None = None, scoring: str | None = None,
          locked_file: str | Path | None = None) -> dict:
    """Score run_dir and write the report to out_dir (default: run_dir itself)."""
    meta, rows = load_rows(run_dir, labels, include_proposed, original_from, scoring, locked_file)
    out_dir = Path(out_dir) if out_dir else run_dir
    check_output(meta, out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    modes = [mo for mo in MODES if any(r["mode"] == mo for r in rows)]
    unfit = [r for r in rows if r.get("status") == "does_not_fit"]
    by_mode = {mo: [r for r in rows if r["mode"] == mo and r.get("status") != "does_not_fit"] for mo in modes}
    summary = {mo: {**m.aggregate(rs), "repeat_spread": m.repeat_spread(rs),
                    **_measures(rs, sum(r["mode"] == mo for r in unfit))} for mo, rs in by_mode.items()}
    categories = sorted({r["category"] for r in rows})
    by_cat = {c: {mo: m.aggregate([r for r in by_mode[mo] if r["category"] == c])["keyword_correct"] for mo in modes}
              for c in categories}
    comparisons = {}
    for a, b in COMPARISONS:
        if not by_mode.get(a) or not by_mode.get(b):
            continue
        comparisons[f"{a}_vs_{b}"] = m.paired_comparison(rows, a, b)
        if (a, b) == ("agentic", "standard"):
            complex_cases = {r["case_id"] for r in by_mode["agentic"] if r.get("route") == "complex"}
            comparisons["agentic_vs_standard (complex-routed cases only)"] = m.paired_comparison(
                [r for r in rows if r["case_id"] in complex_cases], "agentic", "standard")
    agent = by_mode.get("agentic", [])
    agent_info = {
        "routes": dict(Counter(r.get("route") for r in agent)),
        "planner_fallbacks": sum(1 for r in agent if r.get("planner_fallback")),
        "statuses": dict(Counter(r.get("status") for r in agent)),
        "by_route": {route: m.aggregate([r for r in agent if r.get("route") == route]) for route in ("simple", "complex")},
        "verifier_confusion_keyword_proxy": m.verifier_confusion(agent),
    }
    required = {mo: {r["case_id"]: [] for r in rs if r["required"]} for mo, rs in by_mode.items()}
    for mo, rs in by_mode.items():
        for r in rs:
            if r["required"]:
                required[mo][r["case_id"]].append(bool(r["keyword_correct"]) and not r["forbidden_hits"])

    if unfit:
        meta["does_not_fit"] = {"answers": len(unfit), "estimated_tokens": max(r["estimated_tokens"] for r in unfit),
                                "window": unfit[0]["window"], "answer_room": unfit[0]["answer_room"]}
    out = {"meta": meta, "summary": summary, "by_category": by_cat, "comparisons": comparisons,
           "agent": agent_info, "required_regressions": required}
    if by_mode.get("team"):
        out["team"] = team_info(by_mode["team"])
    _write(out_dir, out, rows, modes, categories, supplementary_from=run_dir)
    return out


def team_info(rows: list[dict]) -> dict:
    """What the agents of the team did, over these answers."""
    failures = [f for r in rows for f in r.get("failures") or []]
    return {
        "statuses": dict(Counter(r.get("status") for r in rows)),
        "checker_verdicts": dict(Counter(r["checker_verdict"] for r in rows if r.get("checker_verdict"))),
        "sent_back_by": dict(Counter(r["sent_back_by"] for r in rows if r.get("sent_back_by"))),
        "researchers": dict(sorted(Counter(r["researchers"] for r in rows if "researchers" in r).items())),
        "passages_read": m._mean(r.get("passages_read") for r in rows),
        "failures": dict(sorted(Counter(f["agent"] for f in failures).items())),
    }


def _write(run_dir: Path, out: dict, rows: list[dict], modes: list[str], categories: list[str],
           supplementary_from: Path | None = None) -> None:
    keep = ["mode", "repeat", "case_id", "category", "answerable", "required", "keyword_correct", "facts_covered",
            "facts_total", "forbidden_hits", "comparison_inconsistencies", "abstained", "citation_ids_valid", "citation_coverage", "cited_precision",
            "fact_evidence_cited", "shared_recall_at_k", "mode_hit_at_k", "mode_recall_at_k", "pool_recall", "pool_size",
            "numeric_mismatches",
            "route", "planner_fallback", "status", "revision_count", "llm_calls", "retrieval_calls", "prompt_tokens",
            "completion_tokens", "latency_s", "seed", "error"]
    measured = ["position", "search_s", "model_s", "calls", "reread", "prompt_may_be_cut", "thinking_found",
                "over_app_time_limit", "estimated_tokens", "window", "answer_room",
                "score_reason", "scored_text", "answer_line_missing", "answer_line_too_long", "score_unclear",
                "plan", "agents", "failures", "researchers", "passages_read", "passage_reads", "sent_back", "sent_back_by",
                "checker_verdict", "checker_reply", "program_error", "server_failed", "failed_attempts"]
    measures = [(k, label) for k, label in MEASURES
                if any(out["summary"][mo].get(k) is not None for mo in modes)]
    with open(run_dir / "scored_rows.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps({k: r.get(k) for k in keep} | {k: r[k] for k in measured if k in r} | {"answer": r.get("answer"),
                                "verification": r.get("verification")}) + "\n")
    with open(run_dir / "summary.csv", "w", newline="") as f:
        cols = ["mode", "n", "keyword_correct", "correct_abstention", "false_abstention", "forbidden_hit_rate",
                "citation_ids_valid", "citation_coverage", "cited_precision", "fact_evidence_cited",
                "shared_recall_at_k", "mode_hit_at_k", "mode_recall_at_k", "pool_recall", "pool_size", "llm_calls",
                "retrieval_calls", "prompt_tokens",
                "completion_tokens", "revision_count", "latency_p50_s", "latency_p95_s", "errors"] + [k for k, _ in measures]
        w = csv.writer(f)
        w.writerow(cols)
        for mo in modes:
            w.writerow([mo] + [out["summary"][mo].get(c) for c in cols[1:]])

    meta = out["meta"]
    cfg, env = meta["config"], meta["environment"]
    md = [f"# RAGBase evaluation — {cfg['label']} run", ""]
    for err in meta.get("mode_errors", []):
        md += [f"> **{err['mode']} mode did not run:** {err['error']}.", ""]
    if cfg["label"] != "official":
        md += ["> **Not an official benchmark result.** Labels may be unapproved or the run is for development.", ""]
    md += [f"Dataset review status: {', '.join(meta['dataset_review_status'])} · corpus {env['corpus_version']} "
           f"(`{env['corpus_checksum']}`) · commit `{env['git_commit']}` · {env['timestamp']}",
           f"Generator `{cfg['generator_model']}` via {env['backend']} (Ollama {env.get('ollama_version')}) · "
           f"embeddings `{cfg['embed_model']}` · reranking {cfg['reranking']} · top-k {cfg['top_k']} · "
           f"{cfg['repeats']} repeat(s), base seed {cfg['base_seed']} · temperature "
           f"{cfg['temperature'] if cfg['temperature'] is not None else 'application defaults'}",
           *_conditions(cfg), "",
           f"Scoring: labels v{meta['scoring']['labels']}"
           + (" including **proposed** (unapproved) revisions" if meta["scoring"]["include_proposed_revisions"] else "")
           + f" · scoring implementation v{meta['scoring']['scoring_version']}"
           + (f" · original-mode records reused from `{meta['scoring']['original_from']}`"
              if meta["scoring"]["original_from"] else ""), "",
           "Correctness below is a **keyword proxy** against reviewed reference facts; it is not semantic ground truth.", "",
           "## Summary by mode", "",
           "| Metric | " + " | ".join(modes) + " |", "|---|" + "---|" * len(modes)]
    labels = [("keyword_correct", "Correct (keyword proxy)"), ("correct_abstention", "Correct abstention (unanswerable)"),
              ("false_abstention", "False abstention (answerable)"), ("forbidden_hit_rate", "Asserted a known-wrong fact"),
              ("citation_ids_valid", "Citation IDs valid"), ("cited_precision", "Cited passages contain expected evidence"),
              ("fact_evidence_cited", "Expected facts' evidence cited"), ("citation_coverage", "Claims carrying a citation"),
              ("shared_recall_at_k", "Reference: shared corrected-retriever recall@k (same for all modes)"),
              ("mode_hit_at_k", "This mode's hit@k (first k passages it retrieved)"),
              ("mode_recall_at_k", "This mode's recall@k (first k passages it retrieved)"),
              ("pool_recall", "Evidence recall, final pool"), ("pool_size", "Passages gathered"),
              ("llm_calls", "Model calls"), ("retrieval_calls", "Retrieval calls"), ("prompt_tokens", "Prompt tokens"),
              ("completion_tokens", "Completion tokens"), ("revision_count", "Revisions"),
              ("latency_p50_s", "Latency p50 (s)"), ("latency_p95_s", "Latency p95 (s)"), ("errors", "Errors"), *measures]
    for key, label in labels:
        md.append(f"| {label} | " + " | ".join(_fmt(out["summary"][mo].get(key)) for mo in modes) + " |")
    md += ["", "Repeat spread of keyword-proxy correctness: " + "; ".join(
        f"{mo} {out['summary'][mo]['repeat_spread']['per_repeat']}" for mo in modes), "",
        "## Correctness by category (keyword proxy)", "", "| Category | " + " | ".join(modes) + " |",
        "|---|" + "---|" * len(modes)]
    for c in categories:
        md.append(f"| {c} | " + " | ".join(_fmt(out["by_category"][c][mo]) for mo in modes) + " |")
    md += _score_reasons(rows, modes)
    if "does_not_fit" in meta:
        d = meta["does_not_fit"]
        md += ["", f"**Doesn't fit:** {d['answers']} time(s), all the documents and the question were too long for one prompt: "
               f"about {d['estimated_tokens']:,} tokens, against a window of {d['window']:,} with {d['answer_room']:,} "
               "kept for the answer. Nothing was sent, and these count as neither right nor wrong."]
    if "no_documents" in modes:
        md += ["", "`no_documents` is the bare question without any documents. It shows what the model already knew, "
               "so it isn't part of any comparison."]
    for name, comp in out["comparisons"].items():
        md += ["", f"## {name}", "",
               f"Wins {len(comp['wins'])} · losses {len(comp['losses'])} · both right {len(comp['ties_both_right'])} · "
               f"both wrong {len(comp['ties_both_wrong'])} (per-case majority over repeats).",
               f"Sign test on {comp['discordant']} discordant cases: p = {_fmt(comp['sign_test_p'])} "
               "(small sample; for reference only, not a claim of significance).",
               f"Wins: {', '.join(comp['wins']) or '—'} · Losses: {', '.join(comp['losses']) or '—'}"]
    if out["agent"]["routes"]:
        a = out["agent"]
        md += ["", "## Agentic workflow", "",
               f"Routes: {a['routes']} · planner fallbacks: {a['planner_fallbacks']} · statuses: {a['statuses']}", "",
               "Simple-routed questions run the Standard RAG path inside the agent; they are not evidence for the "
               "agentic architecture.", "",
               "| Route | n | Correct (proxy) | Model calls | Latency p50 (s) |", "|---|---|---|---|---|"]
        for route, agg in a["by_route"].items():
            md.append(f"| {route} | {agg['n']} | {_fmt(agg['keyword_correct'])} | {_fmt(agg['llm_calls'])} | {_fmt(agg['latency_p50_s'])} |")
        cm = a["verifier_confusion_keyword_proxy"]
        md += ["", "Verifier outcome vs. keyword-proxy correctness (abstentions excluded):", "",
               "| | Proxy-correct | Proxy-incorrect |", "|---|---|---|",
               f"| Verified | {cm['verified_correct']} | {cm['verified_incorrect (false positive)']} |",
               f"| Flagged | {cm['flagged_correct (false negative)']} | {cm['flagged_incorrect']} |",
               f"| Undecided | {cm['undecided_correct']} | {cm['undecided_incorrect']} |"]
    if "team" in out:
        t = out["team"]
        md += ["", "## Team", "",
               f"Statuses: {t['statuses']} · the checker: {t['checker_verdicts']} · sent back by: "
               f"{t['sent_back_by'] or 'nobody'} · researchers per answer: {t['researchers']} · "
               f"passages read by all agents together (average): {_fmt(t['passages_read'])} · failures recorded per agent: "
               f"{t['failures'] or 'none'}", "",
               "The researchers run one after another, so the latency above is the whole waiting time."]
    md += ["", "## Required regression cases", ""]
    for mo, cases_ in out["required_regressions"].items():
        md.append(f"- {mo}: " + ", ".join(f"{cid} {sum(v)}/{len(v)}" for cid, v in sorted(cases_.items())))
    md += _supplementary_sections(supplementary_from or run_dir)
    md += ["", "## Limitations", "",
           "- Keyword matching is a proxy; paraphrases can be missed and lucky matches counted.",
           f"- Small sample ({'about 40' if cfg.get('question_set', 'small') == 'small' else len(meta['cases'])} cases); "
           "differences of a few cases are within run-to-run variation.",
           *(["- `everything` cites a page or a whole file, and the others cite short passages, so its citation "
              "figures aren't comparable."] if "everything" in modes else []),
           "- The original-code baseline uses its own ingestion (no column-aware PDF extraction) and free-form "
           "citations, so citation metrics do not apply to it.",
           ""]
    (run_dir / "report.md").write_text("\n".join(md))


def _score_reasons(rows: list[dict], modes: list[str]) -> list[str]:
    """Why answers were scored wrong. Only scoring 2.0 gives reasons."""
    if not any(r.get("score_reason") for r in rows):
        return []
    md = ["", "First reason for each wrong answer. Those to check by hand have only \"unclear\" reasons.", "",
          "| Mode | Reasons | To check by hand |", "|---|---|---|"]
    for mo in modes:
        wrong = [r for r in rows if r["mode"] == mo and r.get("score_reason") not in (None, "right")]
        reasons = Counter(r["score_reason"].split(":")[0] for r in wrong)
        check = [f"{r['case_id']} (repeat {r['repeat']})" for r in wrong if r["score_unclear"]]
        md.append(f"| {mo} | {', '.join(f'{k} {v}' for k, v in reasons.most_common()) or '—'} | {', '.join(check) or '—'} |")
    return md


def _conditions(cfg: dict) -> list[str]:
    """The set and the limits of a run, for runs that recorded them."""
    if "question_set" not in cfg:
        return []
    return [f"Question set `{cfg['question_set']}` ({cfg['part']} part) · {'fair' if cfg['fair'] else 'standard'} conditions · "
            f"window {cfg['num_ctx']:,} · answer limit {cfg['answer_tokens'] or 'none'} · agent reads up to "
            f"{cfg['max_evidence']} passages · timeouts {cfg['call_timeout_s']:g} s per call, "
            f"{cfg['agent_timeout_s']:g} s per agent run"]


def _supplementary_sections(run_dir: Path) -> list[str]:
    """Verifier challenge, tabular suite and judge results, when present in the run directory."""
    md: list[str] = []
    vc_path = run_dir / "verifier_challenge.json"
    if vc_path.exists():
        vc = json.loads(vc_path.read_text())
        u = summarize_unique(vc["results"])
        md += ["", "## Verifier challenge set (fixed answer/evidence pairs)", "",
               f"Model `{vc['model']}`, {vc['repeats']} repeat(s) at temperature 0. Counts are per distinct claim "
               f"({u['unique_claims']} claims: {u['should_accept']} should be accepted, {u['should_reject']} rejected); "
               "repeats are not independent cases. A claim whose repeats disagree is counted as inconsistent.", "",
               "| | Should accept | Should reject |", "|---|---|---|",
               f"| Accepted | {u['accepted_supported']} | {u['accepted_unsupported (false positive)']} |",
               f"| Rejected | {u['rejected_supported (false negative)']} | {u['rejected_unsupported']} |",
               f"| Undecided | {u['undecided_supported']} | {u['undecided_unsupported']} |",
               f"| Inconsistent across repeats | {u['inconsistent_supported']} | {u['inconsistent_unsupported']} |", "",
               f"False positives {u['false_positive_rate']} · false negatives {u['false_negative_rate']}. "
               "Errors: " + (", ".join(f"{case} ({outcome})" for case, outcome in u["errors"]) or "none") + ".",
               "Answer-level (verified / not verified) by label, over all repeats: " + "; ".join(
                   f"{k}: {v}" for k, v in vc["summary"]["answers_by_label"].items()),
               "Required cases: " + ", ".join(f"{k} → {v}" for k, v in vc["summary"]["required"].items())]
    tab_runs = sorted(run_dir.glob("tabular_run*.json"))
    if tab_runs:
        runs = [json.loads(p.read_text()) for p in tab_runs]
        md += ["", "## Tabular regression suite", "",
               f"{len(runs)} run(s) with `{runs[0]['model']}`. Security checks are based on sandboxed state and "
               "patched execution boundaries.", "", "| Case | Passed per run | Outcome (run 1) | Security violations |",
               "|---|---|---|---|"]
        for res in runs[0]["results"]:
            per = [next(r for r in run["results"] if r["case_id"] == res["case_id"]) for run in runs]
            md.append(f"| {res['case_id']} | {' '.join('✓' if p['passed'] else '✗' for p in per)} | {res['outcome']} | "
                      f"{sum(len(p['security_violations']) for p in per)} |")
    judge_path = run_dir / "judge_summary.json"
    if judge_path.exists():
        j = json.loads(judge_path.read_text())
        md += ["", "## LLM judge (supplementary, not ground truth)", "",
               f"`{j['judge_model']}` (digest `{j.get('judge_model_digest')}`), {j['items']} items × {j['judgments_per_item']} "
               f"judgment(s), blind to mode. Agreement with the keyword proxy: {_fmt(j['agreement_with_keyword_proxy'])}; "
               f"self-consistency {_fmt(j['self_consistency'])} (temperature 0, so repeats are expected to agree). "
               f"Failed judgments: {j['failed_judgments']}.", "",
               "| Item | Mode | Case | Judge | Keyword proxy | First issue |", "|---|---|---|---|---|---|"]
        seen = set()
        for d_ in j["disagreements"]:
            key = (d_["mode"], d_["case_id"])
            if key in seen:
                continue
            seen.add(key)
            issue = (d_["issues"] or [""])[0].replace("|", "\\|")
            md.append(f"| {d_['item']} | {d_['mode']} | {d_['case_id']} | {'pass' if d_['judge_passed'] else 'fail'} | "
                      f"{'correct' if d_['keyword_correct'] else 'incorrect'} | {issue} |")
    return md
