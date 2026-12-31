"""
evals/fair_report.py — The report of the fair test, made from saved records only.

    python -m evals fair-report --run llama=DIR --run qwen=DIR --run gemma=DIR --out DIR \
        [--locked-file PATH] [--key KEY.json --marks NAME=MARKS.json ... [--settled MARKS.json]]

One run per model, all on the same questions. The main result is how much more often the agent is
right than a single search, averaged over the models. If the runs have the team, two planned extras
follow: the team against a single search, and against the agent. RULES says how a conclusion is reached.
conclude() decides it for one scoring, and agree() words it once two readings of the answers exist.
"""

from __future__ import annotations

import json
from collections import Counter
from itertools import combinations
from pathlib import Path
from typing import Iterable, Optional

import numpy as np

from evals import blind, lock
from evals import metrics as m
from evals.dataset import LockedQuestionsError, corpus_manifest, question_set
from evals.meter import MAX_FAILED_IN_A_ROW, failure_kind
from evals.report import _fixed_retrieval, load_rows, run_cases

AGENT, SEARCH, TEAM, BARE = "agentic", "standard", "team", "no_documents"
NAMES = {SEARCH: "Single search", AGENT: "Agent", TEAM: "Team", "everything": "Paste everything", BARE: "No documents"}
RESAMPLES = 100_000
SEED = 20261223
LEVEL = 0.05                # shared out equally over the models for their own results
TEAM_LEVEL = LEVEL / 2      # for each of the two extra comparisons
EXTRAS = {"team_vs_search": (TEAM, SEARCH), "team_vs_agent": (TEAM, AGENT)}
WORTH = 0.10                # a gain of 10 points
SCORER = "scoring 2.0"
FAILURES = {"timeout": "Timeout", "broken reply": "Broken reply", "prompt too long": "Prompt too long",
            "server": "The server failed", "our own fault": "A fault in this program", "other": "Other"}
NOT_SHOWN = "not shown"
DEPENDS = "depends on the scoring"
WAITING = "waiting for the two readings"

RULES = [
    "A **difference** is the share of answers the agent got right minus the share a single search got right, "
    "question by question.",
    f"The **range** comes from redrawing the questions at random {RESAMPLES:,} times (seed {SEED}). Every model is "
    "judged on the same drawn questions. The average over the models has a 95% range. A model's own range is wider, "
    "because several models give several chances of a lucky result: the 5% is divided by their number.",
    "The **exact test** asks how often a difference this large would appear if each question's difference were as "
    "likely to go one way as the other. All the possibilities are counted. For one model and one run per question this is the "
    "usual exact paired test on wins and losses. The average over the models uses the same test on each question's "
    "average difference.",
    "**Clear** needs both: the range leaves out zero, and the exact test is below the same level as the range "
    "(5%, or 5% divided by the number of models).",
    "**Not worth it** is only said if the whole range is below a gain of 10 points, and there are enough questions "
    "to have noticed such a gain.",
    f"Everything else is **{NOT_SHOWN}**. That means this test can't tell, not that the two do as well as each other.",
    "Whether there is a clear difference and whether the agent is worth it are compared between the scorings one by "
    f"one. If the scorings don't agree on one of them, that part \"{DEPENDS}\".",
    f"Nothing is concluded from {SCORER} alone. Until two readers have marked every answer, the result is "
    f"\"{WAITING}\". After that, a difference is only called clear if {SCORER} and both readings show it.",
    "An answer that takes longer than the time limit counts as wrong and isn't asked again, if the server answers a "
    "neutral prompt of the same length right after it. If it doesn't, the run stops and nothing is saved. After a restart and "
    "such a test, the answer is asked once more, and another timeout counts. An agent that runs out of time while "
    "improving an answer also counts as wrong, although it had a first version.",
    "A prompt too long for the window counts as a wrong answer. A lost connection or an error from the model server "
    "stops the run, and the answer is asked again after a restart. It only counts as wrong if it keeps failing in later "
    "starts, although the server answered a neutral prompt of the same length just before. A fault in the evaluation program "
    f"or its search is treated in the same way and shown separately. If answers to {MAX_FAILED_IN_A_ROW} questions in a row fail like "
    "this, a person has to look before the run goes on.",
]
TEAM_RULE = (
    "**The team** has two planned extra comparisons: with a single search, and with the agent. They don't change the main "
    "result. They follow the same rules, but two comparisons give two chances of a lucky result, so each of the two gets "
    "2.5%: a 97.5% range on the average over the models, and an exact test below 0.025. For one model on its own, that 2.5% "
    "is divided by the number of models. Everything else in this report is description and names no winner."
)


# --- statistics -------------------------------------------------------------

def difference_range(units: list[int], scale: int, level: float) -> tuple[float, float]:
    """Range for the mean of `units` / `scale`, one unit per question, from redrawing the questions."""
    d, rng = np.array(units), np.random.default_rng(SEED)
    batch = 10_000
    sums = np.concatenate([d[rng.integers(0, len(d), (batch, len(d)))].sum(axis=1) for _ in range(RESAMPLES // batch)])
    low, high = np.quantile(sums, [level / 2, 1 - level / 2], method="inverted_cdf")     # whole numbers, so zero is zero
    return int(low) / (scale * len(d)), int(high) / (scale * len(d))


def exact_p(units: list[int]) -> float:
    """Exact two-sided paired test: the share of all sign choices whose total is at least as far from zero."""
    totals = Counter({0: 1})
    for size in (abs(u) for u in units if u):
        step: Counter = Counter()
        for total, ways in totals.items():
            step[total + size] += ways
            step[total - size] += ways
        totals = step
    return sum(ways for total, ways in totals.items() if abs(total) >= abs(sum(units))) / sum(totals.values())


def conclude(low: float, high: float, p: float, level: float, questions: int) -> dict:
    """The two parts of a conclusion. See RULES."""
    clear = NOT_SHOWN
    if p < level and (low > 0 or high < 0):
        clear = "clear gain" if low > 0 else "clear loss"
    # If the agent won one question in ten and lost none, too small a test could easily show no win at all.
    enough = (1 - WORTH) ** questions <= level / 2
    return {"clear": clear, "not_worth_it": high < WORTH and enough}


def agree(parts: list[dict]) -> str:
    """The only wording a conclusion can get: what all these scorings say, and on what they differ."""
    clear, not_worth_it = ({p[name] for p in parts} for name in ("clear", "not_worth_it"))
    if len(clear) > 1 and len(not_worth_it) > 1:
        return DEPENDS
    said = [f"whether there is a clear difference {DEPENDS}"] if len(clear) > 1 else [*(clear - {NOT_SHOWN})]
    if len(not_worth_it) > 1:
        said.append(f"whether it is worth it {DEPENDS}")
    elif True in not_worth_it:
        said.append("not worth it")
    return ", ".join(said) or NOT_SHOWN


def _result(units: dict[str, int], scale: int, level: float) -> dict:
    values = list(units.values())
    low, high = difference_range(values, scale, level)
    p = exact_p(values)
    parts = conclude(low, high, p, level, len(values))
    return {"questions": len(values), "difference": sum(values) / (scale * len(values)), "low": low, "high": high,
            "range": f"{100 * (1 - level):.1f}%".replace(".0%", "%"), "exact_test_p": p,
            "wins": [q for q, u in units.items() if u > 0], "losses": [q for q, u in units.items() if u < 0],
            "parts": parts, "conclusion": agree([parts])}


def compare(right: dict, names: list[str], questions: list[str], repeats: int, one: str = AGENT, other: str = SEARCH,
            level: float = LEVEL) -> dict:
    """One approach against another: averaged over the models, and for each model."""
    units = {name: {q: sum(right[name, one, q, n] - right[name, other, q, n] for n in range(1, repeats + 1))
                    for q in questions} for name in names}
    total = {q: sum(units[name][q] for name in names) for q in questions}
    return {"average": _result(total, repeats * len(names), level),
            "models": {name: _result(units[name], repeats, level / len(names)) for name in names}}


# --- reading the runs -------------------------------------------------------

_OWN = {"out_dir", "generator_model", "modes", "label"}       # what may differ between the models' runs


def _starts(meta: dict) -> list[dict]:
    """The versions in use at every start of a run. A run from before starts were kept has only its environment."""
    env = meta["environment"]
    return meta.get("starts") or [{"commit": env["git_commit"], "digest": env["model"]["digest"],
                                   "ollama_version": env["ollama_version"]}]


def load(runs: list[tuple[str, Path]], labels: str, locked_file: Optional[str]) -> tuple[dict, dict]:
    """{name: meta} and {name: scored rows}. Refuses runs that can't be compared fairly."""
    metas, rows = {}, {}
    for name, run_dir in runs:
        if name in metas:
            raise ValueError(f"two runs are called {name}")
        metas[name], rows[name] = load_rows(Path(run_dir), labels, scoring="2.0", locked_file=locked_file)
        cfg = metas[name]["config"]
        if not cfg.get("fair"):
            raise ValueError(f"{name} wasn't run under the fair conditions")
        if not {AGENT, SEARCH} <= set(cfg["modes"]):
            raise ValueError(f"{name} needs both {SEARCH} and {AGENT}")
        expected = {(mode, q, n) for mode in cfg["modes"] for q in metas[name]["cases"]
                    for n in range(1, cfg["repeats"] + 1)}
        found = [(r["mode"], r["case_id"], r["repeat"]) for r in rows[name]]
        if set(found) != expected or len(found) != len(expected):
            raise ValueError(f"{name} isn't finished or has extra answers: {len(found)} answers, {len(expected)} expected")
        if len({start["digest"] for start in _starts(metas[name])}) > 1:
            raise ValueError(f"{name} was continued with another model (digest)")
    without_team = [name for name in metas if TEAM not in metas[name]["config"]["modes"]]
    if 0 < len(without_team) < len(metas):
        raise ValueError(f"{', '.join(without_team)} has no {TEAM} answers, and the other runs do")
    for field in ("commit", "ollama_version"):
        used = {start[field] for meta in metas.values() for start in _starts(meta)}
        if len(used) > 1:
            raise ValueError(f"the runs used more than one {field}: {', '.join(sorted(map(str, used)))}")
    first, *others = metas
    for name in others:
        a, b = metas[first], metas[name]
        differ = [k for k in a["config"] if k not in _OWN and a["config"][k] != b["config"].get(k)]
        differ += [k for k in ("cases", "instructions") if a.get(k) != b.get(k)]
        if a["environment"]["corpus_checksum"] != b["environment"]["corpus_checksum"]:
            differ.append("corpus")
        if differ:
            raise ValueError(f"{first} and {name} can't be compared, because these differ: {', '.join(differ)}")
    digests = [d for x in metas.values() if (d := x["environment"]["model"]["digest"])]
    if len(set(digests)) < len(digests):
        raise ValueError("two of the runs used the same model")
    return metas, rows


def _search_differences(runs: list[tuple[str, Path]], metas: dict) -> dict:
    """{name: the questions for which search didn't find what it found for the first model, or changed after a restart}.

    The settings, documents and versions are the same (see load()), so this is the search models' doing.
    """
    found = {name: _fixed_retrieval(Path(run_dir)) for name, run_dir in runs}
    first = found[runs[0][0]]
    differences = {name: {
        "from_first_model": [q for q in first if found[name].get(q) != first[q]],
        "after_a_restart": sorted({q for change in metas[name].get("search_changes", []) for q in change["case_ids"]}),
    } for name in found}
    return {name: d for name, d in differences.items() if any(d.values())}


def _scoring_commit() -> Optional[str]:
    try:
        return lock._git("rev-parse", "--short", "HEAD") + (
            "+uncommitted" if lock._git("status", "--porcelain", "--untracked-files=no") else "")
    except LockedQuestionsError:                 # git can't say
        return None


def _mean(values: Iterable) -> Optional[float]:
    kept = [v for v in values if v is not None]
    return sum(kept) / len(kept) if kept else None


def _teamwork(answers: list[dict]) -> dict:
    """What the agents of the team did. A failure can be survived, so it isn't always a failed answer."""
    failures = [f for r in answers for f in r.get("failures") or []]
    return {
        "searches": _mean(r.get("retrieval_calls") for r in answers),
        "passages_read": _mean(r.get("passages_read") for r in answers),
        "passage_reads": _mean(r.get("passage_reads") for r in answers),
        "sent_back": sum(bool(r.get("sent_back")) for r in answers),
        "sent_back_by_checker": sum(r.get("sent_back_by") in ("checker", "both") for r in answers),
        "sent_back_by_code": sum(r.get("sent_back_by") in ("code", "both") for r in answers),
        "answers_with_failures": sum(bool(r.get("failures")) for r in answers),
        "failures": dict(sorted(Counter(f["agent"] for f in failures).items())),
        "what_failed": dict(sorted(Counter(f"{f['agent']}: {f['what'].split(':')[0]}" for f in failures).items())),
    }


def _costs(rows: list[dict]) -> dict:
    """What one approach cost one model, and what went wrong."""
    answers = [r for r in rows if r.get("status") != "does_not_fit"]
    unfit = [r for r in rows if r.get("status") == "does_not_fit"]
    times = [r["latency_s"] for r in answers]
    reread = [r for r in answers if r.get("reread")]
    return {
        "answers": len(answers), "right": sum(bool(r["keyword_correct"]) for r in answers),
        "median_s": m.percentile(times, 50), "p95_s": m.percentile(times, 95),
        "model_calls": _mean(r["llm_calls"] for r in answers),
        "prompt_tokens": _mean(r.get("prompt_tokens") for r in answers),
        "answer_tokens": _mean(r.get("completion_tokens") for r in answers),
        "over_time_limit": sum(bool(r["over_app_time_limit"]) for r in answers),
        "line_missing": sum(bool(r["answer_line_missing"]) for r in answers),
        "line_too_long": sum(bool(r["answer_line_too_long"]) for r in answers),
        "simple_route": sum(r.get("route") == "simple" for r in answers) if any("route" in r for r in answers) else None,
        "errors": sum(bool(r.get("error")) for r in answers),
        "prompt_too_long": sum(str(r.get("error")).startswith("PromptTooLongError") for r in answers),
        "failed": dict(Counter(kind for r in answers if (kind := failure_kind(r)))),
        "asked_again": sum(bool(r.get("failed_attempts")) for r in answers),
        "prompt_may_be_cut": sum(bool(r["prompt_may_be_cut"]) for r in answers),
        "thinking_found": sum(bool(r["thinking_found"]) for r in answers),
        "wrong_because": dict(Counter(r["score_reason"].split(":")[0] for r in answers if not r["keyword_correct"])),
        "to_check_by_hand": [r["case_id"] for r in answers if r["score_unclear"]],
        "first_read_s": m.percentile([v for r in reread if (v := r["calls"][0].get("prompt_s")) is not None], 50),
        "read_again_s": m.percentile([v for r in reread if (v := r["reread"].get("prompt_s")) is not None], 50),
        "does_not_fit": {"answers": len(unfit), "estimated_tokens": max(r["estimated_tokens"] for r in unfit),
                         "window": unfit[0]["window"], "answer_room": unfit[0]["answer_room"]} if unfit else None,
        **({"team": _teamwork(answers)} if any(r["mode"] == TEAM for r in answers) else {}),
    }


def _to_read(rows: dict[str, list[dict]]) -> list[str]:
    """The approaches that wrote answers, without the bare question, which isn't one."""
    return [mode for mode in NAMES if mode != BARE
            and any(blind.needs_a_mark(row, [mode]) for run_rows in rows.values() for row in run_rows)]


def _readings(rows: dict[str, list[dict]], key_file: Optional[str], marks_files: list[tuple[str, str]],
              settled_file: Optional[str]) -> tuple:
    """The key, {reader: marks}, and how many answers were read, marked differently and settled by a person."""
    if not marks_files and not settled_file:
        return {}, {}, None
    if not key_file:
        raise ValueError("marks need the key file that was written with the answers (--key)")
    key = json.loads(Path(key_file).read_text())
    if (left_out := [mode for mode in _to_read(rows) if mode not in key["modes"]]):
        raise ValueError(f"the readings leave out the answers of {', '.join(left_out)}, and every answer has to be read")
    readings: dict[str, dict] = {}
    for reader, path in marks_files:
        if reader in readings or reader == "settled":
            raise ValueError(f"two marks files are called {reader}")
        readings[reader] = blind.load_marks(path, key["answers"])
    for (one, first), (two, second) in combinations(marks_files, 2):
        blind.two_readings(first, second, f"{one} and {two}")
    counts = {"answers": len(key["answers"]), "differ": None, "settled": 0}
    if len(readings) == 2:
        differ = blind.differences(*readings.values())
        counts["differ"] = len(differ)
        if settled_file:
            first = next(iter(readings.values()))
            readings["settled"] = first | blind.load_marks(settled_file, differ)
            counts["settled"] = len(differ)
    elif settled_file:
        raise ValueError("settled marks need the two readings that they settle (--marks twice)")
    return key, readings, counts


def build(runs: list[tuple[str, Path]], out_dir: Path, labels: str = "1.0", locked_file: Optional[str] = None,
          key_file: Optional[str] = None, marks_files: Iterable[tuple[str, str]] = (),
          settled_file: Optional[str] = None) -> dict:
    metas, rows = load(runs, labels, locked_file)
    for meta in metas.values():
        blind.check_output(meta, out_dir)
    names = list(metas)
    cfg, questions = metas[names[0]]["config"], metas[names[0]]["cases"]
    category = {r["case_id"]: r["category"] for r in rows[names[0]]}

    scorings = {SCORER: {(name, r["mode"], r["case_id"], r["repeat"]): bool(r["keyword_correct"])
                         for name in names for r in rows[name] if r.get("status") != "does_not_fit"}}
    key, readings, counts = _readings(rows, key_file, list(marks_files), settled_file)
    extras = EXTRAS if TEAM in cfg["modes"] else {}
    for reader, marks in readings.items():
        for mixed, words in ((True, "right"), (False, "wrong")):
            scorings[f"{reader}, partly right counts as {words}"] = blind.apply_marks(rows, key, marks, mixed)

    results = {}
    for label, right in scorings.items():
        tally: dict = {}
        for (name, mode, q, _), ok in right.items():
            for group in ("all", category[q]):
                cell = tally.setdefault(group, {}).setdefault(name, {}).setdefault(mode, [0, 0])
                cell[0] += ok
                cell[1] += 1
        results[label] = {"right": tally.pop("all"), "by_type": dict(sorted(tally.items())),
                          **compare(right, names, questions, cfg["repeats"])}
        if extras:
            results[label]["extras"] = {extra: compare(right, names, questions, cfg["repeats"], one, other, TEAM_LEVEL)
                                        for extra, (one, other) in extras.items()}

    waiting = len(readings) < 2

    def overall(pick) -> dict:
        """The conclusions of one comparison over all scorings."""
        compared = [pick(r) for r in results.values()]
        found = [[c["average"] for c in compared], *([c["models"][name] for c in compared] for name in names)]
        if waiting:
            for result in (r for group in found for r in group):
                result["conclusion"] = WAITING
        average, *models = [WAITING if waiting else agree([r["parts"] for r in group]) for group in found]
        return {"conclusion": average, "model_conclusions": dict(zip(names, models, strict=True))}

    out = {
        "questions": {"set": cfg["question_set"], "part": cfg["part"], "count": len(questions), "repeats": cfg["repeats"],
                      "models_expected": corpus_manifest(question_set(cfg["question_set"]).corpus_dir).get("locked", {}).get("models")},
        "scored_with": {"labels": labels, "scoring": "2.0", "commit": _scoring_commit()},
        **overall(lambda r: r),
        **({"extras": {extra: overall(lambda r, x=extra: r["extras"][x]) for extra in extras}} if extras else {}),
        "models": {name: {**metas[name]["environment"]["model"], "commit": metas[name]["environment"]["git_commit"],
                          "app_time_limit_s": metas[name]["app_time_limit_s"]} for name in names},
        "settings": {k: v for k, v in cfg.items() if k not in _OWN},
        "costs": {name: {mode: _costs([r for r in rows[name] if r["mode"] == mode])
                         for mode in NAMES if mode in metas[name]["config"]["modes"]} for name in names},
        "readings": counts,
        "search_differences": _search_differences(runs, metas),
        "scorings": results,
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "fair_report.json").write_text(json.dumps(out, indent=1) + "\n")
    (out_dir / "fair_report.md").write_text(_markdown(out))
    return out


def export_blind(runs: list[tuple[str, Path]], out_dir: Path, key_dir: Path, modes: Optional[list[str]] = None,
                 labels: str = "1.0", locked_file: Optional[str] = None) -> int:
    """modes: whose answers to read. The default is every approach, and the report accepts nothing less."""
    metas, rows = load(runs, labels, locked_file)
    first = next(iter(metas.values()))
    blind.check_output(first, out_dir, key_dir)
    return blind.export(rows, run_cases(first, labels, locked_file=locked_file), modes or _to_read(rows), out_dir,
                        key_dir)


# --- wording ----------------------------------------------------------------

def _points(x: float) -> str:
    return f"{100 * x:+.1f}"


def _num(x: Optional[float], digits: int = 1) -> str:
    return "—" if x is None else f"{x:,.{digits}f}"


def _table(head: list[str], lines: Iterable[list]) -> list[str]:
    return ["", f"| {' | '.join(head)} |", "|" + "---|" * len(head),
            *(f"| {' | '.join(str(c) for c in line)} |" for line in lines), ""]


def _share(cell: Optional[list[int]]) -> str:
    return f"{cell[0]}/{cell[1]}" if cell else "—"


def _conclusions(out: dict, overall: dict, pick) -> list[str]:
    """One comparison's conclusions, by each scoring and over all of them."""
    names = overall["model_conclusions"]
    return _table(["Conclusion", *out["scorings"], "Overall"], [
        ["Average over the models", *(pick(s)["average"]["conclusion"] for s in out["scorings"].values()), overall["conclusion"]],
        *([name, *(pick(s)["models"][name]["conclusion"] for s in out["scorings"].values()), names[name]] for name in names)])


def _differences(title: str, compared: dict) -> list[str]:
    return [f"{title}, in points:", *_table(
        ["", "Difference", "Range", "Questions won / lost", "Exact test", "Conclusion"],
        [[who, _points(r["difference"]), f"{r['range']}: {_points(r['low'])} to {_points(r['high'])}",
          f"{len(r['wins'])} / {len(r['losses'])}", f"{r['exact_test_p']:.3f}", r["conclusion"]]
         for who, r in (("Average over the models", compared["average"]), *compared["models"].items())])]


def _extra_title(extra: str) -> str:
    one, other = EXTRAS[extra]
    return f"{NAMES[one]} minus {NAMES[other].lower()}"


def _team_section(out: dict, names: list[str]) -> list[str]:
    md = ["## What the team did", "",
          "The researchers ran one after another, so the waiting time below is the whole time for one answer. Running them at "
          "the same time wasn't measured. The final answer is written from at most "
          f"{out['settings']['max_evidence']} passages, like everyone else's. The passages read are those that all its agents "
          "read together, each counted once. An answer can be sent back by the checker, by code that looks for wrong citations and numbers, "
          "or by both. Failures are counted per agent, and the team can go on after some of them. "
          "Calls, searches and passages are averages per answer."]
    work = [(name, out["costs"][name][TEAM], out["costs"][name][TEAM]["team"]) for name in names]
    md += _table(["Model", "Median wait (s)", "Model calls", "Searches", "Passages read", "Sent back by the checker", "Sent back by code",
                  "Recorded failures"], [
        [name, _num(c["median_s"]), _num(c["model_calls"]), _num(w["searches"]), _num(w["passages_read"]),
         f"{w['sent_back_by_checker']}/{c['answers']}", f"{w['sent_back_by_code']}/{c['answers']}", ", ".join(f"{agent} ({n})" for agent, n in w["failures"].items()) or "none"]
        for name, c, w in work])
    return md + [f"- {name}, {what}: {n}" for name, _, w in work for what, n in w["what_failed"].items()]


def _markdown(out: dict) -> str:
    q, names = out["questions"], list(out["models"])
    first = out["scorings"][SCORER]["average"]
    models = "1 model" if len(names) == 1 else f"{len(names)} models"
    md = ["# Is the agent worth it?", "",
          f"**{out['conclusion'][0].upper() + out['conclusion'][1:]}.** Averaged over {models}, the agent was right "
          f"{_points(first['difference'])} points compared with a single search ({first['range']} range "
          f"{_points(first['low'])} to {_points(first['high'])}, by {SCORER}).", "",
          f"{q['count']} questions, {q['repeats']} time(s) each. Question set `{q['set']}`, {q['part']} part."]
    if (expected := q["models_expected"]) and len(names) < expected:
        md += ["", f"> **Only {len(names)} of the {expected} models** that this set expects are here, so this isn't the planned average."]
    elif expected:
        md += ["", f"{len(names)} of the {expected} models that this set expects are here."]
    if (differ := out["search_differences"]):
        md += ["", "> **Search didn't always find the same passages**, although the documents and settings are the same. "
               + ". ".join(
                   f"{name}: {len({*d['from_first_model'], *d['after_a_restart']})} of {q['count']} questions "
                   f"({len(d['from_first_model'])} other than for {names[0]}, {len(d['after_a_restart'])} changed after a restart)"
                   for name, d in differ.items()) + ". The answers to them were partly written from other passages."]
    faults = sum(c["failed"].get("our own fault", 0) for by_mode in out["costs"].values() for c in by_mode.values())
    if faults:
        md += ["", f"> **{faults} answer{'s' if faults > 1 else ''} failed because of a fault in this program, not because of a "
               "model**, and count as wrong."]
    if "extras" in out:
        for extra, found in out["extras"].items():
            r = out["scorings"][SCORER]["extras"][extra]["average"]
            md += ["", f"{_extra_title(extra)}: **{found['conclusion']}** ({_points(r['difference'])} points, {r['range']} range "
                   f"{_points(r['low'])} to {_points(r['high'])}, by {SCORER})."]
    if len(out["scorings"]) == 1:
        md += ["", f"> **Nobody has read the answers yet.** This is by {SCORER} only, which can miss wrong answers."]
    if (read := out["readings"]) and read["differ"] is not None:
        settled = (f"A person settled those {read['settled']}." if read["settled"] else
                   "Nobody has settled them yet." if read["differ"] else "")
        md += ["", f"The two readings differ on {read['differ']} of {read['answers']} answers. {settled}".strip()]
    if q["part"] != "locked":
        md += ["", "> **These questions were used during development**, so this isn't the result of the fair test."]
    md += ["", "Agent minus single search:", *_conclusions(out, out, lambda s: s)]
    for extra, found in out.get("extras", {}).items():
        md += [f"{_extra_title(extra)}:", *_conclusions(out, found, lambda s, x=extra: s["extras"][x])]

    md += ["## What each approach cost", "",
           "Times are for one answer. Calls and tokens are averages per answer. An answer that failed counts as wrong. "
           "Why answers failed is further down."]
    limit = next(iter(out["models"].values()))["app_time_limit_s"]
    compared = [(name, mode, c) for name in names for mode, c in out["costs"][name].items() if mode != BARE]
    md += _table(["Model", "Approach", "Right", "Median (s)", "95th percentile (s)", "Model calls", "Prompt tokens",
                  "Answer tokens", f"Over {limit:g} s", "Errors", "Doesn't fit"], [
        [name, NAMES[mode], f"{c['right']}/{c['answers']}" if c["answers"] else "—", _num(c["median_s"]), _num(c["p95_s"]),
         _num(c["model_calls"]), _num(c["prompt_tokens"], 0), _num(c["answer_tokens"], 0), c["over_time_limit"],
         c["errors"], c["does_not_fit"]["answers"] if c["does_not_fit"] else 0] for name, mode, c in compared])
    for name, mode, c in compared:
        if (d := c["does_not_fit"]):
            md.append(f"- **{name}, {NAMES[mode].lower()}, doesn't fit** ({d['answers']} times): about "
                      f"{d['estimated_tokens']:,} tokens, against a window of {d['window']:,} with {d['answer_room']:,} kept "
                      "for the answer. It was never sent, so it is neither right nor wrong.")
        if c["asked_again"]:
            md.append(f"- **{name}:** the {NAMES[mode].lower()} was asked again for {c['asked_again']} "
                      f"answer{'s' if c['asked_again'] > 1 else ''}, because the model server had failed.")
        if c["simple_route"] is not None:
            md.append(f"- **{name}:** the agent took its simple route, one search like the single search, for "
                      f"{c['simple_route']} of {c['answers']} answers.")
        if c["first_read_s"] is not None:
            md.append(f"- **{name}, {NAMES[mode].lower()}:** the first read of the documents took {c['first_read_s']:.1f} s, "
                      f"and reading them again {_num(c['read_again_s'])} s (medians).")

    if "extras" in out:
        md += ["", *_team_section(out, names)]

    for label, s in out["scorings"].items():
        md += ["", f"## By {label}", ""]
        read = [mode for mode in NAMES if mode != BARE and any(mode in s["right"][n] for n in names)]
        md += ["Right answers:", *_table(["Model", *(NAMES[x] for x in read)], [
            [n, *(_share(s["right"][n].get(x)) for x in read)] for n in names])]
        md += _differences("Agent minus single search", s)
        for extra, result in s.get("extras", {}).items():
            md += _differences(_extra_title(extra), result)
        md += ["By question type. There are too few of each to compare the approaches:", *_table(
            ["Type", "Model", *(NAMES[x] for x in read)],
            [[kind, n, *(_share(by[n].get(x)) for x in read)] for kind, by in s["by_type"].items() for n in names])]

    bare = [(name, out["costs"][name][BARE]) for name in names if BARE in out["costs"][name]]
    if bare:
        md += ["", "## What the models already know", "",
               "The same questions without any documents. This isn't an approach, so it isn't compared with one."]
        md += _table(["Model", *out["scorings"], "Median (s)"], [
            [name, *(_share(s["right"][name].get(BARE)) for s in out["scorings"].values()), _num(c["median_s"])]
            for name, c in bare])

    every = [(name, mode, c) for name in names for mode, c in out["costs"][name].items()]
    md += ["", f"## Why answers were wrong, by {SCORER}", "",
           "The first reason for each. Where every reason starts with \"unclear\", a person should look at the answer."]
    md += _table(["Model", "Approach", "First reason", "To check by hand", "Answer line missing", "Answer line too long",
                  "Prompt may be cut", "Thinking found"], [
        [name, NAMES[mode], ", ".join(f"{k} {v}" for k, v in sorted(c["wrong_because"].items())) or "—",
         len(c["to_check_by_hand"]), c["line_missing"], c["line_too_long"], c["prompt_may_be_cut"], c["thinking_found"]]
        for name, mode, c in every])

    md += ["Why answers failed. A broken reply is empty, or not in the form that an agent needs. A failure of "
           "the server or a fault in this program isn't the model's doing.", *_table(["Model", "Approach", *(FAILURES[kind] for kind in FAILURES)], [
               [name, NAMES[mode], *(c["failed"].get(kind, 0) for kind in FAILURES)]
               for name, mode, c in every])]

    md += ["## How the conclusions are reached", "", *(f"- {rule}" for rule in (*RULES, *([TEAM_RULE] if "extras" in out else []))),
           "", "## The runs", "",
           f"- Scored with {SCORER}, label version {out['scored_with']['labels']}, at commit `{out['scored_with']['commit']}`"]
    md += [f"- {name}: `{x['name']}`, digest `{x['digest']}`, commit `{x['commit']}`" for name, x in out["models"].items()]
    if not out["search_differences"]:
        md.append("- One search per question, repeated at every start, always found the same passages for every model")
    s = out["settings"]
    md += [f"- Every approach: window {s['num_ctx']:,}, replies up to {s['answer_tokens']:,} tokens, time limit "
           f"{s['agent_timeout_s']:g} s, thinking {'on' if s['think'] else 'off'}",
           f"- Every approach that searches: answers from up to {s['top_k']} passages of {s['chunk_size']:,} characters "
           f"({s['chunk_overlap']} of them shared with the next), chosen from {s['candidate_pool']} candidates "
           f"{'with' if s['reranking'] else 'without'} the reranker. The search models ran on "
           f"{'the ' + s['search_device'] if s.get('search_device') else 'a device of their own choice'}."]
    if s.get("title_lines"):
        md.append("- Every passage starts with its document's title and year, so that search and the model can tell the editions "
                  "apart. The passage length doesn't count that line."
                  + (" Paste everything reads whole files, which already open with them."
                     if any("everything" in costs for costs in out["costs"].values()) else ""))
    md.append("")
    return "\n".join(md)
