"""
evals/fair_report.py — The report of the fair test, made from saved records only.

    python -m evals fair-report --run llama=DIR --run qwen=DIR --run gemma=DIR --out DIR \
        [--locked-file PATH] [--key KEY.json --marks NAME=MARKS.json ... [--settled MARKS.json]]

One run per model, all on the same questions. The main result is how much more often the agent is
right than a single search, averaged over the models. RULES says how a conclusion is reached.
conclude() decides it for one scoring, and agree() words it.
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Iterable, Optional

import numpy as np

from evals import blind
from evals import metrics as m
from evals.report import load_rows, run_cases

AGENT, SEARCH, BARE = "agentic", "standard", "no_documents"
NAMES = {SEARCH: "Single search", AGENT: "Agent", "everything": "Paste everything", BARE: "No documents"}
RESAMPLES = 100_000
SEED = 20261223
LEVEL = 0.05                # shared out equally over the models for their own results
WORTH = 0.10                # a gain of 10 points
SCORER = "scoring 2.0"
NOT_SHOWN = "not shown"
DEPENDS = "depends on the scoring"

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
    "An answer that takes longer than the time limit counts as wrong and isn't asked again. An agent that runs out of "
    "time while improving an answer also counts as wrong, although it had a first version.",
    "A prompt too long for the window counts as a wrong answer. A lost connection or an error from the model server "
    "stops the run, and the answer is asked again. It only counts as wrong if the same answer fails the same way again "
    "while the server works.",
]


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


def compare(right: dict, names: list[str], questions: list[str], repeats: int) -> dict:
    """The agent against a single search: averaged over the models, and for each model."""
    units = {name: {q: sum(right[name, AGENT, q, n] - right[name, SEARCH, q, n] for n in range(1, repeats + 1))
                    for q in questions} for name in names}
    total = {q: sum(units[name][q] for name in names) for q in questions}
    return {"average": _result(total, repeats * len(names), LEVEL),
            "models": {name: _result(units[name], repeats, LEVEL / len(names)) for name in names}}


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


def _mean(values: Iterable) -> Optional[float]:
    kept = [v for v in values if v is not None]
    return sum(kept) / len(kept) if kept else None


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
        "asked_again": sum(bool(r.get("failed_attempts")) for r in answers),
        "prompt_may_be_cut": sum(bool(r["prompt_may_be_cut"]) for r in answers),
        "thinking_found": sum(bool(r["thinking_found"]) for r in answers),
        "wrong_because": dict(Counter(r["score_reason"].split(":")[0] for r in answers if not r["keyword_correct"])),
        "to_check_by_hand": [r["case_id"] for r in answers if r["score_unclear"]],
        "first_read_s": m.percentile([v for r in reread if (v := r["calls"][0].get("prompt_s")) is not None], 50),
        "read_again_s": m.percentile([v for r in reread if (v := r["reread"].get("prompt_s")) is not None], 50),
        "does_not_fit": {"answers": len(unfit), "estimated_tokens": max(r["estimated_tokens"] for r in unfit),
                         "window": unfit[0]["window"], "answer_room": unfit[0]["answer_room"]} if unfit else None,
    }


def _readings(key_file: Optional[str], marks_files: list[tuple[str, str]], settled_file: Optional[str]) -> tuple:
    """The key, {reader: marks}, and how many answers were read, marked differently and settled by a person."""
    if not marks_files and not settled_file:
        return {}, {}, None
    if not key_file:
        raise ValueError("marks need the key file that was written with the answers (--key)")
    key = json.loads(Path(key_file).read_text())
    if not {AGENT, SEARCH} <= set(key["modes"]):
        raise ValueError(f"the marks must cover both {SEARCH} and {AGENT}")
    readings: dict[str, dict] = {}
    for reader, path in marks_files:
        if reader in readings or reader == "settled":
            raise ValueError(f"two marks files are called {reader}")
        readings[reader] = blind.load_marks(path, key["answers"])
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
    names = list(metas)
    cfg, questions = metas[names[0]]["config"], metas[names[0]]["cases"]
    category = {r["case_id"]: r["category"] for r in rows[names[0]]}

    scorings = {SCORER: {(name, r["mode"], r["case_id"], r["repeat"]): bool(r["keyword_correct"])
                         for name in names for r in rows[name] if r.get("status") != "does_not_fit"}}
    key, readings, counts = _readings(key_file, list(marks_files), settled_file)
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

    def overall(pick) -> str:
        return agree([pick(r)["parts"] for r in results.values()])

    out = {
        "questions": {"set": cfg["question_set"], "part": cfg["part"], "count": len(questions), "repeats": cfg["repeats"]},
        "conclusion": overall(lambda r: r["average"]),
        "model_conclusions": {name: overall(lambda r, n=name: r["models"][n]) for name in names},
        "models": {name: {**metas[name]["environment"]["model"], "commit": metas[name]["environment"]["git_commit"],
                          "app_time_limit_s": metas[name]["app_time_limit_s"]} for name in names},
        "settings": {k: v for k, v in cfg.items() if k not in _OWN},
        "costs": {name: {mode: _costs([r for r in rows[name] if r["mode"] == mode])
                         for mode in NAMES if mode in metas[name]["config"]["modes"]} for name in names},
        "readings": counts,
        "scorings": results,
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "fair_report.json").write_text(json.dumps(out, indent=1) + "\n")
    (out_dir / "fair_report.md").write_text(_markdown(out))
    return out


def export_blind(runs: list[tuple[str, Path]], out_dir: Path, key_dir: Path, modes: list[str], labels: str = "1.0",
                 locked_file: Optional[str] = None) -> int:
    metas, rows = load(runs, labels, locked_file)
    first = next(iter(metas.values()))
    if first["config"]["part"] == "locked":
        for folder in (out_dir, key_dir):
            blind.check_private(folder)
    return blind.export(rows, run_cases(first, labels, locked_file=locked_file), modes, out_dir, key_dir)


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


def _markdown(out: dict) -> str:
    q, names = out["questions"], list(out["models"])
    first = out["scorings"][SCORER]["average"]
    models = "1 model" if len(names) == 1 else f"{len(names)} models"
    md = ["# Is the agent worth it?", "",
          f"**{out['conclusion'][0].upper() + out['conclusion'][1:]}.** Averaged over {models}, the agent was right "
          f"{_points(first['difference'])} points compared with a single search ({first['range']} range "
          f"{_points(first['low'])} to {_points(first['high'])}, by {SCORER}).", "",
          f"{q['count']} questions, {q['repeats']} time(s) each. Question set `{q['set']}`, {q['part']} part."]
    if len(out["scorings"]) == 1:
        md += ["", f"> **Nobody has read the answers yet.** This is by {SCORER} only, which can miss wrong answers."]
    if (read := out["readings"]) and read["differ"] is not None:
        settled = (f"A person settled those {read['settled']}." if read["settled"] else
                   "Nobody has settled them yet." if read["differ"] else "")
        md += ["", f"The two readings differ on {read['differ']} of {read['answers']} answers. {settled}".strip()]
    if q["part"] != "locked":
        md += ["", "> **These questions were used during development**, so this isn't the result of the fair test."]
    md += _table(["Conclusion", *out["scorings"], "Overall"], [
        ["Average over the models", *(s["average"]["conclusion"] for s in out["scorings"].values()), out["conclusion"]],
        *([name, *(s["models"][name]["conclusion"] for s in out["scorings"].values()), out["model_conclusions"][name]]
          for name in names)])

    md += ["## What each approach cost", "",
           "Times are for one answer. Calls and tokens are averages per answer. An answer that failed counts as wrong. "
           "Errors include prompts that were too long to send."]
    limit = next(iter(out["models"].values()))["app_time_limit_s"]
    compared = [(name, mode, c) for name in names for mode, c in out["costs"][name].items() if mode != BARE]
    md += _table(["Model", "Approach", "Right", "Median (s)", "95th percentile (s)", "Model calls", "Prompt tokens",
                  "Answer tokens", f"Over {limit:g} s", "Errors", "Prompt too long", "Doesn't fit"], [
        [name, NAMES[mode], f"{c['right']}/{c['answers']}" if c["answers"] else "—", _num(c["median_s"]), _num(c["p95_s"]),
         _num(c["model_calls"]), _num(c["prompt_tokens"], 0), _num(c["answer_tokens"], 0), c["over_time_limit"],
         c["errors"], c["prompt_too_long"], c["does_not_fit"]["answers"] if c["does_not_fit"] else 0] for name, mode, c in compared])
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

    for label, s in out["scorings"].items():
        md += ["", f"## By {label}", ""]
        read = [mode for mode in NAMES if mode != BARE and any(mode in s["right"][n] for n in names)]
        md += ["Right answers:", *_table(["Model", *(NAMES[x] for x in read)], [
            [n, *(_share(s["right"][n].get(x)) for x in read)] for n in names])]
        md += ["Agent minus single search, in points:", *_table(
            ["", "Difference", "Range", "Questions won / lost", "Exact test", "Conclusion"],
            [[who, _points(r["difference"]), f"{r['range']}: {_points(r['low'])} to {_points(r['high'])}",
              f"{len(r['wins'])} / {len(r['losses'])}", f"{r['exact_test_p']:.3f}", r["conclusion"]]
             for who, r in (("Average over the models", s["average"]), *s["models"].items())])]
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

    md += ["## How the conclusions are reached", "", *(f"- {rule}" for rule in RULES),
           "", "## The runs", ""]
    md += [f"- {name}: `{x['name']}`, digest `{x['digest']}`, commit `{x['commit']}`" for name, x in out["models"].items()]
    s = out["settings"]
    md += [f"- Every approach: up to {s['top_k']} passages of {s['chunk_size']} characters, window {s['num_ctx']:,}, replies up to "
           f"{s['answer_tokens']:,} tokens, time limit {s['agent_timeout_s']:g} s, thinking {'on' if s['think'] else 'off'}", ""]
    return "\n".join(md)
