"""
scripts/export_web_data.py — Build the public page's data files from saved results.

    python scripts/export_web_data.py            # writes fair.json, race.json and results.json in web/public/data/
    python scripts/export_web_data.py --check    # fails if one of them is missing or out of date

fair.json has the scores and times of the fair test, from evals/published/. Its questions aren't published.

race.json replays the recorded runs. It reads showcase/data/recorded_runs.json,
showcase/data/corpus.json and showcase/curation.json. Answers, passages and
timings are copied from the recordings; this script only cuts the documents
into the same passages the search used, splits answers into sentences, and
turns the agent's trace into timed steps. It stops if a recorded passage does
not match the documents exactly.

results.json holds the full benchmark question by question. It reads the saved
answers and the two readings of them in evals/published/, and the question
texts in evals/cases.jsonl. evals/readings.py does the scoring.

No model, index or network is used.
"""

from __future__ import annotations

import json
import re
import sys
from functools import cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from langchain_text_splitters import RecursiveCharacterTextSplitter  # noqa: E402

from citations import CITE_RE, extract_citations, split_claims, strip_list_marker  # noqa: E402
from evals import readings as rd  # noqa: E402
from evals.dataset import load_cases  # noqa: E402
from evals.metrics import percentile  # noqa: E402

DATA = ROOT / "showcase" / "data"
CURATION = ROOT / "showcase" / "curation.json"
FAIR_TEST = ROOT / "evals" / "published" / "2026-12-29_fair-test.json"
OUT_DIR = ROOT / "web" / "public" / "data"

APPROACHES = [{"id": "standard", "name": "Single search", "color": "yellow"},
              {"id": "agentic", "name": "Agent", "color": "green"}]

FAIR_COLORS = {"standard": "yellow", "agentic": "green", "team": "blue", "everything": "pink"}
COMPARISONS = {"agent_vs_search": "agentVsSearch", "team_vs_search": "teamVsSearch", "team_vs_agent": "teamVsAgent"}

# The page shows one scoring: the first reading, with partly right ("mixed") answers counted as wrong.
SHOWN = ("reading_1", False)
CLEAR_P = 0.05
METHOD = (f"The range is a 95% percentile interval from a paired bootstrap: we redraw the questions at random "
          f"{rd.RESAMPLES:,} times (fixed seed {rd.SEED}) and each time average, over the questions drawn, the share of "
          "repeats one approach got right minus the share the other got right. A gap is clear only when, in both "
          f"readings, the range leaves out zero on the same side and the exact test gives less than {CLEAR_P}.")

# A sentence ends at . ! or ? (and a closing quote), and keeps citations that follow it:
# "... age 21. [1] [2, 3]"
_SENTENCE_END = re.compile(rf"[.!?][\"”']?(?:\s*{CITE_RE.pattern})*(?=\s|$)")
_NOT_IN_EVIDENCE = re.compile(r"\s*\(not in cited evidence: ([^)]*)\)$")

_SPELLINGS = {"it": "IT", "faq": "FAQ", "brightline": "Brightline"}


def document_title(filename: str) -> str:
    title = " ".join(_SPELLINGS.get(w, w) for w in Path(filename).stem.split("_"))
    return title[0].upper() + title[1:]


def split_sentences(paragraph: str) -> list[str]:
    parts, start = [], 0
    for match in _SENTENCE_END.finditer(paragraph):
        parts.append(paragraph[start:match.end()].strip())
        start = match.end()
    parts.append(paragraph[start:].strip())
    return [p for p in parts if p]


def _plain(text: str) -> str:
    """Letters and digits only, without citations or list markers, so the same sentence matches however it was cut."""
    return re.sub(r"\W+", "", strip_list_marker(CITE_RE.sub("", text))).lower()


def confirmed_claims(answer: str, check: dict) -> set[str]:
    """The claims the recorded check confirmed, before its doubts are taken out.

    The recording lists the claims the check doubted and only counts the ones it
    confirmed. It took the claims in order up to a limit and gave each one
    exactly one outcome, so the outcomes belong to the first claims and any
    claims left over were never checked.
    """
    if check.get("llm_status") != "completed" or check.get("grounding") == "skipped":  # skipped: a refusal
        return set()
    absent = set(check.get("absence_claims") or [])
    body = "\n".join(line for line in answer.split("\n") if not line.strip().startswith(">"))
    claims = [c for c in split_claims(body) if c not in absent]
    reached = (check["claims_verified"] + len(check.get("unsupported_claims") or [])
               + len(check.get("unverified_claims") or []))
    if len(claims) != check["claims_checked"] or reached > len(claims):
        raise ValueError(f"the recorded check covers {check['claims_checked']} claims, the answer has {len(claims)}")
    return {_plain(c) for c in claims[:reached]} - {_plain(c) for c in claims[reached:]}


def build_documents(corpus: dict, chunk_size: int, chunk_overlap: int) -> tuple[list[dict], dict]:
    """Documents with passage positions, and a lookup from (source, passage text) to passage ID."""
    splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap,
                                              separators=["\n\n", "\n", ". ", " ", ""])
    documents, lookup = [], {}
    for number, doc in enumerate(corpus["documents"]):
        text, passages = "", []
        for section in doc["sections"]:
            offset = len(text) + (2 if text else 0)
            text += ("\n\n" if text else "") + section["text"]
            earliest = 0
            for piece in splitter.split_text(section["text"]):
                at = section["text"].index(piece, earliest)
                # The next passage can only reach back this far, so a short one isn't found too early.
                earliest = max(at + 1, at + len(piece) - chunk_overlap)
                pid = f"{number}.{len(passages)}"
                passages.append({"id": pid, "start": offset + at, "end": offset + at + len(piece)})
                lookup[(doc["source"], piece)] = pid
        documents.append({"id": doc["source"], "title": document_title(doc["source"]),
                          "text": text, "passages": passages})
    return documents, lookup


def build_sentences(view: dict, passage_of: dict[str, str]) -> tuple[list[dict], list[str]]:
    """The recorded answer as sentences, plus the notes the agent appended to it."""
    # A failed run ends with an error message, and any check belongs to an earlier draft.
    check = {} if view.get("status") == "failed" else view.get("verification") or {}
    confirmed = confirmed_claims(view["answer"], check)
    doubted: dict[str, list[str]] = {}
    for key in ("unsupported_claims", "unverified_claims", "absence_claims"):
        for claim in check.get(key) or []:
            doubted.setdefault(_plain(claim), [])
    for claim in check.get("numeric_mismatches") or []:
        figures = _NOT_IN_EVIDENCE.search(claim)
        found = [f.strip() for f in figures.group(1).split(",")] if figures else []
        doubted.setdefault(_plain(_NOT_IN_EVIDENCE.sub("", claim)), []).extend(found)

    sentences, notes, matched = [], [], set()
    for paragraph in filter(None, (p.strip() for p in view["answer"].split("\n"))):
        if paragraph.startswith(">"):
            notes.append(paragraph.lstrip("> ").strip())
            continue
        for position, text in enumerate(split_sentences(paragraph)):
            key = _plain(text)
            item = {"text": text, "cites": [passage_of[i] for i in extract_citations(text) if i in passage_of],
                    "check": "unconfirmed" if key in doubted else "confirmed" if key in confirmed else "none"}
            if position == 0 and sentences:
                item["newParagraph"] = True
            if doubted.get(key):
                item["missing"] = doubted[key]
            matched.add(key)
            sentences.append(item)
    if set(doubted) - matched:
        raise ValueError(f"claims that match no sentence: {sorted(set(doubted) - matched)}")
    return sentences, notes


def build_steps(view: dict, passage_of: dict[str, str]) -> list[dict]:
    """The run as steps with a start and an end, in recorded seconds.

    A single search has no trace, only a total time, so it is one step.
    """
    if not view["trace"]:
        return [{"start": 0.0, "end": view["metrics"]["latency_s"], "kind": "search and write",
                 "searches": [{"documents": [], "new": len(passage_of)}], "found": list(passage_of.values())}]
    steps, start, written, checked = [], 0.0, 0, 0
    for event in view["trace"]:
        node, data, end = event["node"], event["data"], event["elapsed_s"]
        step = {"start": start, "end": end}
        if node == "plan":
            step["kind"] = "plan"
        elif node == "retrieve" and "searches" in data:
            step.update(kind="search", searches=[{"documents": s["sources"], "new": s["new"]} for s in data["searches"]],
                        found=[passage_of[i] for i in data["added"]])
        elif node == "retrieve":  # simple route: this one step both searches and writes
            step.update(kind="search and write", searches=[{"documents": [], "new": data["evidence"]}],
                        found=list(passage_of.values()))
        elif node == "synthesize":
            written += 1
            step["kind"] = "write" if written == 1 else "rewrite"
        elif node == "verify":
            checked += 1
            step["kind"] = "check" if checked == 1 else "check again"
        elif node in ("refine", "answer", "finalize"):  # bookkeeping, under 2 ms in every recording
            start = end
            continue
        else:
            raise ValueError(f"unknown step in the trace: {node}")
        steps.append(step)
        start = end
    return steps


def build_run(view: dict, lookup: dict) -> dict:
    passage_of = {}
    for e in view["evidence"]:
        if (e["source"], e["text"]) not in lookup:
            raise ValueError(f"recorded passage {e['eid']} from {e['source']} does not match the documents")
        passage_of[e["eid"]] = lookup[(e["source"], e["text"])]
    sentences, notes = build_sentences(view, passage_of)
    return {"seconds": view["metrics"]["latency_s"], "modelCalls": view["metrics"]["llm_calls"],
            "searches": view["metrics"]["retrieval_calls"], "found": list(passage_of.values()),
            "used": [passage_of[i] for i in view["cited_ids"]], "steps": build_steps(view, passage_of),
            "sentences": sentences, "notes": notes}


def figures(answers: list[dict]) -> dict:
    return {"answers": len(answers), "correct": sum(r["correct"] for r in answers),
            "medianSeconds": percentile([r["seconds"] for r in answers], 50),
            "modelCalls": round(sum(r["model_calls"] for r in answers) / len(answers), 1)}


def build_benchmark(result: dict) -> dict:
    """The full test in a few figures, for the sentence at the top of the race view."""
    kept = ("source", "date", "model", "repeats", "approaches", "verdict")
    return {"questions": len(result["questions"]), **{key: result[key] for key in kept}}


def build() -> dict:
    recorded = json.loads((DATA / "recorded_runs.json").read_text())
    corpus = json.loads((DATA / "corpus.json").read_text())
    curation = json.loads(CURATION.read_text())
    prov = recorded["provenance"]
    documents, lookup = build_documents(corpus, prov["retrieval"]["chunk_size"], prov["retrieval"]["chunk_overlap"])
    curated = {q["case_id"]: q for q in curation["questions"]}
    by_id = {q["case_id"]: q for q in recorded["questions"]}
    if sorted(curation["page_order"]) != sorted(by_id):
        raise ValueError("page_order in curation.json must list every recorded question once")
    questions = [{"id": cid, "title": curated[cid]["title"], "question": by_id[cid]["question"],
                  "checkedAnswer": by_id[cid]["reference_answer"], "takeaway": curated[cid]["takeaway"],
                  "runs": {a["id"]: build_run(by_id[cid]["runs"][a["id"]], lookup) for a in APPROACHES}}
                 for cid in curation["page_order"]]
    return {"recorded": {"date": prov["recorded_at"][:10], "model": prov["model"], "commit": prov["git_commit"],
                         "machine": "one Apple Silicon Mac"},
            "benchmark": build_benchmark(build_results()["results"][0]),
            "approaches": APPROACHES, "documents": documents, "questions": questions}


def verdict(scorings: list[dict], approach: str = "agentic", against: str = "standard") -> dict:
    """The only place that may name a winner. The keyword check has no say, because it passes some wrong answers.

    With partly right answers counted one way, a gap is clear when both readings' ranges leave out zero on the same
    side and their exact tests give less than 0.05. There is a winner when that holds for at least one way of counting
    them, and no reading points the other way under either.
    """
    readings = [s for s in scorings if s["mixed_counts"] is not None]

    def clear(mixed_counts: bool) -> str | None:
        pair = [s for s in readings if s["mixed_counts"] is mixed_counts]
        if {s["scored_by"] for s in pair} != set(rd.READING_IDS):
            raise ValueError("a verdict needs both readings")
        if any(s["p"] is None or s["p"] >= CLEAR_P for s in pair):  # None: no question separates the two
            return None
        return approach if all(s["low"] > 0 for s in pair) else against if all(s["high"] < 0 for s in pair) else None

    as_wrong, as_right = clear(False), clear(True)
    ahead = {approach if s["difference"] > 0 else against for s in readings if s["difference"]}
    winner = next(iter(ahead)) if len(ahead) == 1 and (as_wrong or as_right) else None
    return {"winner": winner, "clearIfPartlyRightIsWrong": as_wrong, "clearIfPartlyRightIsRight": as_right}


def build_result(saved: dict, readings: dict, scorings: list[dict]) -> dict:
    """One benchmark run of one model, question by question. `scorings` is what evals.readings.summary() returns."""
    ids = [a["id"] for a in APPROACHES]
    answers = {(a["case_id"], a["mode"], a["repeat"]): a for a in saved["answers"] if a["mode"] in ids}
    marks = {(a["case_id"], run["mode"], run["repeat"]): {reading: a[reading]["mark"] for reading in rd.READING_IDS}
             for a in readings["answers"] for run in a["runs"]}
    if sorted(marks) != sorted(answers):
        raise ValueError("the readings do not mark every answer once")
    correct = {(r["case_id"], r["mode"], r["repeat"]): r["correct"] for r in rd.reading_rows(readings, *SHOWN)}
    rows = [{**answer, **marks[key], "keywords": answer["correct"], "correct": correct[key]}
            for key, answer in answers.items()]

    repeats = {r["repeat"] for r in rows}
    by_question: dict[str, dict[str, list[dict]]] = {}
    for row in rows:
        by_question.setdefault(row["case_id"], {i: [] for i in ids})[row["mode"]].append(row)
    for cid, runs in by_question.items():
        if any(sorted(r["repeat"] for r in runs[i]) != sorted(repeats) for i in ids):
            raise ValueError(f"{cid} does not have one answer per approach and repeat")
    cases = [c for c in load_cases(labels=saved["scoring"]["labels"]) if c.id in by_question]
    if len(cases) != len(by_question):
        raise ValueError(f"unknown questions: {sorted(set(by_question) - {c.id for c in cases})}")

    totals = {i: figures([r for r in rows if r["mode"] == i]) for i in ids}
    shown = next(s for s in scorings if (s["scored_by"], s["mixed_counts"]) == SHOWN)
    if shown["right"] != {i: totals[i]["correct"] for i in ids}:
        raise ValueError("the scorings do not belong to these answers")

    def page_order(scoring: dict) -> tuple:
        """The keyword check, then the readings with partly right answers counted as wrong, then as right."""
        return scoring["mixed_counts"] is not None, bool(scoring["mixed_counts"]), scoring["scored_by"]

    def tallies(runs: list[dict]) -> dict:
        """How each way of scoring marked one question's runs."""
        return {"keywords": {"right": sum(r["keywords"] for r in runs), "mixed": 0,
                             "wrong": sum(not r["keywords"] for r in runs)},
                **{reading: {mark: sum(r[reading] == mark for r in runs) for mark in ("right", "mixed", "wrong")}
                   for reading in rd.READING_IDS}}

    return {"source": str(rd.ANSWERS.relative_to(ROOT)), "readingsSource": str(rd.READINGS.relative_to(ROOT)),
            "date": saved["date"], "model": saved["model"], "modelDigest": saved["model_digest"],
            "keywordCheck": {"labels": saved["scoring"]["labels"], "scorer": saved["scoring"]["scorer"]},
            "readingsDate": readings["read_on"],
            "repeats": len(repeats), "approaches": totals, "verdict": verdict(scorings),
            "scorings": [{"scoredBy": s["scored_by"],
                          "partlyRightCounts": {None: None, True: "right", False: "wrong"}[s["mixed_counts"]],
                          "shown": s is shown, "answers": s["answers"], "right": {i: s["right"][i] for i in ids},
                          "difference": round(s["difference"], 3) + 0.0, "low": s["low"], "high": s["high"],
                          "p": s["p"]} for s in sorted(scorings, key=page_order)],
            "keywordsPassedWrong": {i: sum(r["mode"] == i and r["keywords"] and
                                           all(r[reading] == "wrong" for reading in rd.READING_IDS) for r in rows)
                                    for i in ids},
            "questions": [{"id": c.id, "category": c.category, "question": c.question,
                           "approaches": {i: {**figures(by_question[c.id][i]), "marks": tallies(by_question[c.id][i])}
                                          for i in ids}} for c in cases]}


@cache
def build_results() -> dict:
    """The full benchmark. `results` has one entry per run, so more models are more entries."""
    saved, readings = json.loads(rd.ANSWERS.read_text()), json.loads(rd.READINGS.read_text())
    return {"method": METHOD, "approaches": APPROACHES, "results": [build_result(saved, readings, rd.summary())]}


def fair_part(part: dict) -> dict:
    """The full or the small fair test: right answers by every scoring, the averages over the models, and the waits."""
    return {
        "questions": part["questions"],
        "scorings": [{
            "scoredBy": s["scored_by"], "partlyRightCounts": s["partly_right_counts"], "right": s["right"],
            **{new: {key: s[old]["average"][key] for key in ("difference", "low", "high", "conclusion")}
               for old, new in COMPARISONS.items()},
        } for s in part["scorings"]],
        "medianSeconds": {model: {a: cost["median_s"] for a, cost in costs.items() if "median_s" in cost}
                          for model, costs in part["costs"].items()},
    }


def build_fair() -> dict:
    """The fair test, without a question or an answer."""
    saved = json.loads(FAIR_TEST.read_text())
    return {"source": str(FAIR_TEST.relative_to(ROOT)),
            "approaches": [{"id": a, "name": name, "color": FAIR_COLORS[a]} for a, name in saved["approaches"].items()],
            "models": [{"id": model, "name": m["name"]} for model, m in saved["models"].items()],
            "full": fair_part(saved["main"]), "small": fair_part(saved["small"])}


def render(data: dict) -> str:
    return json.dumps(data, indent=1, ensure_ascii=False) + "\n"


def main() -> int:
    files = {"fair.json": render(build_fair()), "race.json": render(build()), "results.json": render(build_results())}
    if "--check" in sys.argv[1:]:
        stale = [name for name, text in files.items()
                 if not (OUT_DIR / name).exists() or (OUT_DIR / name).read_text() != text]
        if stale:
            print(f"Out of date: {', '.join(stale)}. Run: python scripts/export_web_data.py", file=sys.stderr)
        return 1 if stale else 0
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for name, text in files.items():
        (OUT_DIR / name).write_text(text)
        print(f"Wrote {OUT_DIR / name} ({len(text) // 1024} KB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
