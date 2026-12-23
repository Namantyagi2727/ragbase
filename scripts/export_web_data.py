"""
scripts/export_web_data.py — Build the public page's data files from saved results.

    python scripts/export_web_data.py            # writes web/public/data/race.json and results.json
    python scripts/export_web_data.py --check    # fails if either file is missing or out of date

race.json replays the recorded runs. It reads showcase/data/recorded_runs.json,
showcase/data/corpus.json and showcase/curation.json. Answers, passages and
timings are copied from the recordings; this script only cuts the documents
into the same passages the search used, splits answers into sentences, and
turns the agent's trace into timed steps. It stops if a recorded passage does
not match the documents exactly.

results.json holds the full benchmark question by question. It reads the saved
answers in evals/published/ and the question texts in evals/cases.jsonl.

No model, index or network is used.
"""

from __future__ import annotations

import json
import math
import random
import re
import sys
from functools import cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from langchain_text_splitters import RecursiveCharacterTextSplitter  # noqa: E402

from citations import CITE_RE, extract_citations, split_claims  # noqa: E402
from evals.dataset import load_cases  # noqa: E402
from evals.metrics import paired_comparison, percentile  # noqa: E402

DATA = ROOT / "showcase" / "data"
CURATION = ROOT / "showcase" / "curation.json"
BENCHMARK = ROOT / "evals" / "published" / "2026-10-15_llama3.2-3b.json"
OUT_DIR = ROOT / "web" / "public" / "data"

APPROACHES = [{"id": "standard", "name": "Single search", "color": "yellow"},
              {"id": "agentic", "name": "Agent", "color": "green"}]

RESAMPLES = 100_000
SEED = 20261222
NO_CLEAR_DIFFERENCE = "no clear difference"
METHOD = (f"The range is a 95% percentile interval from a paired bootstrap: we redraw the questions at random "
          f"{RESAMPLES:,} times (fixed seed {SEED}) and each time average, over the questions drawn, the share of "
          "repeats one approach got right minus the share the other got right.")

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
    """Letters and digits only, without citations, so the same sentence matches however it was cut.

    Leading digits go too, because the agent drops them from its claims as if they were list numbers.
    """
    return re.sub(r"\W+", "", CITE_RE.sub("", text).lstrip("-*•0123456789. )")).lower()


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


def build_benchmark(saved: dict) -> dict:
    """The full test in a few figures. A question counts as correct when most of its repeats were."""
    rows = [{**a, "keyword_correct": a["correct"]} for a in saved["answers"]]
    pairs = paired_comparison(rows, "agentic", "standard")

    return {"source": str(BENCHMARK.relative_to(ROOT)), "date": saved["date"], "model": saved["model"],
            "questions": len({r["case_id"] for r in rows}), "repeats": len({r["repeat"] for r in rows}),
            "same": len(pairs["ties_both_right"]) + len(pairs["ties_both_wrong"]),
            "onlyAgentCorrect": len(pairs["wins"]), "onlySearchCorrect": len(pairs["losses"]),
            "approaches": {a["id"]: figures([r for r in rows if r["mode"] == a["id"]]) for a in APPROACHES}}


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
            "benchmark": {**build_benchmark(json.loads(BENCHMARK.read_text())),
                          "verdict": build_results()["results"][0]["comparisons"][0]["verdict"]},
            "approaches": APPROACHES, "documents": documents, "questions": questions}


def difference_range(differences: list[float]) -> tuple[float, float]:
    """95% range for the mean of per-question differences: a bootstrap over questions."""
    rng = random.Random(SEED)
    count = len(differences)
    means = [math.fsum(rng.choices(differences, k=count)) / count for _ in range(RESAMPLES)]
    return percentile(means, 2.5) + 0.0, percentile(means, 97.5) + 0.0  # + 0.0 turns -0.0 into 0.0


def verdict(low: float, high: float, approach: str, against: str) -> str:
    """The only place that may name a winner, and only when the range leaves out zero."""
    if low <= 0 <= high:
        return NO_CLEAR_DIFFERENCE
    return f"{approach if low > 0 else against} was right more often"


def build_result(saved: dict, source: str) -> dict:
    """One benchmark run of one model, question by question."""
    ids = [a["id"] for a in APPROACHES]
    names = {a["id"]: a["name"] for a in APPROACHES}
    rows = [{**a, "keyword_correct": a["correct"]} for a in saved["answers"] if a["mode"] in ids]
    repeats = {r["repeat"] for r in rows}
    by_question: dict[str, dict[str, list[dict]]] = {}
    for row in rows:
        by_question.setdefault(row["case_id"], {i: [] for i in ids})[row["mode"]].append(row)
    for cid, runs in by_question.items():
        if any(sorted(r["repeat"] for r in runs[i]) != sorted(repeats) for i in ids):
            raise ValueError(f"{cid} does not have one answer per approach and repeat")

    def compare(approach: str, against: str) -> dict:
        pairs = paired_comparison(rows, approach, against)
        differences = [(sum(r["correct"] for r in runs[approach]) - sum(r["correct"] for r in runs[against]))
                       / len(repeats) for runs in by_question.values()]
        low, high = difference_range(differences)
        return {"approach": approach, "against": against,
                "same": len(pairs["ties_both_right"]) + len(pairs["ties_both_wrong"]),
                "onlyApproachCorrect": len(pairs["wins"]), "onlyAgainstCorrect": len(pairs["losses"]),
                "difference": round(math.fsum(differences) / len(differences), 3) + 0.0, "low": low, "high": high,
                "verdict": verdict(low, high, names[approach], names[against])}

    cases = [c for c in load_cases(labels=saved["scoring"]["labels"]) if c.id in by_question]
    if len(cases) != len(by_question):
        raise ValueError(f"unknown questions: {sorted(set(by_question) - {c.id for c in cases})}")
    return {"source": source, "date": saved["date"],
            "model": saved["model"], "modelDigest": saved["model_digest"], "scoring": saved["scoring"],
            "repeats": len(repeats),
            "approaches": {i: figures([r for r in rows if r["mode"] == i]) for i in ids},
            "comparisons": [compare(i, ids[0]) for i in ids[1:]],
            "questions": [{"id": c.id, "category": c.category, "question": c.question,
                           "approaches": {i: figures(by_question[c.id][i]) for i in ids}} for c in cases]}


@cache
def build_results() -> dict:
    """The full benchmark. `results` has one entry per run, so more models are more entries."""
    saved = json.loads(BENCHMARK.read_text())
    return {"method": METHOD, "approaches": APPROACHES,
            "results": [build_result(saved, str(BENCHMARK.relative_to(ROOT)))]}


def render(data: dict) -> str:
    return json.dumps(data, indent=1, ensure_ascii=False) + "\n"


def main() -> int:
    files = {"race.json": render(build()), "results.json": render(build_results())}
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
