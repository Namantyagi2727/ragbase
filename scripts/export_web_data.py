"""
scripts/export_web_data.py — Build the public page's data file from the recorded runs.

    python scripts/export_web_data.py            # writes web/public/data/race.json
    python scripts/export_web_data.py --check    # fails if that file is out of date

Reads showcase/data/recorded_runs.json, showcase/data/corpus.json,
showcase/curation.json and the saved benchmark answers in evals/published/. No model, index or network is used. Answers, passages
and timings are copied from the recordings; this script only cuts the documents
into the same passages the search used, splits answers into sentences, and
turns the agent's trace into timed steps. It stops if a recorded passage does
not match the documents exactly.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from langchain_text_splitters import RecursiveCharacterTextSplitter  # noqa: E402

from citations import CITE_RE, extract_citations  # noqa: E402
from evals.metrics import paired_comparison, percentile  # noqa: E402

DATA = ROOT / "showcase" / "data"
CURATION = ROOT / "showcase" / "curation.json"
BENCHMARK = ROOT / "evals" / "published" / "2026-10-15_llama3.2-3b.json"
OUT = ROOT / "web" / "public" / "data" / "race.json"

APPROACHES = [{"id": "standard", "name": "Single search", "color": "yellow"},
              {"id": "agentic", "name": "Agent", "color": "green"}]

# A sentence ends at . ! or ? (and a closing quote), and keeps a citation that follows it: "... age 21. [1]"
_SENTENCE_END = re.compile(r"[.!?][\"”']?(?:\s*\[\d+(?:,\s*\d+)*\])?(?=\s|$)")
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
    """Letters and digits only, without citations, so the same sentence matches however it was cut."""
    return re.sub(r"\W+", "", CITE_RE.sub("", text)).lower()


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
            cursor = 0
            for piece in splitter.split_text(section["text"]):
                at = section["text"].index(piece, cursor)
                cursor = at + 1
                pid = f"{number}.{len(passages)}"
                passages.append({"id": pid, "start": offset + at, "end": offset + at + len(piece)})
                lookup[(doc["source"], piece)] = pid
        documents.append({"id": doc["source"], "title": document_title(doc["source"]),
                          "text": text, "passages": passages})
    return documents, lookup


def build_sentences(view: dict, passage_of: dict[str, str]) -> tuple[list[dict], list[str]]:
    """The recorded answer as sentences, plus the notes the agent appended to it."""
    check = view.get("verification") or {}
    doubted: dict[str, list[str]] = {}
    for key in ("unsupported_claims", "unverified_claims", "absence_claims"):
        for claim in check.get(key) or []:
            doubted.setdefault(_plain(claim), [])
    for claim in check.get("numeric_mismatches") or []:
        figures = _NOT_IN_EVIDENCE.search(claim)
        found = [f.strip() for f in figures.group(1).split(",")] if figures else []
        doubted.setdefault(_plain(_NOT_IN_EVIDENCE.sub("", claim)), []).extend(found)
    checked = check.get("llm_status") == "completed"

    sentences, notes, matched = [], [], set()
    for paragraph in filter(None, (p.strip() for p in view["answer"].split("\n"))):
        if paragraph.startswith(">"):
            notes.append(paragraph.lstrip("> ").strip())
            continue
        for position, text in enumerate(split_sentences(paragraph)):
            key = _plain(text)
            item = {"text": text, "cites": [passage_of[i] for i in extract_citations(text) if i in passage_of],
                    "check": "none" if not checked else "unconfirmed" if key in doubted else "confirmed"}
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
    passage_of = {e["eid"]: lookup[(e["source"], e["text"])] for e in view["evidence"]}
    sentences, notes = build_sentences(view, passage_of)
    return {"seconds": view["metrics"]["latency_s"], "modelCalls": view["metrics"]["llm_calls"],
            "searches": view["metrics"]["retrieval_calls"], "found": list(passage_of.values()),
            "used": [passage_of[i] for i in view["cited_ids"]], "steps": build_steps(view, passage_of),
            "sentences": sentences, "notes": notes}


def build_benchmark(saved: dict) -> dict:
    """The full test in a few figures. A question counts as correct when most of its repeats were."""
    rows = [{**a, "keyword_correct": a["correct"]} for a in saved["answers"]]
    pairs = paired_comparison(rows, "agentic", "standard")

    def figures(mode: str) -> dict:
        mine = [r for r in rows if r["mode"] == mode]
        return {"answers": len(mine), "correct": sum(r["correct"] for r in mine),
                "medianSeconds": percentile([r["seconds"] for r in mine], 50),
                "modelCalls": round(sum(r["model_calls"] for r in mine) / len(mine), 1)}

    return {"source": str(BENCHMARK.relative_to(ROOT)), "date": saved["date"], "model": saved["model"],
            "questions": len({r["case_id"] for r in rows}), "repeats": len({r["repeat"] for r in rows}),
            "same": len(pairs["ties_both_right"]) + len(pairs["ties_both_wrong"]),
            "onlyAgentCorrect": len(pairs["wins"]), "onlySearchCorrect": len(pairs["losses"]),
            "approaches": {a["id"]: figures(a["id"]) for a in APPROACHES}}


def build() -> dict:
    recorded = json.loads((DATA / "recorded_runs.json").read_text())
    corpus = json.loads((DATA / "corpus.json").read_text())
    curation = json.loads(CURATION.read_text())
    prov = recorded["provenance"]
    documents, lookup = build_documents(corpus, prov["retrieval"]["chunk_size"], prov["retrieval"]["chunk_overlap"])
    curated = {q["case_id"]: q for q in curation["questions"]}
    by_id = {q["case_id"]: q for q in recorded["questions"]}
    if set(curation["page_order"]) != set(by_id):
        raise ValueError("page_order in curation.json must list every recorded question once")
    questions = [{"id": cid, "title": curated[cid]["title"], "question": by_id[cid]["question"],
                  "checkedAnswer": by_id[cid]["reference_answer"], "takeaway": curated[cid]["takeaway"],
                  "runs": {a["id"]: build_run(by_id[cid]["runs"][a["id"]], lookup) for a in APPROACHES}}
                 for cid in curation["page_order"]]
    return {"recorded": {"date": prov["recorded_at"][:10], "model": prov["model"], "commit": prov["git_commit"],
                         "machine": "one Apple Silicon Mac"},
            "benchmark": build_benchmark(json.loads(BENCHMARK.read_text())),
            "approaches": APPROACHES, "documents": documents, "questions": questions}


def render(data: dict) -> str:
    return json.dumps(data, indent=1, ensure_ascii=False) + "\n"


def main() -> int:
    text = render(build())
    if "--check" in sys.argv[1:]:
        if not OUT.exists() or OUT.read_text() != text:
            print(f"{OUT.relative_to(ROOT)} is out of date. Run: python scripts/export_web_data.py", file=sys.stderr)
            return 1
        return 0
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(text)
    print(f"Wrote {OUT.relative_to(ROOT)} ({len(text) // 1024} KB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
