"""
scripts/export_benchmark_results.py — Save a benchmark run's scored answers in the repository.

    python scripts/export_benchmark_results.py evals/results/final-2026-10-15 \
        --original-from evals/results/official-2026-10-15 --out evals/published/2026-10-15_llama3.2-3b.json

Run folders under evals/results/ are ignored by git. This writes one compact
file per run: every answer with its score, time and model calls, plus the exact
model, commit and scoring versions. A response that failed counts as wrong and
keeps its error. Scores are recomputed here from the saved
answers; nothing in the run folder is changed.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from evals import metrics as m  # noqa: E402
from evals.report import load_rows  # noqa: E402


def export(run_dir: Path, original_from: Path | None, labels: str, scoring: str) -> dict:
    meta, rows = load_rows(run_dir, labels, original_from=original_from, scoring=scoring)
    env = meta["environment"]
    model = meta["config"]["generator_model"]
    digests = env["model_digests"]
    keep = ("mode", "case_id", "category", "repeat")
    return {
        "run": run_dir.name, "date": env["timestamp"][:10], "commit": env["git_commit"],
        "model": model, "model_digest": digests.get(model) or digests.get(f"{model}:latest"),
        "ollama_version": env["ollama_version"],
        "corpus_version": env["corpus_version"], "corpus_checksum": env["corpus_checksum"],
        "original_answers_from": original_from.name if original_from else None,
        "scoring": {"labels": labels, "scorer": scoring, "correct": "keyword proxy, not checked by a person"},
        "answers": [{**{k: r[k] for k in keep}, "correct": r["keyword_correct"], "declined": r["abstained"],
                     "seconds": r["latency_s"], "model_calls": r["llm_calls"], "searches": r["retrieval_calls"],
                     "answer": r.get("answer") or "", **({"error": r["error"]} if r.get("error") else {})}
                    for r in sorted(rows, key=lambda r: (r["mode"], r["case_id"], r["repeat"]))],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Save a benchmark run's scored answers in the repository.")
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--original-from", type=Path, default=None)
    parser.add_argument("--labels", default="1.3")
    parser.add_argument("--scoring", default=m.SCORING_VERSION, choices=m.SCORING_VERSIONS)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    data = export(args.run_dir, args.original_from, args.labels, args.scoring)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(data, indent=1, ensure_ascii=False) + "\n")
    print(f"Wrote {args.out} ({len(data['answers'])} answers)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
