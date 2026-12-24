"""
scripts/export_benchmark_results.py — Save a benchmark run's scored answers in the repository.

    python scripts/export_benchmark_results.py evals/results/final-2026-10-15 \
        --original-from evals/results/official-2026-10-15 --out evals/published/2026-10-15_llama3.2-3b.json

Run folders under evals/results/ are ignored by git. This writes one compact
file per run: every answer with its score, time and model calls, plus the exact
model, commit and scoring versions. A response that failed counts as wrong and
keeps its error. One that didn't fit the window has no score. Scores are recomputed here from the saved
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


def export(run_dir: Path, original_from: Path | None, labels: str, scoring: str | None,
           locked_file: str | None = None) -> dict:
    meta, rows = load_rows(run_dir, labels, original_from=original_from, scoring=scoring, locked_file=locked_file)
    env = meta["environment"]
    model = meta["config"]["generator_model"]
    digests = env.get("model_digests") or {}
    keep = ("mode", "case_id", "category", "repeat")
    return {
        "run": run_dir.name, "date": env["timestamp"][:10], "commit": env["git_commit"],
        "model": model, "model_digest": env.get("model", {}).get("digest") or digests.get(model) or digests.get(f"{model}:latest"),
        "ollama_version": env["ollama_version"],
        "corpus_version": env["corpus_version"], "corpus_checksum": env["corpus_checksum"],
        "original_answers_from": original_from.name if original_from else None,
        "scoring": {"labels": labels, "scorer": meta["scoring"]["scoring_version"], "correct": "keyword proxy, not checked by a person"},
        "answers": [{**{k: r[k] for k in keep}, "correct": r["keyword_correct"], "declined": r["abstained"],
                     "seconds": r.get("latency_s"), "model_calls": r["llm_calls"], "searches": r["retrieval_calls"],
                     "answer": r.get("answer") or "", **({"error": r["error"]} if r.get("error") else {}),
                     # Scoring 2.0 says why, and which answers a person should look at.
                     **({"reason": r["score_reason"], "unclear": r["score_unclear"]} if r.get("score_reason") else {}),
                     **({k: r[k] for k in ("status", "estimated_tokens", "window")}
                        if r.get("status") == "does_not_fit" else {})}
                    for r in sorted(rows, key=lambda r: (r["mode"], r["case_id"], r["repeat"]))],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Save a benchmark run's scored answers in the repository.")
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--original-from", type=Path, default=None)
    parser.add_argument("--labels", default="1.3")
    parser.add_argument("--scoring", default=None, choices=m.SCORING_VERSIONS,
                        help="default: 1.2 for the small set, 2.0 for any other")
    parser.add_argument("--locked-file", default=None, help="the locked questions, for a locked run")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    data = export(args.run_dir, args.original_from, args.labels, args.scoring, args.locked_file)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(data, indent=1, ensure_ascii=False) + "\n")
    print(f"Wrote {args.out} ({len(data['answers'])} answers)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
