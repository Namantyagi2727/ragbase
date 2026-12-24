import type { Run, Step } from "./data.ts";

const SHORT: Record<Step["kind"], string> = {
  plan: "plan", search: "", write: "write", check: "check", rewrite: "rewrite", "check again": "check",
  "search and write": "search and write",
};

interface Props { run: Run; seconds: number; longest: number }

/** The wait, drawn as one highlighter stroke. Every lane shares the same scale. */
export function TimeStroke({ run, seconds, longest }: Props) {
  const now = Math.min(seconds, run.seconds);
  const at = (s: number) => `${(s / longest) * 100}%`;
  return (
    <div className="time">
      <div className="track">
        <div className="stroke" aria-hidden="true" style={{ clipPath: `inset(0 ${100 - (now / longest) * 100}% 0 0)` }}>
          {run.steps.map((step) => (
            <span key={step.start} style={{ left: at(step.start), width: at(step.end - step.start) }}>
              {SHORT[step.kind]}
            </span>
          ))}
        </div>
        <span className="seconds" style={{ left: at(now) }}>{now.toFixed(2)} s</span>
      </div>
    </div>
  );
}
