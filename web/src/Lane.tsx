import type { Approach, Doc, Run, Step } from "./data.ts";
import { Library } from "./Library.tsx";
import { foundBy, isHighlighted, searchesStarted, splitCitations, stepAt } from "./race.ts";
import { TimeStroke } from "./TimeStroke.tsx";

const DOING: Record<Step["kind"], string> = {
  plan: "Planning what to look for",
  search: "Searching the documents",
  write: "Writing a first answer",
  check: "Checking its answer",
  rewrite: "Rewriting the answer",
  "check again": "Checking again",
  "search and write": "Searching, then writing an answer",
};

const count = (n: number, one: string, many: string) => `${n} ${n === 1 ? one : many}`;

interface Props {
  approach: Approach;
  run: Run;
  docs: Doc[];
  seconds: number;
  longest: number;
  picked: number | undefined;
  onPick: (sentence: number) => void;
}

export function Lane({ approach, run, docs, seconds, longest, picked, onPick }: Props) {
  const step = stepAt(run, seconds);
  const done = !step;
  return (
    <section className={`lane ${approach.color}`} aria-label={approach.name}>
      <div className="lane-top">
        <h2>{approach.name}</h2>
        <TimeStroke run={run} seconds={seconds} longest={longest} />
      </div>
      <Library docs={docs} found={foundBy(run, seconds)} used={done ? run.used : []}
        searches={searchesStarted(run, seconds)} />
      <div className="answer">
        {step && <p className="doing">{DOING[step.kind]}</p>}
        <div className="said" style={{ visibility: done ? "visible" : "hidden" }}>
          <p>
            {run.sentences.map((sentence, i) => {
              const look = [isHighlighted(sentence) && "backed", sentence.check === "unconfirmed" && "doubted"]
                .filter(Boolean).join(" ");
              return (
                <span key={i}>
                  {sentence.newParagraph && <span className="break" />}
                  {sentence.cites.length > 0 ? (
                    // A real button can't wrap from line to line like text.
                    <span role="button" tabIndex={0} className={look} aria-current={picked === i || undefined}
                      onClick={() => onPick(i)}
                      onKeyDown={(e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); onPick(i); } }}>
                      {splitCitations(sentence.text).map((part, n) => (n % 2 ? <b key={n}>{part}</b> : part))}
                    </span>
                  ) : <span className={look}>{sentence.text}</span>}{" "}
                </span>
              );
            })}
          </p>
          <p className="work">
            {count(run.searches, "search", "searches")}, {count(run.modelCalls, "model call", "model calls")}.
            {run.sentences.some((s) => s.check === "unconfirmed") &&
              " Dotted lines mark what its own check couldn't confirm."}
            {run.sentences.every((s) => s.check === "none") &&
              (approach.id === "agentic" ? " It skipped its check." : " It doesn't check its answer.")}
          </p>
        </div>
      </div>
    </section>
  );
}
