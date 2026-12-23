import { type ReactNode, useEffect, useRef, useState } from "react";
import type { Question, RaceData } from "./data.ts";
import { useMediaQuery, useRaceClock } from "./hooks.ts";
import { Lane } from "./Lane.tsx";
import { documentsOf, firstCited } from "./race.ts";
import { explain, Reader } from "./Reader.tsx";

interface Pick { approach: string; sentence: number }
interface Props { data: RaceData; question: Question; replayed: boolean; children: ReactNode }

export function Race({ data, question, replayed, children }: Props) {
  const longest = Math.max(...data.approaches.map((a) => question.runs[a.id]!.seconds));
  const seconds = useRaceClock(longest, replayed);
  const wide = useMediaQuery("(min-width: 1000px)");
  const [pick, setPick] = useState<Pick>();
  const sheet = useRef<HTMLDialogElement>(null);

  // On a wide screen the first answer to arrive opens its own page.
  const finished = data.approaches.filter((a) => seconds >= question.runs[a.id]!.seconds);
  const first = finished.toSorted((a, b) => question.runs[a.id]!.seconds - question.runs[b.id]!.seconds)
    .map((a) => ({ approach: a.id, sentence: firstCited(question.runs[a.id]!) }))
    .find((p): p is Pick => p.sentence !== undefined);
  const shown = pick ?? (wide ? first : undefined);
  const over = seconds >= longest;

  // Open the sheet before the page is drawn in it, so the page can scroll to its highlight.
  const open = (next: Pick) => { if (!wide) sheet.current?.showModal(); setPick(next); };
  useEffect(() => { if (!wide) setPick(undefined); }, [wide]);

  const approach = data.approaches.find((a) => a.id === shown?.approach);
  const sentence = shown && question.runs[shown.approach]!.sentences[shown.sentence];
  const reader = shown && approach && sentence && (
    <Reader key={`${shown.approach}-${shown.sentence}`} approach={approach} docs={data.documents} sentence={sentence} />
  );

  return (
    <div className="race">
      <div className="lanes">
        <p className="hint">
          Open any sentence with an underlined number to see its page. Flags mark pages an answer points to.
        </p>
        {data.approaches.map((a) => (
          <Lane key={a.id} approach={a} run={question.runs[a.id]!} docs={data.documents} seconds={seconds} longest={longest}
            picked={shown?.approach === a.id ? shown.sentence : undefined}
            onPick={(sentence) => open({ approach: a.id, sentence })} />
        ))}
        <div className="after" style={{ visibility: over ? "visible" : "hidden" }}>
          <p>{question.takeaway}</p>
          <p className="quiet">Checked answer: {question.checkedAnswer}</p>
        </div>
        <p className="sr-only" role="status">
          {finished.map((a) => `${a.name} answered in ${question.runs[a.id]!.seconds.toFixed(2)} seconds.`).join(" ")}
        </p>
        {children}
      </div>
      {wide ? (
        <aside aria-label="The page an answer points to">
          <p className="sr-only" role="status">
            {pick && approach && sentence &&
              `Opened ${documentsOf(sentence, data.documents).map((d) => d.title).join(" and ")}. ${explain(approach, sentence)}`}
          </p>
          {reader ?? (
            <div className="reader">
              <div className="page empty">
                {over ? "Neither answer points to a passage, so there is no page to show."
                  : "The page behind the first answer opens here."}
              </div>
            </div>
          )}
        </aside>
      ) : (
        <dialog ref={sheet} aria-label="The page this answer points to" onClose={() => setPick(undefined)}
          onClick={(e) => { if (e.target === e.currentTarget) e.currentTarget.close(); }}>
          <div className="sheet-body">
            <button type="button" className="close" onClick={() => sheet.current?.close()}>Back to the answers</button>
            {reader}
          </div>
        </dialog>
      )}
    </div>
  );
}
