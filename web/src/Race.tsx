import { type ReactNode, useEffect, useRef, useState } from "react";
import type { Question, RaceData } from "./data.ts";
import { useMediaQuery, useRaceClock } from "./hooks.ts";
import { Lane } from "./Lane.tsx";
import { firstCited } from "./race.ts";
import { Reader } from "./Reader.tsx";

interface Pick { approach: string; sentence: number }
interface Props { data: RaceData; question: Question; replays: number; children: ReactNode }

export function Race({ data, question, replays, children }: Props) {
  const longest = Math.max(...data.approaches.map((a) => question.runs[a.id]!.seconds));
  const { seconds, replay } = useRaceClock(longest);
  const wide = useMediaQuery("(min-width: 1000px)");
  const [pick, setPick] = useState<Pick>();
  const sheet = useRef<HTMLDialogElement>(null);

  const firstReplay = useRef(replays);
  useEffect(() => {
    if (replays === firstReplay.current) return;
    setPick(undefined);
    replay();
  }, [replays, replay]);

  // On a wide screen the first answer to arrive opens its own page.
  const finished = data.approaches.filter((a) => seconds >= question.runs[a.id]!.seconds);
  const first = finished.toSorted((a, b) => question.runs[a.id]!.seconds - question.runs[b.id]!.seconds)
    .map((a) => ({ approach: a.id, sentence: firstCited(question.runs[a.id]!) }))
    .find((p): p is Pick => p.sentence !== undefined);
  const shown = pick ?? (wide ? first : undefined);
  const over = seconds >= longest;

  useEffect(() => {
    if (!wide && pick && !sheet.current?.open) sheet.current?.showModal();
  }, [wide, pick]);

  const approach = data.approaches.find((a) => a.id === shown?.approach);
  const reader = shown && approach && (
    <Reader key={`${shown.approach}-${shown.sentence}`} approach={approach} docs={data.documents}
      sentence={question.runs[shown.approach]!.sentences[shown.sentence]!} />
  );

  return (
    <div className="race">
      <div className="lanes">
        {data.approaches.map((a) => (
          <Lane key={a.id} approach={a} run={question.runs[a.id]!} docs={data.documents} seconds={seconds} longest={longest}
            picked={shown?.approach === a.id ? shown.sentence : undefined}
            onPick={(sentence) => setPick({ approach: a.id, sentence })} />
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
        <aside id="page" aria-label="The page an answer came from">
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
        <dialog ref={sheet} aria-label="The page this answer came from" onClose={() => setPick(undefined)}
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
