import { type ReactNode, useEffect, useRef } from "react";
import type { FairData, RaceData, ResultsData } from "./data.ts";
import { useData, useHash } from "./hooks.ts";
import { viewAt } from "./race.ts";
import { RaceView } from "./RaceView.tsx";
import { ResultsView } from "./ResultsView.tsx";

const REPO = "https://github.com/Namantyagi2727/ragbase";

function NotLoaded({ what }: { what: string }) {
  return (
    <p role="alert">
      The {what} didn't load. Check your connection and reload the page, or read them <a href={REPO}>on GitHub</a>.
    </p>
  );
}

export function App() {
  const { results, question } = viewAt(useHash());
  const race = useData<RaceData>("race.json", true);
  const fair = useData<FairData>("fair.json", results);
  const earlier = useData<ResultsData>("results.json", results);
  const main = useRef<HTMLElement>(null);
  const last = useRef(results);

  useEffect(() => {
    document.title = results ? "Results. RAGBase" : "When is an AI agent worth it? RAGBase";
    if (last.current === results) return;
    last.current = results;
    if (location.hash === "#scores") return; // The scores take the focus themselves, once they are drawn.
    main.current?.focus({ preventScroll: true });
    scrollTo(0, 0);
  }, [results]);

  // Coming back from a race that was opened in the results returns to its row, once.
  const drawn = results && Boolean(fair.data && earlier.data && race.data);
  useEffect(() => {
    const from = history.state as { row: string; y: number } | null;
    if (!drawn || !from) return;
    document.querySelector<HTMLElement>(`a[href="${from.row}"]`)?.focus({ preventScroll: true });
    scrollTo(0, from.y);
    history.replaceState(null, "");
  }, [drawn]);

  const link = (href: string, text: ReactNode, current: boolean) =>
    <a href={href} aria-current={current ? "page" : undefined}>{text}</a>;
  return (
    <>
      <header>
        <p className="name">RAGBase</p>
        <nav>
          {link("#race", "Race", !results)}
          {link("#results", "Results", results)}
          <a href={REPO}>Code on GitHub</a>
        </nav>
      </header>
      <main ref={main} tabIndex={-1}>
        {results ? (
          <>
            {(fair.failed || earlier.failed) && <NotLoaded what="results" />}
            {fair.data && earlier.data && (
              <ResultsView fair={fair.data} earlier={earlier.data} races={race.data?.questions.map((q) => q.id) ?? []} repo={REPO} />
            )}
          </>
        ) : (
          <>
            {race.failed && <NotLoaded what="recorded runs" />}
            {race.data && <RaceView data={race.data} asked={question} />}
          </>
        )}
      </main>
    </>
  );
}
