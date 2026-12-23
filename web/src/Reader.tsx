import { useLayoutEffect, useRef, useState } from "react";
import type { Approach, Doc, Sentence } from "./data.ts";
import { DocumentText } from "./DocumentText.tsx";
import { documentsOf } from "./race.ts";

export function explain(approach: Approach, sentence: Sentence): string {
  if (sentence.check === "confirmed") return "The agent points to this passage, and its own check agreed.";
  if (sentence.check === "none") return `The ${approach.name.toLowerCase()} points to this passage, but nothing checked that it's right.`;
  if (sentence.missing?.length)
    return `The agent points here, but its own check couldn't find “${sentence.missing.join("” or “")}” in the highlighted words.`;
  return "The agent points here, but its own check couldn't confirm the sentence.";
}

/** Ends the page where the window ends, then scrolls it, and never the window, to the first highlight. */
function showMark(page: HTMLElement) {
  page.style.maxHeight = `${Math.max(innerHeight - page.getBoundingClientRect().top - 16, 160)}px`;
  page.scrollTop = 0;
  const mark = page.querySelector("mark");
  if (mark) page.scrollTop = mark.offsetTop - page.clientHeight / 2;
}

interface Props { approach: Approach; sentence: Sentence; docs: Doc[] }

/** The real page an answer came from, with the words it used highlighted. */
export function Reader({ approach, sentence, docs }: Props) {
  const pages = documentsOf(sentence, docs);
  const [openId, setOpenId] = useState(pages[0]?.id);
  const page = pages.find((d) => d.id === openId) ?? pages[0];
  const scroller = useRef<HTMLDivElement>(null);

  useLayoutEffect(() => { if (scroller.current) showMark(scroller.current); }, [page]);

  if (!page) return null;
  return (
    <div className={`reader ${approach.color}`}>
      <div className="reader-top">
        {pages.length > 1 ? (
          <div className="tabs">
            {pages.map((d) => (
              <button key={d.id} type="button" aria-pressed={d === page} onClick={() => setOpenId(d.id)}>{d.title}</button>
            ))}
          </div>
        ) : <h2>{page.title}</h2>}
        <p>{explain(approach, sentence)}</p>
      </div>
      <div className="page" ref={scroller} tabIndex={0} role="region" aria-label={page.title}>
        <DocumentText key={page.id} doc={page} found={[]} used={sentence.cites} />
      </div>
    </div>
  );
}
