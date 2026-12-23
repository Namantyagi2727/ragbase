import { useEffect, useRef, useState } from "react";
import type { Approach, Doc, Sentence } from "./data.ts";
import { DocumentText } from "./DocumentText.tsx";
import { documentsOf, figuresIn } from "./race.ts";

function explain(approach: Approach, sentence: Sentence): string {
  if (sentence.check === "confirmed") return "The agent points to this passage, and its own check agreed.";
  if (sentence.check === "none") return `The ${approach.name.toLowerCase()} points to this passage.`;
  if (sentence.missing?.length)
    return `The agent points here, but its own check couldn't find “${sentence.missing.join("” or “")}” in the highlighted words.`;
  return "The agent points here, but its own check couldn't confirm the sentence.";
}

interface Props { approach: Approach; sentence: Sentence; docs: Doc[] }

/** The real page an answer came from, with the words it used highlighted. */
export function Reader({ approach, sentence, docs }: Props) {
  const pages = documentsOf(sentence, docs);
  const [openId, setOpenId] = useState(pages[0]?.id);
  const page = pages.find((d) => d.id === openId) ?? pages[0];
  const scroller = useRef<HTMLDivElement>(null);

  useEffect(() => {
    const box = scroller.current;
    const mark = box?.querySelector("mark");
    if (box && mark) box.scrollTop = mark.offsetTop - box.clientHeight / 3;
  }, [page]);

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
        <DocumentText key={page.id} doc={page} found={[]} used={sentence.cites} figures={figuresIn(sentence)} />
      </div>
    </div>
  );
}
