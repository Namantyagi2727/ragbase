import { memo } from "react";
import type { Doc } from "./data.ts";
import { cutDocument, splitFigures } from "./race.ts";

interface Props { doc: Doc; found: readonly string[]; used: readonly string[]; figures?: readonly string[] }

/** A document with its passages highlighted. The same text is drawn tiny in the library and full size in the reader. */
export const DocumentText = memo(function DocumentText({ doc, found, used, figures = [] }: Props) {
  return cutDocument(doc, found, used).map((piece, i) =>
    piece.mark ? <mark key={`${i}-${piece.passage}`} className={piece.mark}>
        {splitFigures(piece.text, figures).map((part, n) => (n % 2 ? <b key={n}>{part}</b> : part))}
      </mark> : piece.text,
  );
});
