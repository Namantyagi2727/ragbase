import { memo } from "react";
import type { Doc, Step } from "./data.ts";
import { DocumentText } from "./DocumentText.tsx";

interface Props { docs: Doc[]; found: string[]; used: string[]; searches: Step[] }

/** Every document at once, small. Each search sweeps across the pages it looked at. */
export const Library = memo(function Library({ docs, found, used, searches }: Props) {
  const latest = searches.at(-1);
  const only = latest?.searches?.flatMap((s) => s.documents) ?? [];
  const swept = latest ? docs.filter((d) => only.length === 0 || only.includes(d.id)) : [];
  return (
    <div className="library" aria-hidden="true">
      {docs.map((doc) => {
        const ids = doc.passages.map((p) => p.id);
        const order = swept.indexOf(doc);
        return (
          <div key={doc.id} className="sheet">
            {ids.some((id) => used.includes(id)) && <i className="flag" />}
            <div className="paper">
              <DocumentText doc={doc} found={found} used={used} />
              {order >= 0 && (
                <i key={searches.length} className="sweep" style={{ animationDelay: `${order * 40}ms` }} />
              )}
            </div>
          </div>
        );
      })}
    </div>
  );
}, (a, b) =>
  a.docs === b.docs && a.searches.length === b.searches.length && a.searches[0] === b.searches[0] &&
  a.found.join() === b.found.join() && a.used.join() === b.used.join());
