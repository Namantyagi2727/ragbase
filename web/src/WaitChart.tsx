import { type CSSProperties, type KeyboardEvent, useRef, useState } from "react";
import type { Approach } from "./data.ts";
import { Mark } from "./Mark.tsx";
import { chartRow, type Group, timeTicks } from "./results.ts";

interface Props { groups: Group[]; approaches: Approach[]; races: string[] }

/** One row per question. A line joins the approaches' median times, so its length is the extra wait. */
export function WaitChart({ groups, approaches, races }: Props) {
  const [active, setActive] = useState<string>();
  const chart = useRef<HTMLDivElement>(null);
  const ticks = timeTicks(Math.max(...groups.flatMap((g) => g.questions)
    .flatMap((q) => approaches.map((a) => q.approaches[a.id]!.medianSeconds))));
  const end = ticks.at(-1)!;
  const drawn = groups.map((group) => ({ group, rows: group.questions.map((q) => chartRow(q, approaches, races, end)) }));
  const rows = drawn.flatMap((d) => d.rows);
  const current = rows.find((q) => q.id === active);
  // Near the bottom of the window, the details open above their row.
  const [above, setAbove] = useState(false);
  const last = useRef(rows[0]!.id);
  const show = (row: HTMLElement) => {
    last.current = row.dataset.row!;
    setActive(last.current);
    setAbove(row.getBoundingClientRect().bottom > innerHeight - 250);
  };

  // The chart is one stop for the Tab key. Arrow keys move from row to row and take the focus along,
  // so that Enter and Tab carry on from the highlighted row.
  const onKeyDown = (e: KeyboardEvent) => {
    if (e.key === "Escape") return setActive(undefined);
    const move = { ArrowDown: 1, ArrowUp: -1 }[e.key];
    if (!move) return;
    e.preventDefault();
    const next = rows[Math.min(Math.max(rows.findIndex((q) => q.id === last.current) + move, 0), rows.length - 1)]!;
    const row = chart.current!.querySelector<HTMLElement>(`[data-row="${next.id}"]`)!;
    row.scrollIntoView({ block: "nearest" });
    show(row);
    (row.querySelector("a") ?? row).focus({ preventScroll: true });
  };

  return (
    <div className="sheet-of-paper chart" ref={chart} tabIndex={0} role="group" onKeyDown={onKeyDown}
      style={{ "--steps": ticks.length - 1 } as CSSProperties}
      aria-label="Waiting time for every question. Use the up and down arrow keys to hear each row."
      onFocus={(e) => { if (e.target === e.currentTarget && e.target.matches(":focus-visible")) setActive(last.current); }}
      onBlur={(e) => { if (!e.currentTarget.contains(e.relatedTarget)) setActive(undefined); }}
      onPointerLeave={(e) => { if (e.pointerType === "mouse") setActive(undefined); }}>
      <div className="axis">
        <p className="key">{approaches.map((a) => <span key={a.id}><Mark color={a.color} /> {a.name}</span>)}</p>
        <div className="ticks">{ticks.map((t) => <span key={t} style={{ left: `${(t / end) * 100}%` }}>{t}{t === end && " s"}</span>)}</div>
      </div>
      {drawn.map(({ group, rows }) => (
        <section key={group.category}>
          <div className="group">
            <h2>{group.name}</h2>
            <p>Right: {approaches.map((a, i) =>
              `${a.name.toLowerCase()} ${group.totals[a.id]!.correct} of ${group.totals[a.id]!.answers}${i === 0 ? " runs" : ""}`).join(", ")}</p>
          </div>
          {rows.map(({ id, text, href, label, marks }) => {
            const places = marks.map((m) => m.at);
            return (
              <div key={id} data-row={id} tabIndex={-1} className={id === active ? "row active" : "row"}
                // Not onPointerEnter: that also fires when the keyboard scrolls rows under a resting mouse.
                onPointerMove={(e) => { if (e.pointerType === "mouse" && id !== active) show(e.currentTarget); }}
                onClick={(e) => show(e.currentTarget)} onFocus={(e) => show(e.currentTarget)}>
                <p className="asked">
                  {href
                    ? <a href={href} onClick={(e) => {
                        // Remembers the row for the way back, unless the race opens in another tab.
                        if (!e.metaKey && !e.ctrlKey && !e.shiftKey) history.replaceState({ row: href, y: scrollY }, "");
                      }}>{text}</a>
                    : text}
                  {label && <strong>{label}</strong>}
                </p>
                <div className="plot">
                  <i className="wait" style={{ left: `${Math.min(...places)}%`, right: `${100 - Math.max(...places)}%` }} />
                  {marks.map((m) => <Mark key={m.approach.id} color={m.approach.color} wrong={m.crossed} at={`${m.at}%`} />)}
                </div>
                {id === active && (
                  <div className={above ? "details above" : "details"} aria-hidden="true">
                    {marks.map((m) => (
                      <div key={m.approach.id}>
                        <p><Mark color={m.approach.color} /> {m.details}</p>
                        {m.note && <p className="note">{m.note}</p>}
                      </div>
                    ))}
                  </div>
                )}
              </div>
            );
          })}
        </section>
      ))}
      <p className="sr-only" role="status">
        {current && `${current.text} ${current.marks.map((m) => `${m.details}.${m.note ? ` ${m.note}` : ""}`).join(" ")}`}
      </p>
    </div>
  );
}
