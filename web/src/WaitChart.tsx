import { type CSSProperties, type KeyboardEvent, useRef, useState } from "react";
import type { Approach } from "./data.ts";
import { Mark } from "./Mark.tsx";
import { describeScore, type Group, isRight, nameOf, onlyRight, timeTicks } from "./results.ts";

interface Props { groups: Group[]; approaches: Approach[]; races: string[] }

/** One row per question. A line joins the approaches' median times, so its length is the extra wait. */
export function WaitChart({ groups, approaches, races }: Props) {
  const [active, setActive] = useState<string>();
  const chart = useRef<HTMLDivElement>(null);
  const rows = groups.flatMap((g) => g.questions);
  const ticks = timeTicks(Math.max(...rows.flatMap((q) => approaches.map((a) => q.approaches[a.id]!.medianSeconds))));
  const end = ticks.at(-1)!;
  const at = (seconds: number) => `${(seconds / end) * 100}%`;
  const current = rows.find((q) => q.id === active);
  // Near the bottom of the window, the details open above their row.
  const [above, setAbove] = useState(false);
  const last = useRef(rows[0]!.id);
  const show = (row: HTMLElement) => {
    last.current = row.dataset.row!;
    setActive(last.current);
    setAbove(row.getBoundingClientRect().bottom > innerHeight - 110);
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
        <div className="ticks">{ticks.map((t) => <span key={t} style={{ left: at(t) }}>{t}{t === end && " s"}</span>)}</div>
      </div>
      {groups.map((group) => (
        <section key={group.category}>
          <div className="group">
            <h2>{group.name}</h2>
            <p>Right: {approaches.map((a, i) =>
              `${a.name.toLowerCase()} ${group.totals[a.id]!.correct} of ${group.totals[a.id]!.answers}${i === 0 ? " runs" : ""}`).join(", ")}</p>
          </div>
          {group.questions.map((q) => {
            const times = approaches.map((a) => q.approaches[a.id]!.medianSeconds);
            const only = onlyRight(q, approaches);
            const href = `#race-${q.id}`;
            return (
              <div key={q.id} data-row={q.id} tabIndex={-1} className={q.id === active ? "row active" : "row"}
                // Not onPointerEnter: that also fires when the keyboard scrolls rows under a resting mouse.
                onPointerMove={(e) => { if (e.pointerType === "mouse" && q.id !== active) show(e.currentTarget); }}
                onClick={(e) => show(e.currentTarget)} onFocus={(e) => show(e.currentTarget)}>
                <p className="asked">
                  {races.includes(q.id)
                    ? <a href={href} onClick={(e) => {
                        // Remembers the row for the way back, unless the race opens in another tab.
                        if (!e.metaKey && !e.ctrlKey && !e.shiftKey) history.replaceState({ row: href, y: scrollY }, "");
                      }}>{q.question}</a>
                    : q.question}
                  {only && <strong>Only {nameOf(approaches, only.id)} was right</strong>}
                </p>
                <div className="plot">
                  <i className="wait" style={{ left: at(Math.min(...times)), right: `${100 - (Math.max(...times) / end) * 100}%` }} />
                  {approaches.map((a) => <Mark key={a.id} color={a.color} wrong={!isRight(q.approaches[a.id]!)}
                    at={at(q.approaches[a.id]!.medianSeconds)} />)}
                </div>
                {q.id === active && (
                  <div className={above ? "details above" : "details"} aria-hidden="true">
                    {approaches.map((a) => (
                      <p key={a.id}><Mark color={a.color} /> {a.name}: {describeScore(q.approaches[a.id]!)}</p>
                    ))}
                  </div>
                )}
              </div>
            );
          })}
        </section>
      ))}
      <p className="sr-only" role="status">
        {current && `${current.question} ${approaches.map((a) => `${a.name}: ${describeScore(current.approaches[a.id]!)}.`).join(" ")}`}
      </p>
    </div>
  );
}
