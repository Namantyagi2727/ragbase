import type { FairData } from "./data.ts";
import { bars } from "./fair.ts";
import { timeTicks } from "./results.ts";

/** One bar per model and approach. It is a table, so a screen reader reads the same names and numbers. */
export function FairChart({ data }: { data: FairData }) {
  const { questions } = data.full;
  const ticks = timeTicks(questions);
  const at = (n: number) => `${(n / questions) * 100}%`;
  return (
    <table className="sheet-of-paper bars">
      <caption className="sr-only">Right answers and median wait for each model and approach</caption>
      <thead>
        <tr>
          <th scope="col">Approach</th>
          <th scope="col">
            Right out of {questions}
            <div className="ticks" aria-hidden="true">{ticks.map((t) => <span key={t} style={{ left: at(t) }}>{t}</span>)}</div>
          </th>
          <th scope="col">Median wait</th>
        </tr>
      </thead>
      {bars(data, data.full).map((model) => (
        <tbody key={model.id}>
          <tr className="type"><th scope="rowgroup" colSpan={3}>{model.name}</th></tr>
          {model.bars.map(({ approach, low, high, seconds }) => (
            <tr key={approach.id}>
              <th scope="row">{approach.name}</th>
              <td>
                <span className={`bar ${approach.color}`} style={{ left: at(low), right: at(questions - high) }}>
                  <b>{low}</b><span className="sr-only"> to </span><b>{high}</b>
                </span>
              </td>
              <td>{seconds.toFixed(1)}{"\u00a0"}s</td>
            </tr>
          ))}
        </tbody>
      ))}
    </table>
  );
}
