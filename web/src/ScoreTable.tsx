import type { Approach, Scoring } from "./data.ts";
import { scoringGroups, signed } from "./results.ts";

/** Every way of scoring the same answers, side by side. */
export function ScoreTable({ scorings, approaches }: { scorings: Scoring[]; approaches: Approach[] }) {
  return (
    <table className="scores">
      <caption>
        Right answers out of {scorings[0]!.answers} for each approach. The difference is the agent's share minus the single
        search's, in percentage points, with its likely range.
      </caption>
      <thead>
        <tr>
          <th scope="col">Scored by</th>
          {approaches.map((a) => <th key={a.id} scope="col">{a.name}</th>)}
          <th scope="col">Difference</th>
        </tr>
      </thead>
      {scoringGroups(scorings).map(({ count, rows }) => (
        <tbody key={count}>
          {count && <tr className="counted"><th scope="rowgroup" colSpan={approaches.length + 2}>Self-contradicting answers count as {count}</th></tr>}
          {rows.map((s) => (
            <tr key={s.scoredBy}>
              <th scope="row">{s.name}{s.shown && ", used here"}</th>
              {approaches.map((a) => <td key={a.id}>{s.right[a.id]}</td>)}
              <td>{signed(s.difference)} <span>({signed(s.low)} to {signed(s.high)})</span></td>
            </tr>
          ))}
        </tbody>
      ))}
    </table>
  );
}
