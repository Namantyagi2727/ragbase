import type { Comparison, FairScoring } from "./data.ts";
import { isClear } from "./fair.ts";
import { scoringGroups, signed } from "./results.ts";

const COMPARISONS = [
  { id: "agentVsSearch", name: "Agent against one search", range: "95% range" },
  { id: "teamVsSearch", name: "Team against one search", range: "97.5% range" },
  { id: "teamVsAgent", name: "Team against the agent", range: "97.5% range" },
] as const;

function Difference({ difference, low, high, clear }: Comparison & { clear: boolean }) {
  return <td>{clear ? <b>{signed(difference)} clear</b> : signed(difference)} <span>{signed(low)} to {signed(high)}</span></td>;
}

/** The three comparisons by every way of scoring. */
export function FairTable({ scorings }: { scorings: FairScoring[] }) {
  return (
    <table className="scores differences">
      <caption>
        How many more or fewer right answers in 100, averaged over the models, with the likely range below. The two team
        comparisons are extras that share one 5% chance of error, so their ranges are wider.
      </caption>
      <thead>
        <tr>
          <th scope="col">Scored by</th>
          {COMPARISONS.map((c) => <th key={c.id} scope="col">{c.name} <span>{c.range}</span></th>)}
        </tr>
      </thead>
      {scoringGroups(scorings).map(({ count, rows }) => (
        <tbody key={count}>
          {count && <tr className="counted"><th scope="rowgroup" colSpan={COMPARISONS.length + 1}>Partly right answers count as {count}</th></tr>}
          {rows.map((s) => (
            <tr key={s.scoredBy}>
              <th scope="row">{s.name}</th>
              {COMPARISONS.map((c) => <Difference key={c.id} {...s[c.id]} clear={isClear(s[c.id])} />)}
            </tr>
          ))}
        </tbody>
      ))}
    </table>
  );
}
