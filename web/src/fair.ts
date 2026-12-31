import type { Approach, Comparison, FairData, FairPart, FairScoring } from "./data.ts";
import { signed } from "./results.ts";

// The sentences about the fair test. The numbers come from fair.json. What the sentences claim is fixed, and
// tests/fair.test.ts fails if the data stops supporting it.

export const isClear = ({ conclusion }: Comparison) => conclusion.startsWith("clear");

export const inWords = (n: number) => ["no", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine"][n] ?? String(n);
const span = (low: number, high: number) => low === high ? `${low}` : `${low} to ${high}`;

/** The smallest and the largest of some numbers, rounded: "4 to 5.5" to the nearest half. */
function range(numbers: number[], step = 1): string {
  const [low, high] = [Math.min(...numbers), Math.max(...numbers)].map((n) => Math.round(n / step) * step);
  return span(low!, high!);
}

const points = (comparisons: Comparison[]) => range(comparisons.map((c) => Math.abs(c.difference) * 100));

export const headline = ({ questions }: FairPart) =>
  `On ${questions} new questions the agent wasn't worth it, and a team of agents didn't clearly beat one search either`;

export function resultSentences({ full, models }: FairData): string {
  const { scorings } = full;
  const waits = models.map((m) => full.medianSeconds[m.id]!);
  return `Averaged over ${inWords(models.length)} models, the agent got fewer right than one search in all ${
    inWords(scorings.length)} ways of scoring, by ${points(scorings.map((s) => s.agentVsSearch))} points in 100. ` +
    "That is a clear loss by the keyword check and if partly right answers count as right, but not if they count as wrong. " +
    `The team got ${points(scorings.map((s) => s.teamVsSearch))} points more than one search, which this test can't tell ` +
    `from chance, and took about ${range(waits.map((w) => w.team! / w.standard!), 0.5)} times as long.`;
}

/** What the table of all scorings shows about the team, and which models its lead comes from. */
export function teamSentences({ full: { scorings }, models }: FairData): string {
  const all = inWords(scorings.length);
  const ahead = scorings.filter(({ right }) => right[models[0]!.id]!.team! > right[models[0]!.id]!.standard!).length;
  return `The team was ahead of one search in all ${all}, but never clearly. That lead comes from the two larger models: with ` +
    `${models[0]!.name} it was ahead in only ${inWords(ahead)}. The team was also ahead of the agent in all ${all}, ` +
    `and clearly in ${inWords(scorings.filter((s) => isClear(s.teamVsAgent)).length)}. It just misses in the other one, the settled marks ` +
    "with partly right answers counted as wrong: the range leaves out zero, but the exact test doesn't agree. So by the rule set before the test, " +
    "whether the team is better than the agent depends on the scoring.";
}

/** The best that the agent could plausibly do over one search, in points. */
export const agentAtBest = ({ scorings }: FairPart) => signed(Math.max(...scorings.map((s) => s.agentVsSearch.high)));

const settled = ({ scorings }: FairPart, count: FairScoring["partlyRightCounts"]) =>
  scorings.find((s) => s.scoredBy === "settled" && s.partlyRightCounts === count)!.right;

export interface Bar { approach: Approach; low: number; high: number; seconds: number }

/** Each model's approaches, from the right answers when partly right ones count as wrong to when they count as right. */
export function bars({ approaches, models }: FairData, part: FairPart): { id: string; name: string; bars: Bar[] }[] {
  const [low, high] = [settled(part, "wrong"), settled(part, "right")];
  return models.map(({ id, name }) => ({
    id, name, bars: approaches.filter((a) => a.id in low[id]!).map((approach) => ({
      approach, low: low[id]![approach.id]!, high: high[id]![approach.id]!, seconds: part.medianSeconds[id]![approach.id]!,
    })),
  }));
}

/** The test on short documents, where everything could be pasted. */
export function smallSentences(data: FairData): string {
  const { full, small } = data;
  const [least, ...larger] = bars(data, small).map((m) => {
    const { low, high } = m.bars.find((b) => b.approach.id === "everything")!;
    return `${span(low, high)} with ${m.name}`;
  });
  return `Of the ${full.questions} questions, ${small.questions} were asked again on documents short enough to paste whole. ` +
    `With so few, none of the comparisons above is clear. The number right with everything pasted in was ${larger.join(" and ")}, but only ${least}, ` +
    "by the settled marks. It was also the slowest approach with every model. " +
    "Comparing it wasn't planned, so no winner is named. On the full documents, pasting everything didn't fit.";
}
