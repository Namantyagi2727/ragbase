import type { Approach, Figures, QuestionFigures, Result, ResultQuestion, Score, Scoring, Tally, Verdict } from "./data.ts";

/** What each question type in the benchmark tests, in plain words. */
const GROUP_NAMES: Record<string, string> = {
  direct_factual: "One fact to look up",
  multi_document: "Several documents",
  version_comparison: "Older and newer versions",
  conflicting_information: "Documents that may disagree",
  unanswerable: "Not in the documents",
  partially_answerable: "Only partly in the documents",
  citation_precision: "Exact details to look up",
  false_premise: "Mistake in the question",
  two_step: "Two steps",
  regression: "A page set in two columns",
};

export interface Group { category: string; name: string; questions: ResultQuestion[]; totals: Record<string, Score> }

const sum = (numbers: number[]) => numbers.reduce((a, b) => a + b, 0);
const spread = (numbers: number[]) => Math.max(...numbers) - Math.min(...numbers);

/** Right means that most of its runs were right, by the scoring that the page shows. */
export const isRight = (score: Score) => score.correct * 2 > score.answers;

/** The one approach that was right, when no other was. */
export function onlyRight(question: ResultQuestion, approaches: readonly Approach[]): Approach | undefined {
  const right = approaches.filter((a) => isRight(question.approaches[a.id]!));
  return right.length === 1 && approaches.length > 1 ? right[0] : undefined;
}

/** Questions by type: the types where correct answers differ most come first, then those with the longest extra wait. */
export function groupQuestions(result: Result, approaches: readonly Approach[]): Group[] {
  const groups = [...new Set(result.questions.map((q) => q.category))].map((category) => {
    const questions = result.questions.filter((q) => q.category === category);
    const scores = (id: string) => questions.map((q) => q.approaches[id]!);
    return {
      category, questions,
      name: GROUP_NAMES[category] ?? category.replaceAll("_", " "),
      totals: Object.fromEntries(approaches.map((a) => [a.id, {
        correct: sum(scores(a.id).map((s) => s.correct)), answers: sum(scores(a.id).map((s) => s.answers)),
      }])),
      differ: spread(approaches.map((a) => sum(scores(a.id).map((s) => s.correct)))),
      wait: sum(questions.map((q) => spread(approaches.map((a) => q.approaches[a.id]!.medianSeconds)))) / questions.length,
    };
  });
  return groups.sort((a, b) => b.differ - a.differ || b.wait - a.wait);
}

/** Whole numbers for an axis from 0 to just past `max`, at most five of them. */
export function timeTicks(max: number): number[] {
  const step = [1, 2, 5, 10, 20, 50, 100, 200, 500].find((s) => max / s <= 4) ?? Math.ceil(max / 4);
  return Array.from({ length: Math.ceil(max / step) + 1 }, (_, i) => i * step);
}

export const nameOf = (approaches: readonly Approach[], id: string) =>
  `the ${approaches.find((a) => a.id === id)!.name.toLowerCase()}`;

/** How long the agent took, as a multiple of the single search. */
export function timesAsLong(ratio: number): string {
  const rounded = ratio < 1.75 ? Math.round(ratio * 10) / 10 : Math.round(ratio * 2) / 2;
  if (rounded === 1) return "about as long";
  return rounded === 2 ? "about twice as long" : `about ${rounded} times as long`;
}

/** The full test's result in one sentence. It says who got more right only if the verdict does. */
export function answer(test: { verdict: Verdict; approaches: Record<string, Figures> }, where: string): string {
  const { verdict: { winner }, approaches: { agentic, standard } } = test;
  const took = `took ${timesAsLong(agentic!.medianSeconds / standard!.medianSeconds)}`;
  return winner ? `${where} the agent got ${winner === "agentic" ? "more" : "fewer"} right than one search, and ${took}`
    : `${where} there was no clear difference in right answers, and the agent ${took}`;
}

/** How far the verdict depends on the way answers that contradict themselves are counted. */
export function clearSentence({ winner, clearIfContradictionsWrong: wrong, clearIfContradictionsRight: right }: Verdict): string {
  if (!wrong && !right) return "However answers that contradict themselves are counted, the two readings don't both show a clear gap.";
  if (!winner) return "The readings point different ways, depending on how answers that contradict themselves are counted.";
  if (wrong && right) return "However answers that contradict themselves are counted, both readings show a clear gap.";
  const [clear, unclear] = wrong ? ["wrong", "right"] : ["right", "wrong"];
  return `If answers that contradict themselves count as ${clear}, both readings show a clear gap. If they count as ${
    unclear}, the gap isn't clear.`;
}

/** Percentage points with a sign: -0.135 is "\u221213.5". */
export function signed(share: number): string {
  const n = (Math.abs(share) * 100).toFixed(1);
  return n === "0.0" ? n : `${share < 0 ? "\u2212" : "+"}${n}`;
}

const SCORED_BY: Record<Scoring["scoredBy"], string> = {
  keywords: "Keyword check", reading_1: "First reading", reading_2: "Second reading",
};

/** The scorings in the order of the page: the keyword check, then the readings with contradictions wrong, then right. */
export function scoringGroups(scorings: Scoring[]): { count: Scoring["contradictionsCount"]; rows: (Scoring & { name: string })[] }[] {
  return ([null, "wrong", "right"] as const).map((count) => ({
    count, rows: scorings.filter((s) => s.contradictionsCount === count).map((s) => ({ ...s, name: SCORED_BY[s.scoredBy] })),
  }));
}

/** The scoring behind the chart and the numbers table, for the end of a sentence. */
export function shownScoring(scorings: Scoring[]): string {
  const { scoredBy, contradictionsCount: count } = scorings.find((s) => s.shown)!;
  return `the ${SCORED_BY[scoredBy].toLowerCase()}${count ? `, with answers that contradict themselves counted as ${count}` : ""}`;
}

const count = (n: number, one: string, many: string) => `${n} ${n === 1 ? one : many}`;
const seconds = (n: number) => `${n.toFixed(2)}\u00a0s`;

/** The median waits of the two approaches. */
export function timeSentence({ approaches: { agentic, standard } }: { approaches: Record<string, Figures> }): string {
  return `The median wait was ${seconds(agentic!.medianSeconds)} for the agent, against ${seconds(standard!.medianSeconds)} for the single search.`;
}

function describeTally({ right, mixed, wrong }: Tally): string {
  return [right && `${right} right`, mixed && count(mixed, "contradicts itself", "contradict themselves"), wrong && `${wrong} wrong`]
    .filter(Boolean).join(", ");
}

/** What each scoring made of an approach's runs, when they disagree on any of them. */
export function disagreement({ marks: { keywords, reading_1: first, reading_2: second } }: QuestionFigures): string | undefined {
  const [one, two] = [describeTally(first), describeTally(second)];
  if (one === two && keywords.right === first.right) return undefined;
  return `${one === two ? `Both readings: ${one}` : `First reading: ${one}. Second reading: ${two}`}. Keyword check: ${describeTally(keywords)}.`;
}

export function describeScore(score: Figures): string {
  return `right in ${score.correct} of ${score.answers} runs, ${seconds(score.medianSeconds)}, ${
    count(score.modelCalls, "model call", "model calls")}`;
}

export interface ChartRow {
  id: string;
  text: string;
  /** The question's race, if it was recorded. */
  href: string | undefined;
  label: string | undefined;
  /** `at` is a percentage of the time axis. */
  marks: { approach: Approach; at: number; crossed: boolean; details: string; note: string | undefined }[];
}

/** Everything the chart shows for one question. `races` are the recorded questions, `end` the last second on the axis. */
export function chartRow(q: ResultQuestion, approaches: readonly Approach[], races: readonly string[], end: number): ChartRow {
  const only = onlyRight(q, approaches);
  return {
    id: q.id,
    text: q.question,
    href: races.includes(q.id) ? `#race-${q.id}` : undefined,
    label: only && `Only ${nameOf(approaches, only.id)} was scored right in most runs`,
    marks: approaches.map((approach) => {
      const score = q.approaches[approach.id]!;
      return {
        approach, at: (score.medianSeconds / end) * 100, crossed: !isRight(score),
        details: `${approach.name}: ${describeScore(score)}`, note: disagreement(score),
      };
    }),
  };
}
