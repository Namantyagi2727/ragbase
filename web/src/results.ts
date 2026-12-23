import type { Approach, Comparison, Result, ResultQuestion, Score } from "./data.ts";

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

/** Right means that most of its runs were right. */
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

/** A share as points out of 100. Rounds to whole points, unless that would hide a small difference. */
function points(share: number): number {
  const exact = Math.abs(share * 100);
  return Math.round(exact) || Math.round(exact * 10) / 10;
}

function moreOrLess(share: number): string {
  const n = points(share);
  return n === 0 ? "no difference" : `${n} ${n === 1 ? "point" : "points"} ${share > 0 ? "more" : "less"}`;
}

export function headline({ same, verdict }: Comparison, questions: number): string {
  return verdict === "no clear difference" ? `The two came out the same on ${same} of ${questions} questions`
    : theVerdict(verdict, true);
}

/** What "the same" in the headline means. Says nothing when the verdict names a winner, because the headline does too. */
export function samenessSentence(result: Result, { approach, against, verdict }: Comparison): string | undefined {
  if (verdict !== "no clear difference") return undefined;
  const right = result.questions.map((q) => [approach, against].filter((id) => isRight(q.approaches[id]!)).length);
  const runs = result.repeats > 1 ? ` in most of ${result.repeats} runs` : "";
  return `Both were scored right${runs} on ${right.filter((n) => n === 2).length} of them, and neither was on the other ${
    right.filter((n) => n === 0).length}.`;
}

/** The verdict names an approach, as in "Agent was right more often". Its words stay; it only gains an article. */
export function theVerdict(verdict: string, start = false): string {
  return `${start ? "The" : "the"} ${verdict[0]!.toLowerCase()}${verdict.slice(1)}`;
}

export function differenceSentence(c: Comparison, approaches: readonly Approach[]): string {
  const [one, other] = [nameOf(approaches, c.approach), nameOf(approaches, c.against)];
  const n = points(c.difference);
  const often = n === 0 ? `right as often as ${other}`
    : `right ${n} percentage ${n === 1 ? "point" : "points"} ${c.difference > 0 ? "more" : "less"} often than ${other}`;
  const range = `the likely range runs from ${moreOrLess(c.low)} to ${moreOrLess(c.high)}`;
  const unclear = c.verdict === "no clear difference";
  return `T${one.slice(1)} was ${often}${unclear && n > 0 ? ", but" : ", and"} ${range}, so ${
    unclear ? "there is no clear difference" : theVerdict(c.verdict)}.`;
}

const count = (n: number, one: string, many: string) => `${n} ${n === 1 ? one : many}`;
const seconds = (n: number) => `${n.toFixed(2)}\u00a0s`;

/** The median waits of the two approaches in a comparison. */
export function timeSentence(c: Comparison, result: Result, approaches: readonly Approach[]): string {
  const wait = (id: string) => seconds(result.approaches[id]!.medianSeconds);
  return `The median wait was ${wait(c.approach)} for ${nameOf(approaches, c.approach)}, against ${wait(c.against)} for ${
    nameOf(approaches, c.against)}.`;
}

export function describeScore(score: ResultQuestion["approaches"][string]): string {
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
  marks: { approach: Approach; at: number; crossed: boolean; details: string }[];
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
      return { approach, at: (score.medianSeconds / end) * 100, crossed: !isRight(score), details: `${approach.name}: ${describeScore(score)}` };
    }),
  };
}
