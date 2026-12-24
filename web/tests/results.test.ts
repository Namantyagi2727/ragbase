import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { test } from "node:test";
import type { Figures, RaceData, ResultsData, Scoring, Tally, Verdict } from "../src/data.ts";
import { viewAt } from "../src/race.ts";
import { answer, chartRow, clearSentence, describeScore, disagreement, groupQuestions, isRight, onlyRight, scoringGroups, shownScoring, signed,
  timeSentence, timesAsLong, timeTicks } from "../src/results.ts";
import { CASES } from "./cases.ts";

const read = (file: string) => JSON.parse(readFileSync(new URL(`../public/data/${file}`, import.meta.url), "utf8"));
const { approaches, results } = read("results.json") as ResultsData;
const result = results[0]!;
const shown = result.scorings.find((s) => s.shown)!;

const verdict = (winner: string | null, wrong: string | null, right: string | null): Verdict =>
  ({ winner, clearIfPartlyRightIsWrong: wrong, clearIfPartlyRightIsRight: right });
const waits = (agentic: number, standard = 1): Record<string, Figures> => {
  const figures = (medianSeconds: number) => ({ answers: 3, correct: 3, medianSeconds, modelCalls: 1 });
  return { agentic: figures(agentic), standard: figures(standard) };
};

test("the sentence at the top of both views says what the data supports", () => {
  assert.equal(answer(result, "On these 42 questions"),
    "On these 42 questions the agent got fewer right than one search, and took about twice as long");
  const { benchmark } = read("race.json") as RaceData;
  assert.deepEqual([benchmark.verdict, benchmark.approaches, benchmark.questions], [result.verdict, result.approaches, result.questions.length]);
});

test("the sentence at the top names whoever the verdict names, or nobody", () => {
  const say = (winner: string | null, agent: number) => answer({ verdict: verdict(winner, winner, winner), approaches: waits(agent) }, "Here");
  assert.equal(say("standard", 3), "Here the agent got fewer right than one search, and took about 3 times as long");
  assert.equal(say("agentic", 1), "Here the agent got more right than one search, and took about as long");
  assert.equal(say(null, 2.17), "Here there was no clear difference in right answers, and the agent took about twice as long");
});

test("the next sentence says how far that depends on partly right answers", () => {
  assert.equal(clearSentence(result.verdict), "If partly right answers count as wrong, both readings show a clear gap. " +
    "If they count as right, the gap isn't clear.");
  assert.equal(clearSentence(verdict("agentic", null, "agentic")), "If partly right answers count as right, both readings show a clear gap. " +
    "If they count as wrong, the gap isn't clear.");
  assert.equal(clearSentence(verdict("standard", "standard", "standard")),
    "However partly right answers are counted, both readings show a clear gap.");
  assert.equal(clearSentence(verdict(null, null, null)),
    "However partly right answers are counted, the two readings don't both show a clear gap.");
  for (const split of [verdict(null, "standard", "agentic"), verdict(null, "standard", null)])
    assert.equal(clearSentence(split), "The readings point different ways, depending on how partly right answers are counted.");
});

test("the time ratio reads as plain words", () => {
  assert.deepEqual([2.17, 1.96, 3.1, 2.4, 1.5, 1.2, 1.04, 0.97].map(timesAsLong), ["about twice as long", "about twice as long",
    "about 3 times as long", "about 2.5 times as long", "about 1.5 times as long", "about 1.2 times as long", "about as long", "about as long"]);
});

test("the time sentence gives both medians, whichever is longer", () => {
  assert.equal(timeSentence(result), "The median wait was 1.82\u00a0s for the agent, against 0.82\u00a0s for the single search.");
  assert.equal(timeSentence({ approaches: waits(0.5, 2) }), "The median wait was 0.50\u00a0s for the agent, against 2.00\u00a0s for the single search.");
});

test("a difference keeps its sign, and one that rounds to nothing has none", () => {
  assert.deepEqual([-0.135, 0.008, 0, -0.0001].map(signed), ["\u221213.5", "+0.8", "0.0", "0.0"]);
});

test("the scores come with the keyword check first, and one of them is named as the page's own", () => {
  assert.deepEqual(scoringGroups(result.scorings).map((g) => [g.count, g.rows.map((r) => r.name)]), [
    [null, ["Keyword check"]], ["wrong", ["First reading", "Second reading"]], ["right", ["First reading", "Second reading"]]]);
  assert.equal(result.scorings.filter((s) => s.shown).length, 1);
  assert.equal(shownScoring(result.scorings), "the first reading, with partly right answers counted as wrong");
  assert.equal(shownScoring([{ ...shown, scoredBy: "keywords", partlyRightCounts: null } as Scoring]), "the keyword check");
});

test("every total and every question follows the scoring the page names", () => {
  assert.deepEqual([shown.scoredBy, shown.partlyRightCounts], ["reading_1", "wrong"]);
  for (const a of approaches) {
    assert.equal(result.approaches[a.id]!.correct, shown.right[a.id]);
    for (const q of result.questions) assert.equal(q.approaches[a.id]!.correct, q.approaches[a.id]!.marks.reading_1.right, q.id);
    for (const s of result.scorings) {
      const total = result.questions.reduce((n, q) => {
        const tally = q.approaches[a.id]!.marks[s.scoredBy];
        return n + tally.right + (s.partlyRightCounts === "right" ? tally.mixed : 0);
      }, 0);
      assert.equal(total, s.right[a.id], `${s.scoredBy} ${s.partlyRightCounts} ${a.id}`);
    }
  }
});

test("a row says so when the scorings disagree or a run is partly right, and only then", () => {
  const tally = (right: number, mixed: number, wrong: number): Tally => ({ right, mixed, wrong });
  const say = (keywords: Tally, reading_1: Tally, reading_2: Tally) =>
    disagreement({ answers: 3, correct: reading_1.right, medianSeconds: 1, modelCalls: 1, marks: { keywords, reading_1, reading_2 } });
  assert.equal(say(tally(3, 0, 0), tally(3, 0, 0), tally(3, 0, 0)), undefined);
  assert.equal(say(tally(1, 0, 2), tally(1, 0, 2), tally(1, 0, 2)), undefined);
  assert.equal(say(tally(0, 0, 3), tally(0, 2, 1), tally(0, 2, 1)), "Both readings: 2 partly right, 1 wrong. Keyword check: 3 wrong.");
  assert.equal(say(tally(3, 0, 0), tally(1, 0, 2), tally(1, 0, 2)), "Both readings: 1 right, 2 wrong. Keyword check: 3 right.");
  assert.equal(say(tally(2, 0, 1), tally(1, 1, 1), tally(1, 2, 0)),
    "First reading: 1 right, 1 partly right, 1 wrong. Second reading: 1 right, 2 partly right. Keyword check: 2 right, 1 wrong.");
  assert.equal(say(tally(0, 0, 3), tally(0, 0, 3), tally(0, 3, 0)),
    "First reading: 3 wrong. Second reading: 3 partly right. Keyword check: 3 wrong.");
});

test("only a question that one approach alone got right gets a label", () => {
  const only = result.questions.map((q) => onlyRight(q, approaches)?.id).filter(Boolean);
  assert.deepEqual(only, Array(8).fill("standard"));
  for (const q of result.questions) {
    const right = approaches.filter((a) => isRight(q.approaches[a.id]!));
    assert.equal(onlyRight(q, approaches)?.id, right.length === 1 ? right[0]!.id : undefined, q.id);
  }
});

test("groups keep every question and run from the biggest difference in right answers to the smallest", () => {
  const groups = groupQuestions(result, approaches);
  assert.equal(groups.flatMap((g) => g.questions).length, result.questions.length);
  for (const a of approaches)
    assert.equal(groups.reduce((n, g) => n + g.totals[a.id]!.correct, 0), result.approaches[a.id]!.correct);
  const gaps = groups.map((g) => Math.abs(g.totals.agentic!.correct - g.totals.standard!.correct));
  assert.deepEqual(gaps, gaps.toSorted((a, b) => b - a));
  for (const g of groups) assert.notEqual(g.name, g.category.replaceAll("_", " "), `${g.category} needs a plain name`);
});

const races = (read("race.json") as RaceData).questions.map((q) => q.id);

test("the rows written out by hand show their own question, race, label, crosses and disagreements", () => {
  for (const c of CASES) {
    const row = chartRow(result.questions.find((q) => q.id === c.id)!, approaches, races, 8);
    assert.deepEqual([row.text, row.href, row.label, row.marks.filter((m) => m.crossed).map((m) => m.approach.id), row.marks.map((m) => m.note)],
      [c.text, c.href, c.label, c.crossed, c.notes], c.id);
  }
});

test("every row places and crosses out each approach by its own numbers", () => {
  for (const q of result.questions) {
    const row = chartRow(q, approaches, races, 8);
    assert.deepEqual([row.id, row.text, row.href], [q.id, q.question, races.includes(q.id) ? `#race-${q.id}` : undefined]);
    assert.deepEqual(row.marks.map((m) => m.approach.id), approaches.map((a) => a.id));
    for (const m of row.marks) {
      const score = q.approaches[m.approach.id]!;
      assert.ok(Math.abs(m.at - score.medianSeconds * 12.5) < 1e-9, q.id);
      assert.equal(m.crossed, score.correct < 2, q.id);
      assert.ok(m.details.startsWith(`${m.approach.name}: right in ${score.correct} of 3 runs, ${score.medianSeconds.toFixed(2)}`), q.id);
    }
  }
});

test("the time axis covers the longest wait with at most five round numbers", () => {
  assert.deepEqual(timeTicks(7.425), [0, 2, 4, 6, 8]);
  assert.deepEqual(timeTicks(0.9), [0, 1]);
  assert.deepEqual(timeTicks(63), [0, 20, 40, 60, 80]);
});

test("a row's details say how many runs were right", () => {
  assert.equal(describeScore({ answers: 3, correct: 2, medianSeconds: 1.456, modelCalls: 1 }), "right in 2 of 3 runs, 1.46\u00a0s, 1 model call");
});

test("an address opens the results, one race, or the first race", () => {
  assert.deepEqual(viewAt("#results"), { results: true, question: undefined });
  assert.deepEqual(viewAt("#scores"), { results: true, question: undefined });
  assert.deepEqual(viewAt("#race-V02"), { results: false, question: "V02" });
  assert.deepEqual(viewAt(""), { results: false, question: undefined });
});

test("every recorded race has a row to open it from", () => {
  const ids = new Set(result.questions.map((q) => q.id));
  for (const id of races) assert.ok(ids.has(id), id);
});
