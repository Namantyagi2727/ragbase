import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { test } from "node:test";
import type { Comparison, RaceData, ResultsData } from "../src/data.ts";
import { viewAt } from "../src/race.ts";
import { describeScore, differenceSentence, groupQuestions, headline, onlyRight, timeSentence, timeTicks } from "../src/results.ts";

const read = (file: string) => JSON.parse(readFileSync(new URL(`../public/data/${file}`, import.meta.url), "utf8"));
const { approaches, results } = read("results.json") as ResultsData;
const result = results[0]!;
const comparison = result.comparisons[0]!;
const compared = (difference: number, low: number, high: number, verdict = "no clear difference"): Comparison =>
  ({ ...comparison, difference, low, high, verdict });
const sentence = (...c: Parameters<typeof compared>) => differenceSentence(compared(...c), approaches);

test("the sentence gives the difference, its range and the verdict", () => {
  assert.equal(sentence(-0.04, -0.111, 0.024), "The agent was right 4 percentage points less often than the single search, " +
    "but the likely range runs from 11 points less to 2 points more, so there is no clear difference.");
  assert.equal(sentence(0.01, -0.02, 0.05), "The agent was right 1 percentage point more often than the single search, " +
    "but the likely range runs from 2 points less to 5 points more, so there is no clear difference.");
  assert.equal(sentence(0, -0.03, 0.03), "The agent was right as often as the single search, " +
    "and the likely range runs from 3 points less to 3 points more, so there is no clear difference.");
  assert.equal(sentence(0, 0, 0), "The agent was right as often as the single search, " +
    "and the likely range runs from no difference to no difference, so there is no clear difference.");
});

test("a verdict that names a winner is used as it stands", () => {
  const lost = compared(-0.09, -0.15, -0.004, "Single search was right more often");
  assert.equal(differenceSentence(lost, approaches), "The agent was right 9 percentage points less often than the single search, " +
    "and the likely range runs from 15 points less to 0.4 points less, so the single search was right more often.");
  assert.equal(headline(lost, 42), "The single search was right more often");
  assert.match(sentence(0.12, 0.03, 0.2, "Agent was right more often"), /from 3 points more to 20 points more, so the agent was right more often\.$/);
});

test("the time sentence gives both medians, whichever is longer", () => {
  assert.equal(timeSentence(comparison, result, approaches),
    `A typical answer took the agent ${result.approaches.agentic!.medianSeconds.toFixed(2)}\u00a0s, against ${
      result.approaches.standard!.medianSeconds.toFixed(2)}\u00a0s for the single search.`);
  const { agentic, standard } = result.approaches;
  const swapped = { ...result, approaches: { agentic: { ...agentic!, medianSeconds: 0.5 }, standard: { ...standard!, medianSeconds: 2 } } };
  assert.equal(timeSentence(comparison, swapped, approaches), "A typical answer took the agent 0.50\u00a0s, against 2.00\u00a0s for the single search.");
});

test("the headline counts the questions where both came out the same", () => {
  assert.equal(headline(comparison, result.questions.length),
    `The two came out the same on ${comparison.same} of ${result.questions.length} questions`);
});

test("only the questions that split the two get a label, and they match the comparison", () => {
  const only = result.questions.map((q) => onlyRight(q, approaches)?.id).filter(Boolean);
  const { onlyApproachCorrect, onlyAgainstCorrect } = comparison as Comparison & Record<string, number>;
  assert.equal(only.filter((id) => id === comparison.approach).length, onlyApproachCorrect);
  assert.equal(only.filter((id) => id === comparison.against).length, onlyAgainstCorrect);
});

test("groups keep every question and run from the biggest difference in correct answers to the smallest", () => {
  const groups = groupQuestions(result, approaches);
  assert.equal(groups.flatMap((g) => g.questions).length, result.questions.length);
  for (const a of approaches)
    assert.equal(groups.reduce((n, g) => n + g.totals[a.id]!.correct, 0), result.approaches[a.id]!.correct);
  const gaps = groups.map((g) => Math.abs(g.totals[comparison.approach]!.correct - g.totals[comparison.against]!.correct));
  assert.deepEqual(gaps, gaps.toSorted((a, b) => b - a));
  for (const g of groups) assert.notEqual(g.name, g.category.replaceAll("_", " "), `${g.category} needs a plain name`);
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
  assert.deepEqual(viewAt("#race-V02"), { results: false, question: "V02" });
  assert.deepEqual(viewAt(""), { results: false, question: undefined });
});

test("every recorded race has a row to open it from", () => {
  const ids = new Set(result.questions.map((q) => q.id));
  for (const q of (read("race.json") as RaceData).questions) assert.ok(ids.has(q.id), q.id);
});
