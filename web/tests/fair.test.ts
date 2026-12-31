// Every claim in the sentences about the fair test, checked against the numbers it rests on.
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { test } from "node:test";
import type { FairData, FairPart } from "../src/data.ts";
import { agentAtBest, bars, headline, isClear, resultSentences, smallSentences, teamSentences } from "../src/fair.ts";

const data = JSON.parse(readFileSync(new URL("../public/data/fair.json", import.meta.url), "utf8")) as FairData;
const { full, small, models } = data;
const PAIRS = { agentVsSearch: ["agentic", "standard"], teamVsSearch: ["team", "standard"], teamVsAgent: ["team", "agentic"] } as const;
const pairs = Object.keys(PAIRS) as (keyof typeof PAIRS)[];

test("every average follows from the right answers per model", () => {
  for (const part of [full, small]) for (const s of part.scorings) for (const pair of pairs) {
    const [one, other] = PAIRS[pair];
    const gaps = models.map((m) => (s.right[m.id]![one]! - s.right[m.id]![other]!) / part.questions);
    assert.ok(Math.abs(gaps.reduce((a, b) => a + b, 0) / gaps.length - s[pair].difference) < 1e-9, `${s.scoredBy} ${pair}`);
  }
});

test("the sentences say this", () => {
  assert.equal(headline(full), "On 80 new questions the agent wasn't worth it, and a team of agents didn't clearly beat one search either");
  assert.equal(resultSentences(data), "Averaged over three models, the agent got fewer right than one search in all seven ways of scoring, " +
    "by 6 to 11 points in 100. That is a clear loss by the keyword check and if partly right answers count as right, but not if they count as wrong. The team got " +
    "2 to 5 points more than one search, which this test can't tell from chance, and took about 4 to 5.5 times as long.");
  assert.equal(teamSentences(data), "The team was ahead of one search in all seven, but never clearly. That lead comes from the two larger " +
    "models: with llama3.2 3B it was ahead in only two. The team was also ahead of the agent in all seven, and clearly in six. It just misses in the other one, the settled marks with partly right answers counted as wrong: the range " +
    "leaves out zero, but the exact test doesn't agree. So by the rule set before the test, whether the team is better than the agent " +
    "depends on the scoring.");
  assert.equal(smallSentences(data), "Of the 80 questions, 19 were asked again on documents short enough to paste whole. With so few, none " +
    "of the comparisons above is clear. The number right with everything pasted in was 19 with qwen3.5 9B and 17 to 19 with gemma4 12B, but " +
    "only 8 to 12 with llama3.2 3B, by the settled marks. It was also the slowest approach with every model. Comparing it wasn't planned, " +
    "so no winner is named. On the full documents, pasting everything didn't fit.");
  assert.equal(agentAtBest(full), "+0.8");
});

test("the agent is behind one search in every scoring, clearly only if partly right answers don't count as wrong", () => {
  assert.equal(full.scorings.length, 7);
  for (const { agentVsSearch: c, partlyRightCounts } of full.scorings) {
    assert.ok(c.difference < 0);
    assert.equal(c.conclusion.startsWith("clear loss"), partlyRightCounts !== "wrong");
    // Not worth it: the whole range is below a gain of 10 points.
    assert.ok(c.high < 0.1 && c.conclusion.endsWith("not worth it"));
  }
});

test("for each of the two larger models alone, whether the agent is worth it depends on the scoring", () => {
  const saved = JSON.parse(readFileSync(new URL(`../../${data.source}`, import.meta.url), "utf8"));
  const said = saved.main.conclusions.agent_vs_search.models as Record<string, string>;
  assert.deepEqual(models.map((m) => said[m.id]!.includes("whether it is worth it depends on the scoring")), [false, true, true]);
});

test("the team is ahead of one search in every scoring, but never clearly", () => {
  for (const { teamVsSearch: c } of full.scorings) assert.ok(c.difference > 0 && c.low < 0 && !isClear(c));
});

test("the two larger models put the team ahead of one search in every scoring, the smallest only in some", () => {
  const ahead = models.map((m) => full.scorings.filter((s) => s.right[m.id]!.team! > s.right[m.id]!.standard!).length);
  assert.deepEqual(ahead, [2, 7, 7]);
});

test("the team is ahead of the agent in every scoring, clearly in all but one", () => {
  for (const { teamVsAgent: c } of full.scorings) assert.ok(c.difference > 0 && c.low > 0);
  assert.deepEqual(full.scorings.filter((s) => !isClear(s.teamVsAgent)).map((s) => [s.scoredBy, s.partlyRightCounts]), [["settled", "wrong"]]);
});

test("nothing is clear in the small test, where pasting everything was slowest", () => {
  for (const s of small.scorings) for (const pair of pairs) assert.ok(!isClear(s[pair]));
  for (const { bars: four } of bars(data, small)) {
    assert.deepEqual(four.map((b) => b.approach.name), ["Single search", "Agent", "Team", "Paste everything"]);
    assert.ok(four.slice(0, 3).every((b) => b.seconds < four[3]!.seconds));
  }
});

test("a time range covers every model", () => {
  const slower = (part: FairPart) => ({ ...data, full: { ...part, medianSeconds: Object.fromEntries(models.map((m, i) =>
    [m.id, { standard: 2, team: [6.1, 6, 5.9][i]! }])) } });
  assert.ok(resultSentences(slower(full)).endsWith("took about 3 times as long."));
});
