// Draws the results chart and table as the page does, and compares what comes out with the data files.
import assert from "node:assert/strict";
import { mkdtempSync, readFileSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { after, test } from "node:test";
import { fileURLToPath } from "node:url";
import { createElement } from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { createServer } from "vite";
import type { FairData, RaceData, ResultsData } from "../src/data.ts";
import { groupQuestions } from "../src/results.ts";
import { CASES } from "./cases.ts";

const read = (file: string) => JSON.parse(readFileSync(new URL(`../public/data/${file}`, import.meta.url), "utf8"));
const { approaches, results } = read("results.json") as ResultsData;
const result = results[0]!;
const fair = read("fair.json") as FairData;
const races = (read("race.json") as RaceData).questions.map((q) => q.id);
const groups = groupQuestions(result, approaches);

// Node can't load .tsx files, so the page's own build tool does it. Its cache goes in a temporary folder, so the tests
// can run while the development server is open.
const cacheDir = mkdtempSync(join(tmpdir(), "ragbase-web-"));
const vite = await createServer({
  root: fileURLToPath(new URL("..", import.meta.url)), cacheDir, appType: "custom", logLevel: "error",
  server: { middlewareMode: true, hmr: false, ws: false, watch: null }, optimizeDeps: { noDiscovery: true },
});
after(async () => {
  await vite.close();
  rmSync(cacheDir, { recursive: true, force: true });
});
const { WaitChart } = await vite.ssrLoadModule("/src/WaitChart.tsx") as typeof import("../src/WaitChart.tsx");
const { NumbersTable } = await vite.ssrLoadModule("/src/NumbersTable.tsx") as typeof import("../src/NumbersTable.tsx");

const { ScoreTable } = await vite.ssrLoadModule("/src/ScoreTable.tsx") as typeof import("../src/ScoreTable.tsx");
const { FairChart } = await vite.ssrLoadModule("/src/FairChart.tsx") as typeof import("../src/FairChart.tsx");
const { FairTable } = await vite.ssrLoadModule("/src/FairTable.tsx") as typeof import("../src/FairTable.tsx");
const { ResultsView } = await vite.ssrLoadModule("/src/ResultsView.tsx") as typeof import("../src/ResultsView.tsx");

const plain = (html: string) => html.replace(/<[^>]+>/g, "").replaceAll("&#x27;", "'").replaceAll("&amp;", "&");
const chart = renderToStaticMarkup(createElement(WaitChart, { groups, approaches, races }));
const table = renderToStaticMarkup(createElement(NumbersTable, { result, groups, approaches }));

const rows = new Map(chart.split('<div data-row="').slice(1).map((html) => {
  const asked = /<p class="asked">(.*?)<\/p>/.exec(html)![1]!;
  const label = /<strong>(.*?)<\/strong>/.exec(asked);
  return [html.slice(0, html.indexOf('"')), {
    text: plain(asked.replace(/<strong>.*/, "")),
    href: /<a href="([^"]*)"/.exec(asked)?.[1],
    label: label ? plain(label[1]!) : undefined,
    marks: [...html.matchAll(/<svg class="mark (\w+)".*?style="left:([\d.]+)%".*?<\/svg>/g)].map((m) =>
      ({ id: approaches.find((a) => a.color === m[1])!.id, at: Number(m[2]), crossed: m[0].includes('class="cross"') })),
  }];
}));

test("the drawn chart shows the rows written out by hand", () => {
  for (const c of CASES) {
    const { text, href, label, marks } = rows.get(c.id)!;
    assert.deepEqual([text, href, label, marks.filter((m) => m.crossed).map((m) => m.id)], [c.text, c.href, c.label, c.crossed], c.id);
  }
});

test("the drawn chart matches the data on every row", () => {
  const end = Number(/([\d.]+) s<\/span><\/div>/.exec(chart)![1]);
  assert.equal(rows.size, result.questions.length);
  for (const q of result.questions) {
    const { text, href, marks } = rows.get(q.id)!;
    assert.deepEqual([text, href], [q.question, races.includes(q.id) ? `#race-${q.id}` : undefined]);
    assert.deepEqual(marks.map((m) => m.id), approaches.map((a) => a.id));
    for (const m of marks) {
      assert.ok(Math.abs((m.at / 100) * end - q.approaches[m.id]!.medianSeconds) < 1e-6, `${q.id} ${m.id}`);
      assert.equal(m.crossed, q.approaches[m.id]!.correct < 2, `${q.id} ${m.id}`);
    }
  }
});

test("each group's line gives every approach its own count of right runs", () => {
  const lines = [...chart.matchAll(/<h3>(.*?)<\/h3><p>(.*?)<\/p>/g)].map((m) => [plain(m[1]!), plain(m[2]!)]);
  assert.equal(lines.length, groups.length);
  for (const g of groups) {
    const line = lines.find(([name]) => name === g.name)![1]!;
    const counts = [...line.matchAll(/(\d+) of (\d+)/g)].map((m) => [Number(m[1]), Number(m[2])]);
    assert.deepEqual(counts, approaches.map((a) => {
      const scores = result.questions.filter((q) => q.category === g.category).map((q) => q.approaches[a.id]!);
      return [scores.reduce((n, x) => n + x.correct, 0), scores.reduce((n, x) => n + x.answers, 0)];
    }), g.name);
  }
});

test("the drawn table gives every question its own numbers", () => {
  const drawn = new Map(table.split("<tbody>").map((html) =>
    [plain(/<th[^>]*>(.*?)<\/th>/.exec(html)?.[1] ?? ""), [...html.matchAll(/<tr><th scope="row">.*?<\/tr>/g)].map((line) =>
      [...line[0].matchAll(/<t[hd][^>]*>(.*?)<\/t[hd]>/g)].map((cell) => plain(cell[1]!)))]));
  for (const { question, approaches: scores } of [...result.questions, { question: `All ${result.questions.length} questions`, approaches: result.approaches }])
    assert.deepEqual(drawn.get(question), approaches.map((a) => {
      const s = scores[a.id]!;
      return [a.name, `${s.correct} of ${s.answers}`, s.medianSeconds.toFixed(2), s.modelCalls.toFixed(1)];
    }), question);
});

test("the table shows a disagreement under the approach it is about", () => {
  const line = table.split("<tbody>").find((html) => plain(html).startsWith(CASES.find((c) => c.id === "V03")!.text))!;
  const [search, agent] = line.split('<th scope="row">').slice(1).map(plain);
  assert.ok(!search!.includes("reading") && agent!.endsWith("Both readings: 3 wrong. Keyword check: 3 right."));
});

test("the score table has all five scorings, as python -m evals.readings prints them", () => {
  const drawn = renderToStaticMarkup(createElement(ScoreTable, { scorings: result.scorings, approaches }));
  const lines = [...drawn.matchAll(/<tr>(<th scope="row">.*?)<\/tr>/g)].map((m) =>
    [...m[1]!.matchAll(/<t[hd][^>]*>(.*?)<\/t[hd]>/g)].map((cell) => plain(cell[1]!).replaceAll("\u2212", "-")));
  assert.deepEqual(lines, [
    ["Keyword check", "104", "99", "-4.0 (-11.1 to +2.4)"],
    ["First reading, used here", "107", "89", "-14.3 (-24.6 to -5.6)"],
    ["Second reading", "108", "91", "-13.5 (-23.8 to -4.8)"],
    ["First reading", "113", "99", "-11.1 (-21.4 to -1.6)"],
    ["Second reading", "116", "105", "-8.7 (-19.0 to +0.8)"],
  ]);
});

const cellsOf = (html: string) => [...html.matchAll(/<tr>(<th scope="row">.*?)<\/tr>/g)].map((m) =>
  [...m[1]!.matchAll(/<t[hd][^>]*>(.*?)<\/t[hd]>/g)].map((cell) => plain(cell[1]!).replaceAll("\u2212", "-").replaceAll("\u00a0", " ")));

test("the new test's chart says each bar in words and draws it from the first number to the second", () => {
  const drawn = renderToStaticMarkup(createElement(FairChart, { data: fair }));
  assert.deepEqual(cellsOf(drawn), [
    ["Single search", "35 to 44", "4.9 s"], ["Agent", "23 to 34", "10.3 s"], ["Team", "22 to 45", "26.9 s"],
    ["Single search", "46 to 61", "12.9 s"], ["Agent", "45 to 53", "23.0 s"], ["Team", "56 to 67", "48.8 s"],
    ["Single search", "52 to 65", "18.0 s"], ["Agent", "51 to 61", "22.6 s"], ["Team", "60 to 68", "73.0 s"],
  ]);
  const drawnBars = [...drawn.matchAll(/class="bar \w+" style="left:([\d.]+)%;right:([\d.]+)%"><b>(\d+)<\/b>.*?<b>(\d+)<\/b>/g)];
  assert.equal(drawnBars.length, 9);
  for (const [, left, right, low, high] of drawnBars)
    assert.deepEqual([Number(left) * 0.8, 80 - Number(right) * 0.8].map(Math.round), [Number(low), Number(high)]);
});

test("the new test's table has all seven scorings, and says which differences are clear", () => {
  assert.deepEqual(cellsOf(renderToStaticMarkup(createElement(FairTable, { scorings: fair.full.scorings }))), [
    ["Keyword check", "-10.8 clear -17.5 to -4.2", "+5.0 -2.5 to +12.9", "+15.8 clear +8.3 to +23.3"],
    ["First reading", "-5.8 -12.5 to +0.8", "+3.3 -4.6 to +11.7", "+9.2 clear +1.7 to +17.1"],
    ["Second reading", "-6.7 -13.3 to 0.0", "+1.7 -5.8 to +9.6", "+8.3 clear +1.3 to +15.8"],
    ["Settled marks", "-5.8 -12.9 to +0.8", "+2.1 -5.8 to +10.4", "+7.9 +0.4 to +15.4"],
    ["First reading", "-9.6 clear -15.8 to -3.8", "+3.3 -4.2 to +10.8", "+12.9 clear +5.8 to +20.4"],
    ["Second reading", "-9.6 clear -15.4 to -4.2", "+3.8 -3.3 to +10.8", "+13.3 clear +6.3 to +20.8"],
    ["Settled marks", "-9.2 clear -15.4 to -3.3", "+4.2 -2.9 to +11.7", "+13.3 clear +6.3 to +20.8"],
  ]);
});

const page = renderToStaticMarkup(createElement(ResultsView, { fair, earlier: read("results.json") as ResultsData, races, repo: "repo" }));

test("the results lead with the new test, and no heading skips a level", () => {
  const headings = [...page.matchAll(/<h(\d)[^>]*>(.*?)<\/h\d>/g)].map((m) => ({ level: Number(m[1]), text: plain(m[2]!) }));
  assert.deepEqual(headings.filter((h) => h.level < 3).map((h) => h.text), [
    "On 80 new questions the agent wasn't worth it, and a team of agents didn't clearly beat one search either",
    "The same answers, scored seven ways", "A smaller test, with everything pasted in", "Who scored it, and what the words mean",
    "An earlier test: 42 questions and one small model"]);
  assert.equal(headings[0]!.level, 1);
  assert.deepEqual(headings.slice(5).map((h) => h.level), Array(groups.length + 1).fill(3));
  assert.ok(page.indexOf('<h3 id="scores"') > page.indexOf("An earlier test"));
  for (const file of ["evals/published/2026-12-29_fair-test.json", "docs/EVALUATION.md"]) assert.ok(page.includes(`href="repo/blob/main/${file}"`), file);
});

test("the earlier test keeps its finding and says who scored the answers", () => {
  const view = plain(page.slice(page.indexOf("An earlier test")));
  assert.ok(view.includes("On these 42 questions the agent got fewer right than one search, and took about twice as long."));
  for (const words of ["A language model read", "No person marked all the answers", "the notes the agent adds after an answer were left out",
    "The readings were added after the keyword scores were known.", "Partly right means", "a language model can be wrong too",
    "wrong in most of its 3 runs, by the first reading, with partly right answers counted as wrong.",
    "It passed 8 of the agent's answers and 0 of the single search's that both readings found wrong."]) assert.ok(view.includes(words), words);
});
