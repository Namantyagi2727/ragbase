import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { test } from "node:test";
import type { RaceData, Sentence } from "../src/data.ts";
import { cutDocument, documentsOf, firstCited, foundBy, isHighlighted, ranCheck, resultSentence, searchesStarted, splitCitations, stepAt, timesAsLong } from "../src/race.ts";

const data = JSON.parse(readFileSync(new URL("../public/data/race.json", import.meta.url), "utf8")) as RaceData;
const run = (question: string, approach: string) => data.questions.find((q) => q.id === question)!.runs[approach]!;
const runs = data.questions.flatMap((q) => Object.values(q.runs));
const passages = data.documents.flatMap((d) => d.passages);

test("every run ends at its recorded time, and its steps never overlap", () => {
  for (const r of runs) {
    assert.ok(r.seconds > 0);
    assert.ok(Math.abs(r.steps.at(-1)!.end - r.seconds) < 0.02);
    r.steps.reduce((end, s) => { assert.ok(s.start >= end && s.end >= s.start); return s.end; }, 0);
  }
});

test("every passage a run found, used or cited exists", () => {
  const known = new Set(passages.map((p) => p.id));
  for (const r of runs)
    for (const id of [...r.found, ...r.used, ...r.sentences.flatMap((s) => s.cites)]) assert.ok(known.has(id), id);
});

test("by the end, the steps have found exactly the passages the run recorded", () => {
  for (const r of runs) assert.deepEqual(foundBy(r, r.seconds).toSorted(), r.found.toSorted());
});

test("the step under way follows the clock and stops when the answer is in", () => {
  const agent = run("V01", "agentic");
  assert.equal(stepAt(agent, 0)?.kind, "plan");
  assert.equal(stepAt(agent, 1)?.kind, "write");
  assert.equal(stepAt(agent, 3.5)?.kind, "check again");
  assert.equal(stepAt(agent, agent.seconds), undefined);
});

test("a second search counts as another sweep even when it finds nothing new", () => {
  const agent = run("T02", "agentic");
  assert.equal(searchesStarted(agent, 1).length, 1);
  assert.equal(searchesStarted(agent, agent.seconds).length, 2);
  assert.equal(foundBy(agent, 1).length, foundBy(agent, agent.seconds).length);
});

test("a run counts as checked when a check ran, even if no sentence has a result", () => {
  assert.equal(ranCheck(run("M01", "agentic")), false);
  assert.equal(ranCheck(run("U01", "standard")), false);
  const agent = run("F01", "agentic");
  assert.equal(ranCheck({ ...agent, sentences: agent.sentences.map((s) => ({ ...s, check: "none" as const })) }), true);
});

test("cutting a document keeps every character, and used wins where passages overlap", () => {
  const handbook = data.documents.find((d) => d.id === "driver_safety_handbook.pdf")!;
  const [first, second] = handbook.passages;
  assert.ok(second!.start < first!.end, "these two passages overlap");
  const pieces = cutDocument(handbook, [first!.id], [second!.id]);
  assert.equal(pieces.map((p) => p.text).join(""), handbook.text);
  assert.equal(pieces.filter((p) => p.mark === "used").map((p) => p.text).join(""),
    handbook.text.slice(second!.start, second!.end));
});

test("a document without marks stays in one piece", () => {
  const doc = data.documents[0]!;
  assert.deepEqual(cutDocument(doc, [], []), [{ text: doc.text, mark: undefined, passage: undefined }]);
});

test("only sentences that point to a passage and aren't in doubt get a highlight", () => {
  const sentence = (cites: string[], check: Sentence["check"]) => isHighlighted({ text: "", cites, check });
  assert.equal(sentence(["0.0"], "none"), true);
  assert.equal(sentence(["0.0"], "confirmed"), true);
  assert.equal(sentence(["0.0"], "unconfirmed"), false);
  assert.equal(sentence([], "none"), false);
});

test("a sentence that cites two policies opens both, and a refusal opens none", () => {
  const compare = run("V01", "standard");
  assert.deepEqual(documentsOf(compare.sentences[firstCited(compare)!]!, data.documents).map((d) => d.title),
    ["Travel policy 2023", "Travel policy 2024"]);
  assert.equal(firstCited(run("U01", "standard")), undefined);
});

test("every sentence that opens a page shows a citation number, and no other sentence does", () => {
  for (const s of runs.flatMap((r) => r.sentences)) assert.equal(splitCitations(s.text).length > 1, s.cites.length > 0, s.text);
  assert.deepEqual(splitCitations("Up to $200 [1, 3]."), ["Up to $200 ", "[1, 3]", "."]);
});

test("the time ratio reads as plain words", () => {
  assert.deepEqual([2.17, 1.96, 3.1, 2.4, 1.5, 1.2, 1.04, 0.97].map(timesAsLong), ["about twice as long", "about twice as long",
    "about 3 times as long", "about 2.5 times as long", "about 1.5 times as long", "about 1.2 times as long", "about as long", "about as long"]);
});

test("the result sentence follows the data, whichever way it goes", () => {
  const b = data.benchmark;
  const timed = (verdict: string, agent: number) => resultSentence({ ...b, questions: 40, verdict, approaches: {
    standard: { ...b.approaches.standard!, medianSeconds: 1 }, agentic: { ...b.approaches.agentic!, medianSeconds: agent } } });
  assert.equal(timed("no clear difference", 2.17),
    "In the full test of 40 questions there was no clear difference in correct answers, and the agent took about twice as long.");
  assert.equal(timed("Single search was right more often", 3),
    "The single search was right more often in the full test of 40 questions, and the agent took about 3 times as long.");
  assert.equal(timed("Agent was right more often", 1),
    "The agent was right more often in the full test of 40 questions, and the agent took about as long.");
  assert.ok(resultSentence(b).includes(`${b.questions} questions`) && resultSentence(b).toLowerCase().includes(b.verdict.toLowerCase()));
});
