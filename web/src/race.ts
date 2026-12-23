import type { Doc, RaceData, Run, Sentence, Step } from "./data.ts";
import { theVerdict } from "./results.ts";

/** The step under way at a moment, or undefined once the answer is in. */
export function stepAt(run: Run, seconds: number): Step | undefined {
  if (seconds >= run.seconds) return undefined;
  return run.steps.findLast((step) => step.start <= seconds) ?? run.steps[0];
}

/** Whether the approach checked its answer in this run, whatever the check found. */
export function ranCheck(run: Run): boolean {
  return run.steps.some((step) => step.kind === "check" || step.kind === "check again");
}

/** Searches that have started by a moment. */
export function searchesStarted(run: Run, seconds: number): Step[] {
  return run.steps.filter((step) => step.searches && step.start <= seconds);
}

/**
 * Passages found by a moment. A search on its own shows its passages when it ends.
 * Where searching and writing were recorded as one step, they show when it starts.
 */
export function foundBy(run: Run, seconds: number): string[] {
  return run.steps
    .filter((step) => step.found && (step.kind === "search" ? step.end : step.start) <= seconds)
    .flatMap((step) => step.found ?? []);
}

export type Mark = "found" | "used";
export interface Piece { text: string; mark: Mark | undefined; passage: string | undefined }

/** Cuts a document wherever a marked passage starts or ends. Passages can overlap; "used" wins over "found". */
export function cutDocument(doc: Doc, found: readonly string[], used: readonly string[]): Piece[] {
  const marked = doc.passages.filter((p) => found.includes(p.id) || used.includes(p.id));
  const edges = [...new Set([0, doc.text.length, ...marked.flatMap((p) => [p.start, p.end])])].sort((a, b) => a - b);
  const pieces: Piece[] = [];
  for (let i = 0; i < edges.length - 1; i++) {
    const [start, end] = [edges[i]!, edges[i + 1]!];
    const covering = marked.filter((p) => p.start <= start && p.end >= end);
    const best = covering.find((p) => used.includes(p.id)) ?? covering[0];
    const mark = best && (used.includes(best.id) ? "used" : "found");
    const last = pieces.at(-1);
    if (last && last.mark === mark && last.passage === best?.id) last.text += doc.text.slice(start, end);
    else pieces.push({ text: doc.text.slice(start, end), mark, passage: best?.id });
  }
  return pieces;
}

/** A sentence gets a highlight when it points to a passage and no check has cast doubt on it. */
export function isHighlighted(sentence: Sentence): boolean {
  return sentence.cites.length > 0 && sentence.check !== "unconfirmed";
}

/** Splits a sentence so that every second part is a citation number such as "[2]". */
export function splitCitations(text: string): string[] {
  return text.split(/(\[\d[\d,\s]*\])/);
}

export function documentsOf(sentence: Sentence, docs: readonly Doc[]): Doc[] {
  return docs.filter((doc) => doc.passages.some((p) => sentence.cites.includes(p.id)));
}

export function firstCited(run: Run): number | undefined {
  const index = run.sentences.findIndex((s) => s.cites.length > 0);
  return index < 0 ? undefined : index;
}

/** How long the agent took, as a multiple of the single search. */
export function timesAsLong(ratio: number): string {
  const rounded = ratio < 1.75 ? Math.round(ratio * 10) / 10 : Math.round(ratio * 2) / 2;
  if (rounded === 1) return "about as long";
  return rounded === 2 ? "about twice as long" : `about ${rounded} times as long`;
}

/** The full test's result in one sentence. */
export function resultSentence({ questions, verdict, approaches }: RaceData["benchmark"]): string {
  const test = `the full test of ${questions} questions`;
  const correct = verdict === "no clear difference" ? `In ${test} there was ${verdict} in correct answers`
    : `${theVerdict(verdict, true)} in ${test}`;
  return `${correct}, and the agent took ${timesAsLong(approaches.agentic!.medianSeconds / approaches.standard!.medianSeconds)}.`;
}

/** The view an address asks for: "#results", "#race-V02" for one question, or the race with its first question. */
export function viewAt(hash: string): { results: boolean; question: string | undefined } {
  return { results: hash === "#results", question: /^#race-(.+)$/.exec(hash)?.[1] };
}
