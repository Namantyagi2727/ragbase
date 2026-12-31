// The shape of public/data/fair.json, race.json and results.json, written by scripts/export_web_data.py.

export type Color = "yellow" | "green" | "blue" | "pink";

export interface Approach { id: string; name: string; color: Color }
export interface Passage { id: string; start: number; end: number }
export interface Doc { id: string; title: string; text: string; passages: Passage[] }

export interface Search { documents: string[]; new: number }
export interface Step {
  kind: "plan" | "search" | "write" | "check" | "rewrite" | "check again" | "search and write";
  start: number;
  end: number;
  searches?: Search[];
  found?: string[];
}

export interface Sentence {
  text: string;
  cites: string[];
  /** What the approach's own check said. "none": nothing, because no check ran, it stopped before this sentence, or the
   *  sentence is a refusal, which makes no claim to confirm. */
  check: "none" | "confirmed" | "unconfirmed";
  missing?: string[];
  newParagraph?: boolean;
}

export interface Run {
  seconds: number;
  modelCalls: number;
  searches: number;
  found: string[];
  used: string[];
  steps: Step[];
  sentences: Sentence[];
  notes: string[];
}

export interface Question {
  id: string;
  title: string;
  question: string;
  checkedAnswer: string;
  takeaway: string;
  runs: Record<string, Run>;
}

export interface RaceData {
  recorded: { date: string; model: string; commit: string; machine: string };
  benchmark: {
    source: string;
    date: string;
    model: string;
    questions: number;
    verdict: Verdict;
    approaches: Record<string, Figures>;
  };
  approaches: Approach[];
  documents: Doc[];
  questions: Question[];
}

export interface Score { answers: number; correct: number }
export interface Figures extends Score { medianSeconds: number; modelCalls: number }

/** How one way of scoring marked a question's runs. "mixed" is "partly right" on the page: the right
 *  answer is there, but it is contradicted, incomplete or mixed with something false. */
export interface Tally { right: number; mixed: number; wrong: number }
export interface QuestionFigures extends Figures { marks: { keywords: Tally; reading_1: Tally; reading_2: Tally } }
export interface ResultQuestion { id: string; category: string; question: string; approaches: Record<string, QuestionFigures> }

/** Which approach got more right: its id, or null when that isn't clear. Decided in scripts/export_web_data.py. */
export interface Verdict {
  winner: string | null;
  /** Who is clearly ahead in both readings, with partly right answers counted as wrong, then as right. */
  clearIfPartlyRightIsWrong: string | null;
  clearIfPartlyRightIsRight: string | null;
}

/** One way of scoring every answer. `difference`, `low` and `high` are the agent's share of right answers minus the
 *  single search's: -0.04 is 4 points in 100 fewer. */
export interface Scoring {
  scoredBy: "keywords" | "reading_1" | "reading_2";
  /** How partly right answers count. The keyword check doesn't notice them. */
  partlyRightCounts: "right" | "wrong" | null;
  /** The scoring behind every other number in the file. */
  shown: boolean;
  answers: number;
  right: Record<string, number>;
  difference: number;
  low: number;
  high: number;
  /** The exact test on the questions that only one approach got right in most runs, or null if there are none. */
  p: number | null;
}

export interface Result {
  source: string;
  readingsSource: string;
  model: string;
  repeats: number;
  approaches: Record<string, Figures>;
  verdict: Verdict;
  scorings: Scoring[];
  /** Answers the keyword check passed although both readings found them wrong. */
  keywordsPassedWrong: Record<string, number>;
  questions: ResultQuestion[];
}

export interface ResultsData { approaches: Approach[]; results: Result[] }

/** One approach's share of right answers minus another's, averaged over the models: -0.108 is 10.8 points in 100 fewer. */
export interface Comparison {
  difference: number;
  low: number;
  high: number;
  /** Decided in evals/fair_report.py: "not shown", or "clear gain", "clear loss" and "not worth it" where they hold. */
  conclusion: string;
}

/** One way of scoring every answer of the fair test. */
export interface FairScoring {
  /** "settled" is the two readings, with their disagreements settled. */
  scoredBy: Scoring["scoredBy"] | "settled";
  partlyRightCounts: Scoring["partlyRightCounts"];
  /** Right answers for each model and approach. */
  right: Record<string, Record<string, number>>;
  agentVsSearch: Comparison;
  teamVsSearch: Comparison;
  teamVsAgent: Comparison;
}

export interface FairPart {
  questions: number;
  scorings: FairScoring[];
  /** For each model and approach. */
  medianSeconds: Record<string, Record<string, number>>;
}

/** The newer test: `full` has all the questions, `small` some of them again on documents short enough to paste whole. */
export interface FairData {
  source: string;
  approaches: Approach[];
  models: { id: string; name: string }[];
  full: FairPart;
  small: FairPart;
}

export async function load<T>(file: string): Promise<T> {
  const response = await fetch(`${import.meta.env.BASE_URL}data/${file}`);
  if (!response.ok) throw new Error(`${file}: ${response.status}`);
  return (await response.json()) as T;
}
