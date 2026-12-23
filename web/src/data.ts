// The shape of public/data/race.json and results.json, written by scripts/export_web_data.py.

export type Color = "yellow" | "green" | "pink";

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
    /** "no clear difference", or a sentence such as "Agent was right more often". */
    verdict: string;
    approaches: Record<string, Figures>;
  };
  approaches: Approach[];
  documents: Doc[];
  questions: Question[];
}

export interface Score { answers: number; correct: number }
export interface Figures extends Score { medianSeconds: number; modelCalls: number }
export interface ResultQuestion { id: string; category: string; question: string; approaches: Record<string, Figures> }

/** `difference`, `low` and `high` are shares of correct answers: -0.04 is 4 points in 100 fewer. */
export interface Comparison {
  approach: string;
  against: string;
  same: number;
  difference: number;
  low: number;
  high: number;
  /** "no clear difference", or a sentence such as "Agent was right more often". */
  verdict: string;
}

export interface Result {
  source: string;
  model: string;
  repeats: number;
  approaches: Record<string, Figures>;
  comparisons: Comparison[];
  questions: ResultQuestion[];
}

export interface ResultsData { approaches: Approach[]; results: Result[] }

export async function load<T>(file: string): Promise<T> {
  const response = await fetch(`${import.meta.env.BASE_URL}data/${file}`);
  if (!response.ok) throw new Error(`${file}: ${response.status}`);
  return (await response.json()) as T;
}
