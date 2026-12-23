// The shape of public/data/race.json, written by scripts/export_web_data.py.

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
  /** What the approach's own check said. "none" means it ran no check. */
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
    repeats: number;
    same: number;
    onlyAgentCorrect: number;
    onlySearchCorrect: number;
    /** "no clear difference", or a sentence such as "Agent was right more often". */
    verdict: string;
    approaches: Record<string, { answers: number; correct: number; medianSeconds: number; modelCalls: number }>;
  };
  approaches: Approach[];
  documents: Doc[];
  questions: Question[];
}

export async function loadRace(): Promise<RaceData> {
  const response = await fetch(`${import.meta.env.BASE_URL}data/race.json`);
  if (!response.ok) throw new Error(`race.json: ${response.status}`);
  return (await response.json()) as RaceData;
}
