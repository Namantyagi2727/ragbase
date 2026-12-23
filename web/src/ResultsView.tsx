import { useState } from "react";
import type { ResultsData } from "./data.ts";
import { differenceSentence, groupQuestions, headline, samenessSentence, timeSentence } from "./results.ts";
import { NumbersTable } from "./NumbersTable.tsx";
import { WaitChart } from "./WaitChart.tsx";

interface Props { data: ResultsData; races: string[]; repo: string }

export function ResultsView({ data, races, repo }: Props) {
  const [table, setTable] = useState(false);
  const { approaches } = data;
  const result = data.results[0]!;
  const comparison = result.comparisons[0]!;
  const groups = groupQuestions(result, approaches);
  const sizes = groups.map((g) => g.questions.length);
  return (
    <>
      <div className="intro finding">
        <h1>{headline(comparison, result.questions.length)}</h1>
        <p className="result">
          {samenessSentence(result, comparison)} {differenceSentence(comparison, approaches)}{" "}
          {timeSentence(comparison, result, approaches)}
        </p>
      </div>
      <div className="reading">
        {table ? <p>Each approach answered every question {result.repeats} times.</p> : (
          <p>
            Each row is one question, and further right is a longer wait. Groups where right answers differ most come first.
            A crossed-out mark was wrong in most of its {result.repeats} runs. Point to a row or tap it for details.
            {races.length > 0 && " Underlined questions open their race."}
          </p>
        )}
        <button type="button" onClick={() => setTable(!table)}>{table ? "Show the chart" : "Show the numbers as a table"}</button>
      </div>
      {table ? <NumbersTable result={result} groups={groups} approaches={approaches} />
        : <WaitChart groups={groups} approaches={approaches} races={races} />}
      <div className="about">
        <p>
          Each mark is the median of {result.repeats} runs on one Mac with {result.model}. Answers were scored by matching key
          facts, not read by a person, so one that contradicts itself can still count as right.
        </p>
        <p>
          The likely range is a 95% range from redrawing the questions at random. It doesn't cover scoring mistakes.
        </p>
        <p>
          The agent's main bug was found, fixed and tested again on these same questions, which may flatter it. The groups are
          small, {Math.min(...sizes)} to {Math.max(...sizes)} questions each, so none of them shows a winner.
        </p>
        <p><a href={`${repo}/blob/main/${result.source}`}>Read every saved answer on GitHub</a></p>
      </div>
    </>
  );
}
