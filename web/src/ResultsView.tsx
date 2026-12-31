import { useEffect, useRef, useState } from "react";
import type { FairData, ResultsData } from "./data.ts";
import { answer, clearSentence, groupQuestions, shownScoring, timeSentence } from "./results.ts";
import { FairTest } from "./FairTest.tsx";
import { NumbersTable } from "./NumbersTable.tsx";
import { ScoreTable } from "./ScoreTable.tsx";
import { WaitChart } from "./WaitChart.tsx";

interface Props { fair: FairData; earlier: ResultsData; races: string[]; repo: string }

export function ResultsView({ fair, earlier, races, repo }: Props) {
  const [table, setTable] = useState(false);
  const scores = useRef<HTMLHeadingElement>(null);
  const { approaches } = earlier;
  const result = earlier.results[0]!;
  const groups = groupQuestions(result, approaches);
  const sizes = groups.map((g) => g.questions.length);
  const scoring = shownScoring(result.scorings);
  const passed = result.keywordsPassedWrong;
  // The browser can't find the scores by itself when the view opens there, because they aren't drawn yet.
  useEffect(() => {
    if (location.hash !== "#scores") return;
    scores.current?.scrollIntoView();
    scores.current?.focus({ preventScroll: true });
  }, []);
  return (
    <>
      <FairTest data={fair} repo={repo} />
      <div className="intro finding earlier">
        <h2>An earlier test: {result.questions.length} questions and one small model</h2>
        <p className="result">
          {answer(result, `On these ${result.questions.length} questions`)}. The agent had been fixed on the same questions, so
          this test counts for less.
        </p>
        <p>
          A language model read the answers twice to score them. {clearSentence(result.verdict)} {timeSentence(result)}{" "}
          <a href="#scores" className="whole">See all scores</a>
        </p>
      </div>
      <div className="reading">
        <p>
          {table ? `Each approach answered every question ${result.repeats} times. Right means right by ${scoring}.` : (
            <>
              Each row is one question, and further right is a longer wait. Groups where right answers differ most come first.
              A crossed-out mark was wrong in most of its {result.repeats} runs, by {scoring}. Point to a row or tap it for
              details.
              {races.length > 0 && " Underlined questions open their race."}
            </>
          )}
        </p>
        <button type="button" onClick={() => setTable(!table)}>{table ? "Show the chart" : "Show the numbers as a table"}</button>
      </div>
      {table ? <NumbersTable result={result} groups={groups} approaches={approaches} />
        : <WaitChart groups={groups} approaches={approaches} races={races} />}
      <section className="about scoring" aria-labelledby="scores">
        <h3 id="scores" ref={scores} tabIndex={-1}>How the answers were scored</h3>
        <p>
          A language model read each different answer against the documents, twice, in separate readings. It wasn't told which
          approach wrote an answer or how the keyword check had scored it, and the notes the agent adds after an answer were
          left out. No person marked all the answers, and a language model can be wrong too.
        </p>
        <p>
          Partly right means that the right answer is there, but it is contradicted, incomplete or mixed with something
          false. The table counts those answers both ways. A gap is clear only if both readings pass two tests: the likely
          range leaves out zero, and an exact test puts the odds of a split this uneven by chance below 5 in 100.
        </p>
        <ScoreTable scorings={result.scorings} approaches={approaches} />
        <p>
          The readings were added after the keyword scores were known. The keyword check only looks for expected facts and known mistakes. It passed {passed.agentic} of the agent's answers
          and {passed.standard} of the single search's that both readings found wrong. The likely range is a 95% range from
          redrawing the questions at random. It doesn't cover scoring mistakes.
        </p>
        <p>
          On GitHub you can read <a href={`${repo}/blob/main/${result.source}`}>every saved answer</a> and{" "}
          <a href={`${repo}/blob/main/${result.readingsSource}`}>how each reading marked it</a>.
        </p>
      </section>
      <div className="about">
        <p>
          Each mark is the median of {result.repeats} runs on one Mac with {result.model}. The agent's main bug was found, fixed
          and tested again on these same questions, which may flatter it. The groups are
          small, {Math.min(...sizes)} to {Math.max(...sizes)} questions each, so none of them shows a winner.
        </p>
      </div>
    </>
  );
}
