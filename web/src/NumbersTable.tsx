import { Fragment } from "react";
import type { Approach, Figures, QuestionFigures, Result } from "./data.ts";
import { disagreement, type Group } from "./results.ts";

interface Props { result: Result; groups: Group[]; approaches: Approach[] }

/** Everything the chart shows, as numbers. One line per approach, so another approach needs no new columns. */
export function NumbersTable({ result, groups, approaches }: Props) {
  const lines = (question: string, scores: Record<string, Figures | QuestionFigures>) => (
    <tbody key={question}>
      <tr className="question-line"><th scope="rowgroup" colSpan={4}>{question}</th></tr>
      {approaches.map((a) => {
        const score = scores[a.id]!;
        const note = "marks" in score && disagreement(score);
        return (
          <Fragment key={a.id}>
            <tr>
              <th scope="row">{a.name}</th>
              <td>{score.correct} of {score.answers}</td>
              <td>{score.medianSeconds.toFixed(2)}</td>
              <td>{score.modelCalls.toFixed(1)}</td>
            </tr>
            {note && <tr className="note"><td colSpan={4}>{note}</td></tr>}
          </Fragment>
        );
      })}
    </tbody>
  );
  return (
    <table className="sheet-of-paper">
      <caption className="sr-only">Correct answers, waiting time and model calls for every question</caption>
      <thead>
        <tr>
          <th scope="col">Approach</th><th scope="col">Right</th>
          <th scope="col">Median seconds</th><th scope="col">Average model calls</th>
        </tr>
      </thead>
      {lines(`All ${result.questions.length} questions`, result.approaches)}
      {groups.map((group) => (
        <Fragment key={group.category}>
          <tbody><tr className="type"><th scope="colgroup" colSpan={4}>{group.name}</th></tr></tbody>
          {group.questions.map((q) => lines(q.question, q.approaches))}
        </Fragment>
      ))}
    </table>
  );
}
