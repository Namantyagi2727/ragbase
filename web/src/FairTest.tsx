import type { FairData } from "./data.ts";
import { agentAtBest, headline, inWords, resultSentences, smallSentences, teamSentences } from "./fair.ts";
import { FairChart } from "./FairChart.tsx";
import { FairTable } from "./FairTable.tsx";

/** The newer and stronger test, which leads the results. */
export function FairTest({ data, repo }: { data: FairData; repo: string }) {
  const { full } = data;
  return (
    <>
      <div className="intro finding">
        <h1>{headline(full)}</h1>
        <p className="result">{resultSentences(data)}</p>
      </div>
      <div className="reading">
        <p>
          The agent plans, and can check its answer and try again. The team splits that work between a lead, researchers and
          a checker. Each bar starts at the number right when partly right answers count as wrong, and ends at the number when
          they count as right. It uses the settled marks, which are explained below.
        </p>
      </div>
      <FairChart data={data} />
      <section className="about scoring fair">
        <h2>The same answers, scored {inWords(full.scorings.length)} ways</h2>
        <FairTable scorings={full.scorings} />
        <p>{teamSentences(data)}</p>
        <h2>A smaller test, with everything pasted in</h2>
        <p>{smallSentences(data)}</p>
        <h2>Who scored it, and what the words mean</h2>
        <p>
          Two language models each read every answer, without being told which approach wrote it. They disagreed on 36
          different texts, and most of those were judgement calls. The plan was that a person settles them. After the run, but
          before any score was opened, this was changed: two more language models read the 36 and settled the 26 on which they
          agreed, and the author settled the other 10 from shortened versions. All four readers come from the same company's
          models, so they can share mistakes.
        </p>
        <p>
          Partly right means that the right answer is there, but it is contradicted, incomplete or mixed with something
          false. Clear means that the likely range leaves out zero and an exact test agrees. Not worth it means that the
          whole likely range is below a gain of 10 points. Averaged over the models, the agent's range never goes above{" "}
          {agentAtBest(full)}. For each of the two larger models alone, whether the agent is worth it depends on the scoring.
        </p>
        <p>
          A language model wrote the questions, about six long documents, and others checked them. Nothing was tuned on them,
          and they aren't published. On GitHub you can
          read <a href={`${repo}/blob/main/${data.source}`}>all the results</a> and{" "}
          <a href={`${repo}/blob/main/docs/EVALUATION.md`}>how the test was done</a>.
        </p>
      </section>
    </>
  );
}
