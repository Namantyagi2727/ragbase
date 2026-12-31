import { useEffect, useState } from "react";
import type { RaceData } from "./data.ts";
import { QuestionPicker } from "./QuestionPicker.tsx";
import { Race } from "./Race.tsx";
import { answer, clearSentence } from "./results.ts";

export function RaceView({ data, asked }: { data: RaceData; asked: string | undefined }) {
  const { questions, recorded, benchmark } = data;
  const question = questions.find((q) => q.id === asked) ?? questions[0]!;
  const [replay, setReplay] = useState({ id: question.id, times: 0 });
  if (replay.id !== question.id) setReplay({ id: question.id, times: 0 });
  const times = replay.id === question.id ? replay.times : 0;
  useEffect(() => {
    if (asked && asked !== question.id) history.replaceState(null, "", `#race-${question.id}`);
  }, [asked, question.id]);
  const day = new Date(recorded.date).toLocaleDateString("en-GB", { day: "numeric", month: "long", year: "numeric", timeZone: "UTC" });
  return (
    <>
      <div className="intro">
        <div>
          <h1>When is an AI agent worth it?</h1>
          <p className="result">
            {answer(benchmark, `In the first test of ${benchmark.questions} questions`)}. In a{" "}
            <a href="#results">newer and larger test</a> the agent wasn't worth it.
          </p>
        </div>
        <p>
          Here an agent and a single search use the same {data.documents.length} documents. The agent plans first. If it
          judges a question complex, it checks its answer and can try again. These are recorded runs at real speed.
        </p>
      </div>
      <QuestionPicker questions={questions} current={question} onPick={(q) => { location.hash = `race-${q.id}`; }}
        onReplay={() => setReplay({ id: question.id, times: times + 1 })} />
      <Race key={`${question.id}-${times}`} data={data} question={question} replayed={times > 0}>
        <div className="about">
          <p>
            These {questions.length} questions were picked to show different behaviour, not to keep score. For
            all {benchmark.questions}, see <a href="#scores">the results of that test</a>. The sentence at the top compares
            each approach's median time.
          </p>
          <p>
            In that test a language model read the answers twice to score them. {clearSentence(benchmark.verdict)}{" "}
            <a href="#scores">See how they were scored</a>.
          </p>
          <p>
            Recorded on {day} with {recorded.model} on {recorded.machine}. The company and its documents are made up. The
            single search always ran first, and only its total time was recorded, so its passages light up as soon as it
            starts. The warnings the agent adds after its answers are left out here.
          </p>
        </div>
      </Race>
    </>
  );
}
