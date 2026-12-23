import { useEffect, useState } from "react";
import { loadRace, type Question, type RaceData } from "./data.ts";
import { QuestionPicker } from "./QuestionPicker.tsx";
import { resultSentence } from "./race.ts";
import { Race } from "./Race.tsx";

const REPO = "https://github.com/Namantyagi2727/ragbase";

function About({ data }: { data: RaceData }) {
  const { benchmark: b, recorded } = data;
  const day = new Date(recorded.date).toLocaleDateString("en-GB", { day: "numeric", month: "long", year: "numeric", timeZone: "UTC" });
  return (
    <div className="about">
      <p>
        These {data.questions.length} questions were picked to show different behaviour, not to keep score. In the full
        test the two came out the same on {b.same} questions, only the agent was right on {b.onlyAgentCorrect}, and only
        the single search on {b.onlySearchCorrect}. The agent made {b.approaches.agentic?.modelCalls} times the model calls.
      </p>
      <p>
        Each question was run {b.repeats} times and the majority counted. Answers were scored by matching key facts, not read
        by a person. Times are compared by the median answer. The agent's main bug was found, fixed and tested again on the same {b.questions} questions, which may
        flatter it.
      </p>
      <p>
        Recorded on {day} with {recorded.model} on {recorded.machine}. The company and its documents are made up. The single
        search always ran first, and only its total time was recorded, so its passages light up as soon as it starts.
        The warnings the agent adds after its answers are left out here.
      </p>
    </div>
  );
}

export function App() {
  const [data, setData] = useState<RaceData>();
  const [failed, setFailed] = useState(false);
  const [picked, setPicked] = useState<Question>();
  const [replays, setReplays] = useState(0);

  useEffect(() => { loadRace().then(setData, () => setFailed(true)); }, []);

  const question = picked ?? data?.questions[0];
  return (
    <>
      <header>
        <p className="name">RAGBase</p>
        <a href={REPO}>Code on GitHub</a>
      </header>
      <main>
        <div className="intro">
          <div>
            <h1>When is an AI agent worth it?</h1>
            {data && <p className="result">{resultSentence(data.benchmark)}</p>}
          </div>
          <p>
            Here an agent and a single search use the same {data?.documents.length ?? "eight"} documents. The agent plans
            first. If it judges a question complex, it checks its answer and can try again. These are recorded runs at real
            speed.
          </p>
        </div>
        {failed && (
          <p role="alert">
            The recorded runs didn't load. Check your connection and reload the page, or read them <a href={REPO}>on GitHub</a>.
          </p>
        )}
        {data && question && (
          <>
            <QuestionPicker questions={data.questions} current={question}
              onPick={(q) => { setPicked(q); setReplays(0); }} onReplay={() => setReplays((n) => n + 1)} />
            <Race key={`${question.id}-${replays}`} data={data} question={question} replayed={replays > 0}>
              <About data={data} />
            </Race>
          </>
        )}
      </main>
    </>
  );
}
