import { useEffect, useState } from "react";
import { loadRace, type Question, type RaceData } from "./data.ts";
import { QuestionPicker } from "./QuestionPicker.tsx";
import { Race } from "./Race.tsx";

const REPO = "https://github.com/Namantyagi2727/ragbase";

function About({ data }: { data: RaceData }) {
  const { benchmark: b, recorded } = data;
  const day = new Date(recorded.date).toLocaleDateString("en-GB", { day: "numeric", month: "long", year: "numeric", timeZone: "UTC" });
  return (
    <div className="about">
      <p>
        These {data.questions.length} questions were picked to show different behaviour, not to keep score. In the full test
        of {b.questions} questions there was no clear difference in correct answers: the two came out the same
        on {b.same}, only the agent was right on {b.onlyAgentCorrect}, and only the single search
        on {b.onlySearchCorrect}. The agent made {b.approaches.agentic?.modelCalls} times the model calls.
      </p>
      <p>
        Recorded on {day} with {recorded.model} on {recorded.machine}. The company and its documents are made up. The single
        search always ran first, and only its total time was recorded, so its passages light up as soon as it starts.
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
          <h1>When is an AI agent worth it?</h1>
          <p>
            Two ways to answer a question from the same {data?.documents.length ?? "eight"} documents. One searches once. The
            other plans, searches, checks its answer and tries again. These are recorded runs, played at the speed they
            really took.
          </p>
        </div>
        {failed && (
          <p role="alert">
            The recorded runs didn't load. Check your connection and reload the page, or read them <a href={REPO}>on GitHub</a>.
          </p>
        )}
        {data && question && (
          <>
            <QuestionPicker questions={data.questions} current={question} onPick={setPicked}
              onReplay={() => setReplays((n) => n + 1)} />
            <Race key={question.id} data={data} question={question} replays={replays}>
              <About data={data} />
            </Race>
          </>
        )}
      </main>
    </>
  );
}
