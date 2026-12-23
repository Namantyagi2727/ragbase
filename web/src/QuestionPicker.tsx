import { useEffect, useRef, useState } from "react";
import type { Question } from "./data.ts";

interface Props { questions: Question[]; current: Question; onPick: (q: Question) => void; onReplay: () => void }

export function QuestionPicker({ questions, current, onPick, onReplay }: Props) {
  const [open, setOpen] = useState(false);
  const box = useRef<HTMLDivElement>(null);
  const toggle = useRef<HTMLButtonElement>(null);

  useEffect(() => {
    if (!open) return;
    const away = (e: PointerEvent) => { if (!box.current?.contains(e.target as Node)) setOpen(false); };
    const escape = (e: KeyboardEvent) => { if (e.key === "Escape") { setOpen(false); toggle.current?.focus(); } };
    document.addEventListener("pointerdown", away);
    document.addEventListener("keydown", escape);
    return () => { document.removeEventListener("pointerdown", away); document.removeEventListener("keydown", escape); };
  }, [open]);

  return (
    <div className="ask" ref={box}
      onBlur={(e) => { if (e.relatedTarget && !e.currentTarget.contains(e.relatedTarget)) setOpen(false); }}>
      <p className="question">{current.question}</p>
      <div className="ask-buttons">
        <button ref={toggle} type="button" className="primary" aria-expanded={open} aria-controls="questions"
          onClick={() => setOpen(!open)}>Pick another question</button>
        <button type="button" onClick={() => { setOpen(false); onReplay(); }}>Play again</button>
      </div>
      {open && (
        <ul id="questions" className="questions">
          {questions.map((q) => (
            <li key={q.id}>
              <button type="button" aria-current={q === current || undefined}
                onClick={() => { setOpen(false); toggle.current?.focus(); onPick(q); }}>{q.question}</button>
            </li>
          ))}
        </ul>
      )}
    </div>
  );
}
