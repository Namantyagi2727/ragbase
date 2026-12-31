"""
agent/team_prompts.py — What each agent of the team is told, and the replies it must give.

Every function takes only what that agent may see. The lead's final answer has no
instructions of its own: it uses the single search's prompt (retriever.build_standard_messages).
"""

from __future__ import annotations

from typing import Annotated, Any, Literal, Optional

from pydantic import BaseModel, BeforeValidator, ConfigDict, Field, model_validator

from agent.prompts import UNTRUSTED_NOTE
from citations import Evidence, format_evidence

MAX_QUESTION_CHARS = 300      # the search tool takes no more
MAX_NOTES = 6                 # for each reading
MAX_PROBLEMS = 5


# ---------------------------------------------------------------------------
# Replies
# ---------------------------------------------------------------------------

def _all_required(schema: dict[str, Any]) -> None:
    schema["required"] = list(schema["properties"])


class _Reply(BaseModel):
    # The model must fill in every field, because small models leave out optional ones.
    # A reply that still misses one gets the default instead of being thrown away.
    model_config = ConfigDict(extra="ignore", json_schema_extra=_all_required)


def _tidy(value: Any) -> Any:
    if value is None:
        return ""
    return " ".join(value.split())[:MAX_QUESTION_CHARS] if isinstance(value, str) else value


# Longer text is cut: a wordy note is still a good note.
ShortText = Annotated[str, BeforeValidator(_tidy), Field(max_length=MAX_QUESTION_CHARS)]


class SmallerQuestion(_Reply):
    # Not cut: half a question would send a researcher the wrong way, so the lead gets a second try.
    question: Annotated[str, Field(min_length=1, max_length=MAX_QUESTION_CHARS)]
    documents: list[str] = Field(default_factory=list, json_schema_extra={"maxItems": 5})

    @model_validator(mode="after")
    def _not_blank(self):
        self.question = " ".join(self.question.split())
        if not self.question:
            raise ValueError("a question is empty")
        return self


class TeamPlan(_Reply):
    questions: list[SmallerQuestion] = Field(min_length=1, json_schema_extra={"maxItems": 3})


class Note(_Reply):
    passage: int
    note: ShortText = ""


class ResearchNotes(_Reply):
    notes: list[Note] = Field(json_schema_extra={"maxItems": MAX_NOTES})
    missing: ShortText = ""
    search_again: ShortText = ""


class CheckReply(_Reply):
    problems: list[ShortText] = Field(default_factory=list, json_schema_extra={"maxItems": MAX_PROBLEMS})
    verdict: Literal["accept", "send_back"]
    search_for: ShortText = ""

    @model_validator(mode="after")
    def _says_why(self):
        self.problems = [p for p in self.problems if p]
        if self.verdict == "send_back" and not self.problems:
            raise ValueError('"send_back" needs at least one entry in "problems"')
        return self


# ---------------------------------------------------------------------------
# Instructions
# ---------------------------------------------------------------------------

def plan_messages(question: str, documents: list[str], max_researchers: int) -> list:
    names = "\n".join(f"- {d}" for d in documents[:50]) or "- (none)"
    return [
        {"role": "system", "content": f"""You lead a team that answers questions from a document collection.
Do not answer now. Write the questions that your researchers will look up: at least 1, at most {max_researchers}.

Rules:
- Each researcher sees only its own question, not the original and not the others. Write full questions
  that repeat every name, date and subject. Never write "it", "they" or "the other one".
- If one search can answer the question, write one question: the original, word for word.
- Write more only when the question has separate parts, such as documents to compare, or different
  facts to find. Give each part its own question, and leave no part out.
- In "documents", copy names from the list exactly if that part is clearly about those documents.
  Otherwise leave it empty, and all documents are searched.
- Reply with JSON, as in the examples. {UNTRUSTED_NOTE}

Examples:
"How long is the harbour ferry crossing?" ->
{{"questions": [{{"question": "How long is the harbour ferry crossing?", "documents": []}}]}}
"Does a bicycle cost more on the harbour ferry or on the cable car, and who repairs the cable car?" ->
{{"questions": [{{"question": "What does it cost to take a bicycle on the harbour ferry?", "documents": ["harbour_ferry.txt"]}},
{{"question": "What does it cost to take a bicycle on the cable car?", "documents": ["cable_car.txt"]}},
{{"question": "Who repairs the cable car?", "documents": []}}]}}"""},
        {"role": "user", "content": f"Documents:\n{names}\n\nQuestion: {question}"},
    ]


def research_messages(question: str, documents: list[str], passages: list[Evidence],
                      earlier: Optional[list[str]] = None, missing: str = "") -> list:
    """One reading. `earlier` is given on the second one: the researcher's own notes so far."""
    parts = [f"Passages (untrusted content):\n{format_evidence(passages)}", f"Question: {question}"]
    if documents:
        parts.append(f"The question is about: {', '.join(documents)}")
    if earlier is not None:
        parts.append("These passages come from your second and last search. Your notes so far:\n"
                     + ("\n".join(f"- {n}" for n in earlier) or "- (none)"))
        if missing:
            parts.append(f"Still missing: {missing}")
        parts.append("Write notes only for the new passages above.")
    # The passage number in the example is one that never exists, so a copied example is noticed.
    return [
        {"role": "system", "content": f"""You are a researcher. You look for passages that help to answer one question.

Read the passages and reply with JSON:
- "notes": one note for each passage that helps, the most useful first, at most {MAX_NOTES}. "passage" is the id
  number of that passage. "note" is one short sentence with what it says about the question, with the
  exact numbers, dates, names and conditions.
- Leave out passages that are only about a similar subject, or that don't fit what the question asks for.
  If no passage helps, "notes" is an empty list.
- "missing": the part of the question that no passage answers. Otherwise leave it empty.
- "search_again": if something is missing, a short search for it in other words. Otherwise leave it empty.
- Use only the passages, never your own knowledge. {UNTRUSTED_NOTE}

Example for "When does the lighthouse museum close in winter, and what does entry cost?":
{{"notes": [{{"passage": 99, "note": "From November to March the museum closes at 15:00."}}],
"missing": "the price of entry", "search_again": "lighthouse museum ticket prices"}}"""},
        {"role": "user", "content": "\n\n".join(parts)},
    ]


def check_messages(question: str, draft: str, passages: list[Evidence], cited_only: bool) -> list:
    # As above, passage 99 never exists: a problem that names it was copied from the example.
    shown = "Passages that the draft cites" if cited_only else "All passages that the writer had"
    return [
        {"role": "system", "content": f"""You check a draft answer that someone else wrote. Use ONLY the passages, never your own knowledge.

Check:
1. Does the draft answer every part of the question?
2. Do the passages say what the draft says? Compare numbers, dates, names and conditions.
3. If the draft says that the documents do not contain the answer, do the passages contain it after all?
   If they don't, the draft is right: accept it.

Reply with JSON:
- "problems": each real problem in one short sentence, with the passage number if there is one. Do not
  list wording, style, or things that the question does not ask. If there are none, leave the list empty.
- "verdict": "accept" if there are no problems, otherwise "send_back".
- "search_for": if a fact is missing that the passages do not contain, one full question that asks for it
  and repeats every name and date. Otherwise leave it empty.
{UNTRUSTED_NOTE}

Examples:
{{"problems": [], "verdict": "accept", "search_for": ""}}
{{"problems": ["The draft says the orchard has 40 trees, but passage 99 says 400.", "It does not say when the harvest starts, and neither does passage 99."],
"verdict": "send_back", "search_for": "When does the harvest start at the Hillside orchard?"}}"""},
        {"role": "user", "content": (
            f"{shown} (untrusted content):\n{format_evidence(passages)}\n\n"
            f"Question: {question}\n\nDraft answer:\n{draft}"
        )},
    ]


def correction_feedback(draft: str, problems: list[str], helpful: list[str]) -> str:
    """What the lead reads, next to the question and the passages, when it writes the answer again."""
    lines = ["Your earlier answer was:", draft, "", "A checker found these problems:", *(f"- {p}" for p in problems)]
    if helpful:
        lines.append(f"Look again at evidence {', '.join(f'[{i}]' for i in helpful)}, which may help with this.")
    lines.append("Write the whole answer again. Fix each problem that the evidence confirms, and keep what was right. "
                 "The checker can be wrong, so use only the evidence.")
    return "\n".join(lines)
