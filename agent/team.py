"""
agent/team.py — A team of agents that answers one question from the documents.

    lead ▶ researcher 1..3 ▶ select ▶ lead ▶ checker ──accept──▶ finalize
    (plan)  (one by one)    (code)  (answer)    │                    ▲
                                             send back               │
                                                ▼                    │
                                     researcher (if needed) ▶ lead (rewrite)

The lead, a researcher and the checker are separate graphs with their own state, instructions
and prompts. The outer graph hands each one only what its job needs:

  lead        the question and the document names, and later the question and the passages
  researcher  one smaller question and the documents named for it
  checker     the question, the draft and the passages it cites

The final answer is written from passages, never from the researchers' notes. There is one round
of corrections and no second check. A failure is recorded, never replaced by another approach.
"""

from __future__ import annotations

import operator
import re
import time
from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import Annotated, Any, Literal, Optional, TypedDict

from langgraph.graph import END, START, StateGraph

import config
from agent.state import TraceEvent
from agent.team_prompts import (
    MAX_NOTES,
    MAX_PROBLEMS,
    CheckReply,
    ResearchNotes,
    TeamPlan,
    check_messages,
    correction_feedback,
    plan_messages,
    research_messages,
)
from agent.tools import RetrievalTools, SearchableRetriever, ToolError
from agent.verifier import numeric_mismatches
from answer_rules import AnswerRules, without_answer_line
from citations import (
    ABSTAIN_TEXT,
    CITE_RE,
    CitationReport,
    Evidence,
    build_evidence,
    extract_citations,
    is_absence_statement,
    normalize_citations,
    substantive_clauses,
    validate_citations,
)
from llm import ChatModel, LLMError, LLMResult, LLMTimeoutError
from llm.structured import complete_structured
from retriever import build_standard_messages

SEARCHES_PER_RESEARCHER = 2
MAX_NAMED_DOCUMENTS = 5
MIN_TIME_FOR_CORRECTION_S = 15.0     # the same as the single agent's

TeamStatus = Literal["completed", "completed_unverified", "qualified", "failed", "timeout"]
CheckerVerdict = Literal["accepted", "sent_back", "failed", "not_run"]
SentBackBy = Literal["checker", "code", "both"]


@dataclass
class TeamSettings:
    max_researchers: int = 3
    passages_per_search: int = 12
    max_evidence: int = 12
    max_corrections: int = 1                      # 0 = none; more than 1 changes nothing, as there is no second check
    time_budget_s: float = config.AGENT_TIME_BUDGET_S
    answer_rules: Optional[AnswerRules] = None    # None = the app's own prompt


@dataclass
class TeamResult:
    question: str
    answer: str
    status: TeamStatus
    evidence: list[Evidence]            # what the answer was written from; without an answer, what the lead was given
    citations: Optional[CitationReport]
    revision_count: int
    llm_calls: int                      # every call sent, also those that failed
    retrieval_calls: int
    prompt_tokens: int
    completion_tokens: int
    elapsed_s: float
    error: Optional[str]
    trace: list[TraceEvent]
    plan: list[str]                     # the smaller questions
    agents: list[dict[str, Any]]        # one entry for each piece of work, in order
    passages_read: int                  # different passages, all agents together
    passage_reads: int                  # the same, counted once for each piece of work that read them
    failures: list[dict[str, str]]
    researchers: int                    # researchers that worked on the plan
    sent_back: bool                     # also when code found the problem and the checker failed
    checker_verdict: CheckerVerdict     # the outcome, which can differ from what the checker said
    checker_reply: Optional[dict[str, Any]] = None      # what it said: problems, verdict ("accept" or "send_back"), search_for
    sent_back_by: Optional[SentBackBy] = None

    def to_dict(self) -> dict[str, Any]:
        return {
            **self.__dict__,
            "evidence": [
                {"eid": e.eid, "chunk_id": e.chunk_id, "source": e.source, "loc": e.loc} for e in self.evidence
            ],
            "citations": self.citations.to_dict() if self.citations else None,
            "elapsed_s": round(self.elapsed_s, 3),
        }


class Desk:
    """The model and the search tool for one piece of work, with the deadline and the counts."""

    def __init__(self, model: ChatModel, tools: RetrievalTools, settings: TeamSettings, deadline: float):
        self.backend, self.model = model.backend, model.model
        self._model, self._tools, self._deadline = model, tools, deadline
        self.settings = settings
        self.llm_calls = self.retrieval_calls = self.prompt_tokens = self.completion_tokens = 0
        self.passages: list[str] = []            # chunk ids of the passages in its prompts

    def _time_left(self) -> float:
        left = self._deadline - time.monotonic()
        if left <= 0:
            raise LLMTimeoutError("the time for this question is used up")
        return left

    def complete(self, messages: list, *, json_schema=None, temperature=None, timeout_s=None) -> LLMResult:
        """The team's only way to the model. A second try gets the time that is left by then."""
        left = self._time_left()
        self.llm_calls += 1
        result = self._model.complete(messages, json_schema=json_schema, temperature=temperature, timeout_s=left)
        self.prompt_tokens += result.prompt_tokens or 0
        self.completion_tokens += result.completion_tokens or 0
        return result

    def ask(self, messages: list, schema, passages: list[Evidence] = ()):
        """A reply in the form of `schema`: (the reply, None) or (None, what went wrong)."""
        calls = self.llm_calls
        reply = complete_structured(self, messages, schema, temperature=0.0)
        self._has_read(passages, calls)
        return reply.value, reply.error

    def write(self, messages: list, passages: list[Evidence]) -> tuple[str, Optional[str]]:
        calls = self.llm_calls
        try:
            text = self.complete(messages).text.strip()
        except LLMError as e:
            return "", f"{type(e).__name__}: {e}"
        finally:
            self._has_read(passages, calls)
        return text, None if text else "the answer was empty"

    def _has_read(self, passages: list[Evidence], calls_before: int) -> None:
        if self.llm_calls > calls_before:
            self.passages += [e.chunk_id for e in passages if e.chunk_id not in self.passages]

    def search(self, query: str, documents: list[str]) -> list:
        self._time_left()
        found = self._tools.hybrid_search(query, k=self.settings.passages_per_search, sources=documents).documents
        self.retrieval_calls += 1
        return found


# ---------------------------------------------------------------------------
# The three agents
# ---------------------------------------------------------------------------

class LeadState(TypedDict, total=False):
    job: Literal["plan", "write"]
    question: str
    documents: list[str]                # for the plan
    evidence: list[Evidence]            # for the answer
    feedback: Optional[str]             # for the rewrite
    plan: list[dict[str, Any]]
    answer: str
    failure: Optional[str]


def lead_agent(desk: Desk):
    s = desk.settings

    def plan(state: LeadState) -> dict:
        reply, problem = desk.ask(plan_messages(state["question"], state["documents"], s.max_researchers), TeamPlan)
        return {"failure": problem} if problem else {"plan": [q.model_dump() for q in reply.questions]}

    def write(state: LeadState) -> dict:
        feedback = state.get("feedback")
        messages = build_standard_messages(state["question"], state["evidence"], s.answer_rules, feedback)
        if feedback and not s.answer_rules:      # the app's own prompt has no place for it
            messages[-1] = {**messages[-1], "content": f"{messages[-1]['content']}\n\n{feedback}"}
        answer, problem = desk.write(messages, state["evidence"])
        return {"answer": answer, "failure": problem}

    g = StateGraph(LeadState)
    g.add_node("plan", plan)
    g.add_node("write", write)
    g.add_conditional_edges(START, lambda state: state["job"], ["plan", "write"])
    g.add_edge("plan", END)
    g.add_edge("write", END)
    return g.compile()


class ResearcherState(TypedDict, total=False):
    question: str
    documents: list[str]
    max_searches: int
    query: str                          # the next search, or "" when there is none
    searches: list[dict[str, Any]]
    passages: list[Evidence]            # everything read, numbered in reading order
    unread: list[Evidence]
    notes: list[dict[str, Any]]         # {passage, note}
    dropped: list[int]                  # passage numbers in notes that it never read
    missing: str
    failure: Optional[str]


def researcher_agent(desk: Desk):
    def search(state: ResearcherState) -> dict:
        earlier, known = state.get("searches", []), state.get("passages", [])
        query = state["query"] if earlier else state["question"]
        # If the documents named for it held nothing useful, the second search covers all of them.
        documents = state["documents"] if not earlier or state["notes"] else []
        try:
            found = desk.search(query, documents)
        except (ToolError, LLMTimeoutError) as e:
            return {"unread": [], "failure": f"{type(e).__name__}: {e}"}
        seen = {e.chunk_id for e in known}
        new = [replace(e, eid="") for e in build_evidence(found) if e.chunk_id not in seen]
        new = [replace(e, eid=str(i)) for i, e in enumerate(new, start=len(known) + 1)]
        return {"unread": new, "passages": known + new,
                "searches": [*earlier, {"query": query, "documents": documents, "results": len(found), "new": len(new)}]}

    def read(state: ResearcherState) -> dict:
        second = len(state["searches"]) > 1
        notes, unread = state.get("notes", []), state["unread"]
        reply, problem = desk.ask(research_messages(
            state["question"], state["documents"], unread,
            earlier=[n["note"] for n in notes] if second else None, missing=state.get("missing", ""),
        ), ResearchNotes, unread)
        if problem:
            return {"failure": problem, "query": ""}
        known = {int(e.eid) for e in state["passages"]}
        new = [n.model_dump() for n in reply.notes[:MAX_NOTES]]
        return {
            "notes": notes + [n for n in new if n["passage"] in known],
            "dropped": state.get("dropped", []) + [n["passage"] for n in new if n["passage"] not in known],
            "missing": reply.missing,
            "query": reply.search_again,
        }

    def after_read(state: ResearcherState) -> str:
        return "search" if state["query"] and len(state["searches"]) < state["max_searches"] else END

    g = StateGraph(ResearcherState)
    g.add_node("search", search)
    g.add_node("read", read)
    g.add_edge(START, "search")
    g.add_conditional_edges("search", lambda state: "read" if state["unread"] else END, ["read", END])
    g.add_conditional_edges("read", after_read, ["search", END])
    return g.compile()


class CheckerState(TypedDict, total=False):
    question: str
    draft: str
    passages: list[Evidence]
    refusal: bool                       # the draft cites nothing, so these are all the passages the lead had
    counted: list[str]                  # problems found without a model
    problems: list[str]                 # what the lead is told
    search_for: str
    verdict: CheckerVerdict
    sent_back_by: Optional[SentBackBy]
    reply: Optional[dict[str, Any]]     # the checker's own words
    failure: Optional[str]


_PASSAGE_RE = re.compile(r"\b(?:passage|evidence)\s+\[?(\d{1,3})\b", re.I)
_PASSAGES_RE = re.compile(r"\bpassages\s+(\d{1,3}(?:\s*(?:,|and|or|&)\s*\d{1,3})*)\b", re.I)


def citation_problems(draft: str, passages: list[Evidence]) -> list[str]:
    """What code can see: citations and numbers that don't match the passages."""
    report = validate_citations(draft, passages)
    problems = []
    if report.invalid_ids:
        # Without the numbers, because a correction may give one of them to a new passage.
        problems.append("It cited evidence that does not exist. Those citations are left out above.")
    if report.non_evidence_citations:
        problems.append("It contains references that are not evidence IDs.")
    refusal = report.abstained or (is_absence_statement(draft) and not substantive_clauses(draft))
    if not refusal and not report.cited_ids:
        problems.append("It has no evidence citations.")
    return problems + [f"A number is not in the cited evidence: {m}" for m in numeric_mismatches(draft, passages)[:5]]


def passages_named(problem: str) -> set[str]:
    """The passage numbers in a problem: "passage 3", "passages 1 and 4", "evidence [2]" or "[2]"."""
    lists = _PASSAGES_RE.findall(problem) + _PASSAGE_RE.findall(problem)
    return {n for text in lists for n in re.findall(r"\d+", text)} | set(extract_citations(problem))


def without_citations(text: str, ids: list[str]) -> str:
    """`text` without its citations of `ids`."""
    def keep(match: re.Match) -> str:
        kept = [i for i in extract_citations(match[0]) if i not in ids]
        return f"{match[1]}[{', '.join(kept)}]" if kept else ""
    return re.sub(rf"([^\S\n]*){CITE_RE.pattern}", keep, text) if ids else text


def checker_agent(desk: Desk):
    def count(state: CheckerState) -> dict:
        return {"counted": citation_problems(state["draft"], state["passages"])}

    def review(state: CheckerState) -> dict:
        counted, draft = state["counted"], state["draft"]
        messages = check_messages(state["question"], draft, state["passages"], cited_only=not state["refusal"])
        reply, problem = desk.ask(messages, CheckReply, state["passages"])
        if problem:
            return {"verdict": "failed", "failure": problem, "problems": counted,
                    "sent_back_by": "code" if counted else None}
        shown = {e.eid for e in state["passages"]}
        invented = set(extract_citations(draft)) - shown

        def copied(text: str) -> bool:
            return f'"{text}"' in messages[0]["content"]

        # Small models copy the examples or make up passages. Such a problem is not about this draft.
        real = [p for p in reply.problems if not copied(p) and passages_named(p) <= shown | invented]
        said = {"reply": reply.model_dump()}
        rejected = reply.verdict == "send_back" and bool(real)
        if reply.verdict == "send_back" and not real:
            said["failure"] = "unusable check: it only names problems with passages it was not shown, or copies an example"
        verdict = "failed" if said.get("failure") else "sent_back" if rejected or counted else "accepted"
        by = "both" if rejected and counted else "checker" if rejected else "code" if counted else None
        # Code already reports the citations that the draft invented, without their numbers.
        told = [p for p in real if not passages_named(p) & invented][:MAX_PROBLEMS] if rejected else []
        return {**said, "verdict": verdict, "sent_back_by": by, "problems": counted + told,
                "search_for": reply.search_for if rejected and not copied(reply.search_for) else ""}

    g = StateGraph(CheckerState)
    g.add_node("count", count)
    g.add_node("review", review)
    g.add_edge(START, "count")
    g.add_edge("count", "review")
    g.add_edge("review", END)
    return g.compile()


# ---------------------------------------------------------------------------
# Choosing the passages for the answer
# ---------------------------------------------------------------------------

def _in_turns(piles: list[list[Evidence]], seen: set[str]) -> list[Evidence]:
    """One passage from each pile in turn, skipping those in `seen`, which grows."""
    piles, out = [list(p) for p in piles], []
    while any(piles):
        for pile in piles:
            while pile:
                e = pile.pop(0)
                if e.chunk_id not in seen:
                    seen.add(e.chunk_id)
                    out.append(e)
                    break
    return out


def select_passages(reports: list[dict], limit: int) -> tuple[list[Evidence], int]:
    """The passages for the answer, numbered from 1, and how many of them come from notes.

    First those named in notes, one from each researcher in turn. Free places go to the best
    remaining search results: a small model may overlook a useful passage, and the other
    approaches also read as many passages as they may.
    """
    seen: set[str] = set()
    named = _in_turns([r["named"] for r in reports], seen)[:limit]
    chosen = (named + _in_turns([r["rest"] for r in reports], seen))[:limit]
    return [replace(e, eid=str(i)) for i, e in enumerate(chosen, start=1)], len(named)


def add_passages(evidence: list[Evidence], cited: list[str], report: dict, limit: int) -> list[Evidence]:
    """The evidence with a correction's passages added. No passage that stays changes its number.

    A passage named in a note takes a free place, or else the place of the last one that the draft
    doesn't cite. Other search results only take free places.
    """
    evidence, known = list(evidence), {e.chunk_id for e in evidence}
    uncited = [i for i, e in enumerate(evidence) if e.eid not in cited]
    for kind in ("named", "rest"):
        for e in report[kind]:
            if e.chunk_id in known:
                continue
            if len(evidence) < limit:
                evidence.append(replace(e, eid=str(len(evidence) + 1)))
            elif kind == "named" and uncited:
                place = uncited.pop()
                evidence[place] = replace(e, eid=str(place + 1))
            else:
                break
            known.add(e.chunk_id)
    return evidence


# ---------------------------------------------------------------------------
# The outer graph: who works when, and what is handed over
# ---------------------------------------------------------------------------

class TeamState(TypedDict, total=False):
    question: str
    tasks: list[dict[str, Any]]                  # {question, documents}
    reports: Annotated[list[dict], operator.add]
    evidence: list[Evidence]
    correction: dict[str, Any]                   # {evidence, feedback} for the rewrite
    answer: str
    citations: Optional[CitationReport]
    check: dict[str, Any]
    revision_count: int
    status: Optional[TeamStatus]
    error: Optional[str]
    trace: Annotated[list[TraceEvent], operator.add]
    agents: Annotated[list[dict], operator.add]
    llm_calls: Annotated[int, operator.add]
    retrieval_calls: Annotated[int, operator.add]
    prompt_tokens: Annotated[int, operator.add]
    completion_tokens: Annotated[int, operator.add]


class _Team:
    def __init__(self, tools: RetrievalTools, model: ChatModel, settings: TeamSettings):
        self.tools, self.model, self.s = tools, model, settings
        self.start = time.monotonic()
        self.deadline = self.start + settings.time_budget_s

    # -- helpers ---------------------------------------------------------------

    def _left(self) -> float:
        return self.deadline - time.monotonic()

    def _event(self, state: TeamState, node: str, summary: str, **data: Any) -> dict:
        return {"trace": [{"step": len(state["trace"]) + 1, "node": node, "summary": summary, "data": data,
                           "elapsed_s": round(time.monotonic() - self.start, 3)}]}

    def _hand_to(self, agent: Callable[[Desk], Any], name: str, task: str, handover: dict) -> tuple[dict, dict]:
        """Lets one agent do one piece of work: (what it hands back, the counts for the team)."""
        desk, start = Desk(self.model, self.tools, self.s, self.deadline), time.monotonic()
        out = agent(desk).invoke(handover)
        counts = {
            "llm_calls": desk.llm_calls, "retrieval_calls": desk.retrieval_calls,
            "prompt_tokens": desk.prompt_tokens, "completion_tokens": desk.completion_tokens,
            "agents": [{"name": name, "task": task, "llm_calls": desk.llm_calls,
                        "retrieval_calls": desk.retrieval_calls, "seconds": round(time.monotonic() - start, 3),
                        "passages": desk.passages, "failure": out.get("failure")}],
        }
        return out, counts

    def _out_of_time(self, state: TeamState, node: str) -> Optional[dict]:
        if self._left() > 0:
            return None
        return {"status": "timeout", "error": f"time budget of {self.s.time_budget_s:.0f}s exhausted before {node}",
                **self._event(state, node, "Stopped: time budget exhausted")}

    def _failed(self, state: TeamState, node: str, what: str) -> dict:
        timeout = self._left() <= 0
        return {"status": "timeout" if timeout else "failed", "error": what,
                **self._event(state, node, "Stopped: time budget exhausted" if timeout else "Stopped: the work failed",
                              error=what)}

    def _checked_text(self, answer: str) -> str:
        return without_answer_line(answer) if self.s.answer_rules else answer

    def _research(self, name: str, task: dict, max_searches: int) -> tuple[dict, dict, dict]:
        """(report, details for the trace, counts) of one researcher."""
        out, counts = self._hand_to(researcher_agent, name, task["question"], {**task, "max_searches": max_searches})
        notes, passages = out.get("notes", []), {int(e.eid): e for e in out.get("passages", [])}
        named = [passages[n] for n in dict.fromkeys(n["passage"] for n in notes)]
        report = {"named": named, "rest": [e for e in passages.values() if e not in named],
                  "failed": bool(out.get("failure")) and not named}
        details = {
            "agent": name, "question": task["question"], "searches": out.get("searches", []),
            "notes": [{"chunk_id": passages[n["passage"]].chunk_id, "note": n["note"]} for n in notes],
            "dropped_notes": out.get("dropped", []), "missing": out.get("missing", ""), "failure": out.get("failure"),
        }
        return report, details, counts

    # -- nodes -----------------------------------------------------------------

    def plan(self, state: TeamState) -> dict:
        if (stop := self._out_of_time(state, "plan")):
            return stop
        documents = self.tools.list_documents()
        out, counts = self._hand_to(lead_agent, "lead", "split the question",
                                    {"job": "plan", "question": state["question"], "documents": documents})
        if out.get("failure"):
            return {**counts, **self._failed(state, "plan", f"the lead's plan failed: {out['failure']}")}
        tasks, unknown = [], []
        for q in out["plan"]:
            unknown += [d for d in q["documents"] if d not in documents]
            named = list(dict.fromkeys(d for d in q["documents"] if d in documents))[:MAX_NAMED_DOCUMENTS]
            if (task := {"question": q["question"], "documents": named}) not in tasks:
                tasks.append(task)
        kept = tasks[:self.s.max_researchers]
        return {**counts, "tasks": kept, **self._event(
            state, "plan", f"The lead planned {len(kept)} smaller question(s)",
            questions=kept, unknown_documents=unknown, not_used=[t["question"] for t in tasks[len(kept):]])}

    def research(self, state: TeamState) -> dict:
        if (stop := self._out_of_time(state, "research")):
            return stop
        number = len(state["reports"]) + 1
        report, details, counts = self._research(
            f"researcher {number}", state["tasks"][number - 1], SEARCHES_PER_RESEARCHER)
        if report["failed"]:
            summary = f"Researcher {number} failed"
        else:
            summary = f"Researcher {number} named {len(report['named'])} passage(s)"
        return {**counts, "reports": [report], **self._event(state, "research", summary, **details)}

    def select(self, state: TeamState) -> dict:
        if (stop := self._out_of_time(state, "select")):
            return stop
        reports = state["reports"]
        if all(r["failed"] for r in reports):
            return self._failed(state, "select", f"every researcher failed: {state['agents'][-1]['failure']}")
        evidence, named = select_passages(reports, self.s.max_evidence)
        return {"evidence": evidence, **self._event(
            state, "select", f"Chose {len(evidence)} passage(s): {named} from notes, {len(evidence) - named} from search",
            from_notes=named, from_search=len(evidence) - named)}

    def answer(self, state: TeamState) -> dict:
        if (stop := self._out_of_time(state, "answer")):
            return stop
        correction = state.get("correction")
        evidence = correction["evidence"] if correction else state["evidence"]
        if not evidence:
            text = self.s.answer_rules.refusal if self.s.answer_rules else ABSTAIN_TEXT
            return {"answer": text, "citations": validate_citations(self._checked_text(text), []),
                    **self._event(state, "answer", "No passages found; refusing without a model call")}
        out, counts = self._hand_to(
            lead_agent, "lead", "rewrite the answer" if correction else "write the answer",
            {"job": "write", "question": state["question"], "evidence": evidence,
             "feedback": correction["feedback"] if correction else None})
        if out["failure"]:
            return {**counts, **self._failed(state, "answer", f"the lead's answer failed: {out['failure']}")}
        text, _ = normalize_citations(out["answer"])
        report = validate_citations(self._checked_text(text), evidence)
        return {
            **counts, "answer": text, "evidence": evidence, "citations": report,
            "revision_count": 1 if correction else 0,
            **self._event(state, "answer", f"The lead {'rewrote' if correction else 'wrote'} the answer, citing "
                          f"{len(report.valid_ids)} of {len(evidence)} passage(s)",
                          cited=report.valid_ids, invalid=report.invalid_ids, abstained=report.abstained),
        }

    def check(self, state: TeamState) -> dict:
        if self._left() <= 0:
            return self._event(state, "check", "Not checked: time budget exhausted")
        cited = [e for e in state["evidence"] if e.eid in state["citations"].valid_ids]
        out, counts = self._hand_to(checker_agent, "checker", "check the answer", {
            "question": state["question"], "draft": self._checked_text(state["answer"]),
            "passages": cited or state["evidence"], "refusal": not cited})
        by = {"checker": "by the checker", "code": "for problems that code found",
              "both": "by the checker, and for problems that code found", None: ""}[out["sent_back_by"]]
        summary = {"accepted": "The checker accepted the answer", "failed": "The checker failed",
                   "sent_back": ""}[out["verdict"]]
        summary = "; ".join(filter(None, [summary, by and f"The answer was sent back {by}"]))
        check = {k: out.get(k) for k in ("verdict", "sent_back_by", "problems", "search_for", "failure", "reply")}
        return {**counts, "check": check, **self._event(state, "check", summary, **check)}

    def correct(self, state: TeamState) -> dict:
        """Prepares the rewrite, with one more researcher if something should be looked up."""
        check, evidence, counts, details = state["check"], state["evidence"], {}, {}
        helpful: list[str] = []
        if check["search_for"]:
            # A new piece of work: this researcher knows nothing about the earlier ones.
            report, details, counts = self._research(
                "researcher 1", {"question": check["search_for"], "documents": []}, max_searches=1)
            evidence = add_passages(evidence, state["citations"].valid_ids, report, self.s.max_evidence)
            named = {e.chunk_id for e in report["named"]}
            helpful = [e.eid for e in evidence if e.chunk_id in named]
        before = {e.chunk_id for e in state["evidence"]}
        added = [e.eid for e in evidence if e.chunk_id not in before]
        # A citation that was invented could now point at a new passage.
        invented = state["citations"].invalid_ids
        draft, *problems = (without_citations(t, invented) for t in (self._checked_text(state["answer"]), *check["problems"]))
        feedback = correction_feedback(draft, problems, helpful)
        return {**counts, "correction": {"evidence": evidence, "feedback": feedback}, **self._event(
            state, "correct", f"Preparing the rewrite: {len(added)} new passage(s)", added=added, **details)}

    def finalize(self, state: TeamState) -> dict:
        status, answer = state.get("status"), state.get("answer", "")
        verdict = state["check"]["verdict"]
        if status == "failed":
            answer = f"The team could not complete this question: {state['error']}"
        elif status == "timeout":
            answer = answer or "The team ran out of time before producing an answer."
        elif not state["evidence"]:
            status = "completed_unverified" if any(a["failure"] for a in state["agents"]) else "completed"
        elif citation_problems(self._checked_text(answer), state["evidence"]):
            status = "qualified"
        elif state["revision_count"]:
            status = "completed_unverified"      # nobody checks the rewrite
        else:
            status = {"accepted": "completed", "sent_back": "qualified"}.get(verdict, "completed_unverified")
        return {"status": status, "answer": answer, "citations": None if status == "failed" else state.get("citations"),
                **self._event(state, "finalize", f"Finished: {status.replace('_', ' ')}")}

    # -- wiring ----------------------------------------------------------------

    def graph(self):
        def unless_stopped(route: Callable[[TeamState], str]) -> Callable[[TeamState], str]:
            return lambda state: "finalize" if state.get("status") else route(state)

        def after_research(state: TeamState) -> str:
            return "research" if len(state["reports"]) < len(state["tasks"]) else "select"

        def after_answer(state: TeamState) -> str:
            return "check" if state["evidence"] and not state["revision_count"] else "finalize"

        def after_check(state: TeamState) -> str:
            again = (state["check"]["sent_back_by"] and self.s.max_corrections > 0
                     and self._left() > MIN_TIME_FOR_CORRECTION_S)
            return "correct" if again else "finalize"

        g = StateGraph(TeamState)
        for name in ("plan", "research", "select", "answer", "check", "correct", "finalize"):
            g.add_node(name, getattr(self, name))
        g.add_edge(START, "plan")
        g.add_conditional_edges("plan", unless_stopped(lambda _: "research"), ["research", "finalize"])
        g.add_conditional_edges("research", unless_stopped(after_research), ["research", "select", "finalize"])
        g.add_conditional_edges("select", unless_stopped(lambda _: "answer"), ["answer", "finalize"])
        g.add_conditional_edges("answer", unless_stopped(after_answer), ["check", "finalize"])
        g.add_conditional_edges("check", after_check, ["correct", "finalize"])
        g.add_edge("correct", "answer")
        g.add_edge("finalize", END)
        return g.compile()


def run_team(
    question: str,
    retriever: SearchableRetriever,
    chat_model: ChatModel,
    *,
    settings: Optional[TeamSettings] = None,
) -> TeamResult:
    """Answer `question` with the team. Never raises for model failures."""
    settings = settings or TeamSettings()
    team = _Team(RetrievalTools(retriever), chat_model, settings)
    initial: TeamState = {
        "question": question, "tasks": [], "reports": [], "evidence": [],
        "check": {"verdict": "not_run", "sent_back_by": None, "reply": None},
        "revision_count": 0, "trace": [], "agents": [],
        "llm_calls": 0, "retrieval_calls": 0, "prompt_tokens": 0, "completion_tokens": 0,
    }
    # plan, select, answer, check, correct, answer and finalize, plus one step for each researcher
    final = team.graph().invoke(initial, config={"recursion_limit": settings.max_researchers + 10})
    agents = final["agents"]
    read = [chunk_id for a in agents for chunk_id in a["passages"]]
    check = final["check"]
    return TeamResult(
        question=question,
        answer=final["answer"],
        status=final["status"],
        evidence=final["evidence"],
        citations=final.get("citations"),
        revision_count=final["revision_count"],
        llm_calls=final["llm_calls"],
        retrieval_calls=final["retrieval_calls"],
        prompt_tokens=final["prompt_tokens"],
        completion_tokens=final["completion_tokens"],
        elapsed_s=time.monotonic() - team.start,
        error=final.get("error"),
        trace=final["trace"],
        plan=[t["question"] for t in final["tasks"]],
        agents=agents,
        passages_read=len(set(read)),
        passage_reads=len(read),
        failures=[{"agent": a["name"], "what": a["failure"]} for a in agents if a["failure"]],
        researchers=len(final["reports"]),
        sent_back=bool(check["sent_back_by"]),
        checker_verdict=check["verdict"],
        checker_reply=check["reply"],
        sent_back_by=check["sent_back_by"],
    )
