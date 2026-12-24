"""
evals/runner.py — Run a question set through the approaches being compared.

    standard      one search, one answer
    agentic       the agent
    team          a lead, up to three researchers and a checker
    everything    no search: every document of the set in one prompt
    no_documents  the bare question, to see what the model already knows; never compared
    original      the code before the upgrade

All modes share one index of the set's corpus with the same embedding
model, reranker, retrieval settings and generator model. Each answer is
written as one JSONL record; metrics are computed later from the records
(evals/report.py), so scoring changes never require re-running models.

A fair run (EvalConfig.fair) also gives every approach the same limits and
measures them under the same conditions. See EvalConfig and schedule().
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import time
import traceback
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from itertools import takewhile
from pathlib import Path
from typing import Callable, Iterator, Optional

import httpx
from langchain_core.documents import Document
from pydantic import ValidationError

import config
import ingest
import retriever as r
from agent import AgentSettings, run_agent
from agent.team import MAX_NAMED_DOCUMENTS, TeamSettings, run_team
from agent.team_prompts import (
    MAX_NOTES,
    MAX_PROBLEMS,
    MAX_QUESTION_CHARS,
    CheckReply,
    ResearchNotes,
    check_messages,
    correction_feedback,
    research_messages,
)
from agent.tools import HybridSearchArgs
from agent.verifier import numeric_mismatches
from answer_rules import ANSWER_LINE, SHARED_RULES, AnswerRules, without_answer_line
from citations import build_evidence
from evals import lock
from evals.dataset import EVALS, Case, corpus_manifest, manifest_problems, question_set
from evals.meter import (
    MAX_FAILED_IN_A_ROW,
    MeteredModel,
    PromptTooLongError,
    TimedRetriever,
    estimate_tokens,
    failure_kind,
    has_thinking,
    server_failure,
    timed_out,
)
from llm import ChatModel, LLMError, LLMUnavailableError
from llm.ollama import OllamaChatModel

REPO = EVALS.parent
MODES = ("original", "standard", "agentic", "team", "everything", "no_documents")
ANSWER_ROOM = 1024          # tokens kept free for the answer when a run sets no answer limit
MAX_PIECES = 999            # citation IDs have at most three digits (citations.CITE_RE)
REREAD_QUESTION = "Reply with the single word OK."
FILLER = "This sentence is only here to make the prompt longer. "
TRIES, PAUSE_S = 3, 30.0    # a test of the server is repeated, because it may be busy with a request that was given up
NEUTRAL_SEARCH = "general information"

# Ollama's own defaults (DefaultOptions in its api/types.go, and docs.ollama.com/modelfile, both read
# on 2026-12-23). Every fair run sends them, because some models ship their own.
SAMPLING = {"top_k": 40, "top_p": 0.9, "min_p": 0.0, "repeat_penalty": 1.0, "repeat_last_n": 64,
            "presence_penalty": 0.0, "frequency_penalty": 0.0}


@dataclass
class EvalConfig:
    out_dir: str
    modes: list[str] = field(default_factory=lambda: ["standard", "agentic"])
    repeats: int = 3
    case_ids: list[str] = field(default_factory=list)
    tags: list[str] = field(default_factory=list)
    generator_model: str = config.OLLAMA_MODEL
    temperature: Optional[float] = None          # None = the application's own; a fair run records its value
    base_seed: Optional[int] = 1000              # repeat i uses base_seed + i; None = unseeded
    top_k: Optional[int] = None                  # passages the single search reads; fair: 12
    candidate_pool: Optional[int] = None         # candidates before reranking; fair: 50
    reranking: Optional[bool] = None             # fair: True
    embed_model: str = config.EMBED_MODEL
    chunk_size: Optional[int] = None             # characters; fair: 1200, plus the title line
    chunk_overlap: Optional[int] = None          # fair: 150
    title_lines: Optional[bool] = None           # every passage starts with its document's title; fair: True
    search_device: Optional[str] = None          # where the search models run; fair: "cpu". App: their own choice
    rerank_model: str = config.RERANK_MODEL
    max_revisions: int = config.AGENT_MAX_REVISIONS
    original_ref: str = "909df31"                # pre-upgrade commit for the baseline mode
    label: str = "development"                   # "official" only after label approval
    question_set: str = "small"
    part: str = "dev"                            # or "locked"; see evals/lock.py
    # A fair run takes the approaches in turn, warms the model up first, starts every prompt with
    # its own line, gives every approach the same instructions (answer_rules.py), and stops rather than
    # let a prompt be cut, a server failure count as a wrong answer or a search go without the reranker.
    # The default is the old way for the small set and a fair run for any other.
    fair: Optional[bool] = None
    # Limits, the same for every approach. None becomes the app's own value, or in a fair run the
    # value on the right.
    max_evidence: Optional[int] = None           # passages an answer may be written from; fair: top_k
    num_ctx: Optional[int] = None                # context window; fair: 12288
    answer_tokens: Optional[int] = None          # longest reply to any call; fair: 1024. App: no limit
    call_timeout_s: Optional[float] = None       # fair: 600
    agent_timeout_s: Optional[float] = None      # for one answer of the agent or the team; fair: 600
    think: Optional[bool] = None                 # fair: False. App: the model decides
    sampling: Optional[dict] = None              # fair: SAMPLING. App: the model's own

    def __post_init__(self) -> None:
        if self.fair is None:
            self.fair = self.question_set != "small"
        if self.top_k is None:
            self.top_k = 12 if self.fair else config.TOP_K
        limits = (
            {"temperature": config.LLM_TEMPERATURE, "chunk_size": 1200, "chunk_overlap": 150, "title_lines": True, "candidate_pool": 50, "reranking": True,
             "search_device": "cpu", "max_evidence": self.top_k, "num_ctx": 12288, "answer_tokens": 1024, "call_timeout_s": 600.0,
             "agent_timeout_s": 600.0, "think": False, "sampling": dict(SAMPLING)}
            if self.fair else
            {"chunk_size": config.CHUNK_SIZE, "chunk_overlap": config.CHUNK_OVERLAP, "title_lines": False,
             "candidate_pool": config.CANDIDATE_POOL, "reranking": config.RERANKING_ENABLED,
             "max_evidence": config.AGENT_MAX_EVIDENCE, "num_ctx": config.LLM_NUM_CTX,
             "call_timeout_s": config.LLM_TIMEOUT_S, "agent_timeout_s": config.AGENT_TIME_BUDGET_S})
        for name, value in limits.items():
            if getattr(self, name) is None:
                setattr(self, name, value)

    @property
    def rules(self) -> Optional[AnswerRules]:
        return SHARED_RULES if self.fair else None

    @property
    def answer_room(self) -> int:
        return self.answer_tokens or ANSWER_ROOM


# What may differ when a run continues in the same folder. Anything else would mix two setups.
_MAY_CHANGE = {"out_dir", "modes", "repeats", "case_ids", "tags", "label"}


def agent_settings(cfg: EvalConfig) -> AgentSettings:
    return AgentSettings(max_revisions=cfg.max_revisions, simple_k=cfg.top_k, max_evidence=cfg.max_evidence,
                         time_budget_s=cfg.agent_timeout_s, answer_rules=cfg.rules)


def team_settings(cfg: EvalConfig) -> TeamSettings:
    """The agent's limits. The team has one round of corrections at most, whatever max_revisions says."""
    return TeamSettings(passages_per_search=cfg.top_k, max_evidence=cfg.max_evidence, time_budget_s=cfg.agent_timeout_s,
                        max_corrections=min(cfg.max_revisions, 1), answer_rules=cfg.rules)


def _same_limits(cfg: EvalConfig) -> bool:
    """Whether the team works under the agent's limits. All others are the model's, which everyone shares."""
    agent, team = agent_settings(cfg), team_settings(cfg)
    return (agent.simple_k, agent.max_evidence, agent.time_budget_s, agent.answer_rules, agent.max_revisions) == (
        team.passages_per_search, team.max_evidence, team.time_budget_s, team.answer_rules, team.max_corrections)


# Settings that a config.json from before they existed doesn't name, and what such a run used.
_ADDED_LATER = {"title_lines": False, "search_device": None}


def config_problem(cfg: EvalConfig) -> Optional[str]:
    unknown = [m for m in cfg.modes if m not in MODES]
    if unknown:
        return f"unknown mode(s) {', '.join(unknown)}; known: {', '.join(MODES)}"
    if cfg.fair and cfg.max_evidence != cfg.top_k:
        return "in a fair run the agent may read as many passages as the single search"
    if "original" in cfg.modes and (cfg.fair or cfg.num_ctx != config.LLM_NUM_CTX):
        return "the original code has fixed limits and its own process, so it can't join a run that sets them"
    if cfg.fair and "team" in cfg.modes and not _same_limits(cfg):
        return "in a fair run the team needs the same limits as the agent: passages, time, instructions and one correction"
    if {"agentic", "team"} & set(cfg.modes):
        try:
            HybridSearchArgs(query="x", k=cfg.top_k)
        except ValidationError:
            return (f"the agent's search tool can't return {cfg.top_k} passages at once "
                    "(the limit is HybridSearchArgs.k in agent/tools.py)")
    return None


def _searchable(question: str) -> bool:
    """The agent's simple route searches with the whole question, and its search tool limits the length."""
    try:
        HybridSearchArgs(query=question.strip())
    except ValidationError:
        return False
    return True


def select_cases(cfg: EvalConfig, cases: Optional[list[Case]] = None) -> list[Case]:
    cases = cases if cases is not None else question_set(cfg.question_set).cases()
    if cfg.case_ids:
        cases = [c for c in cases if c.id in set(cfg.case_ids)]
    if cfg.tags:
        cases = [c for c in cases if set(cfg.tags) & set(c.tags)]
    return cases


def _git(*args: str) -> str:
    return subprocess.run(["git", *args], cwd=REPO, capture_output=True, text=True).stdout.strip()


def _untracked_outside_results(limit: int = 20) -> list[str]:
    """Untracked, non-ignored files (outside gitignored result folders), for transparency."""
    paths = _git("ls-files", "--others", "--exclude-standard").splitlines()
    return paths[:limit]


def _installed_models(timeout: float = 3) -> list[dict]:
    return httpx.get(f"{config.OLLAMA_BASE_URL}/api/tags", timeout=timeout).json().get("models", [])


def _identity(name: str, installed: list[dict]) -> dict:
    match = next((m for full in (name, f"{name}:latest") for m in installed if m["name"] == full), None)
    return {"name": match["name"] if match else name, "digest": match.get("digest") if match else None}


def environment(cfg: EvalConfig) -> dict:
    corpus_dir = question_set(cfg.question_set).corpus_dir
    env = {
        "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        # "+uncommitted" means tracked files differ from the commit. Untracked files
        # (e.g. generated outputs) are listed separately rather than marking the commit.
        # A fair run compares it later, and git makes its own short form longer as the repository grows.
        "git_commit": _git("rev-parse", "--short=12" if cfg.fair else "--short", "HEAD")
        + ("+uncommitted" if _git("status", "--porcelain", "--untracked-files=no") else ""),
        "untracked_files": _untracked_outside_results(),
        "python": sys.version.split()[0],
        "platform": f"{platform.system()} {platform.release()} {platform.machine()}",
        "processor": platform.processor(),
        "corpus_version": corpus_manifest(corpus_dir)["version"],
        "corpus_checksum": hashlib.sha256((corpus_dir / "MANIFEST.json").read_bytes()).hexdigest()[:16],
        "backend": "ollama (direct)",
        "model": {"name": cfg.generator_model, "digest": None},
    }
    try:
        env["ollama_version"] = httpx.get(f"{config.OLLAMA_BASE_URL}/api/version", timeout=3).json().get("version")
        tags = _installed_models()
        env["model"] = _identity(cfg.generator_model, tags)
        env["model_digests"] = {m["name"]: m.get("digest", "")[:12] for m in tags
                                if m["name"].split(":")[0] == cfg.generator_model.split(":")[0]}
    except httpx.HTTPError:
        env["ollama_version"] = None
    return env


def preflight(cfg: EvalConfig) -> Optional[str]:
    """Problem that would make every live answer fail (server down, model missing), or None."""
    try:
        tags = _installed_models(timeout=5)
    except httpx.HTTPError:
        return f"Ollama is not reachable at {config.OLLAMA_BASE_URL} (start it with `ollama serve`)"
    names = {m["name"] for m in tags} | {m["name"].split(":")[0] for m in tags if m["name"].endswith(":latest")}
    if cfg.generator_model not in names:
        return f"model '{cfg.generator_model}' is not available in Ollama (run `ollama pull {cfg.generator_model}`)"
    if cfg.num_ctx != config.LLM_NUM_CTX:
        # Ollama quietly lowers a window the model wasn't trained for.
        info = httpx.post(f"{config.OLLAMA_BASE_URL}/api/show", json={"model": cfg.generator_model},
                          timeout=5).json().get("model_info", {})
        longest = next((v for key, v in info.items() if key.endswith(".context_length")), None)
        if longest and cfg.num_ctx > longest:
            return f"'{cfg.generator_model}' has a context window of {longest:,} tokens, less than --num-ctx {cfg.num_ctx:,}"
    return None


def build_index(cfg: EvalConfig, run_dir: Path, embeddings=None) -> str:
    """The run's index. One from an earlier start is only used again if it was built in the same way."""
    index_dir, corpus_dir = run_dir / "index", question_set(cfg.question_set).corpus_dir
    built_with = index_dir / "built_with.json"
    settings = {name: getattr(cfg, name) for name in ("chunk_size", "chunk_overlap", "title_lines", "embed_model", "search_device")}
    settings["corpus"] = hashlib.sha256((corpus_dir / "MANIFEST.json").read_bytes()).hexdigest()
    if (index_dir / ingest.MANIFEST_FILE).exists():          # written last, so a crash can't leave half an index
        # An index without this file is from an older run, whose config.json was checked already.
        earlier = json.loads(built_with.read_text()) if built_with.exists() else settings
        if (changed := [name for name in settings if earlier.get(name) != settings[name]]):
            raise ValueError(f"the index in {run_dir} was built with other settings ({', '.join(changed)}). Use a new folder")
    else:
        lock.save_json(built_with, settings)
        report = ingest.ingest_documents(
            ingest_dir=str(corpus_dir), index_dir=str(index_dir),
            chunk_size=cfg.chunk_size, chunk_overlap=cfg.chunk_overlap, embed_model=cfg.embed_model,
            embeddings=embeddings, title_lines=cfg.title_lines, device=cfg.search_device,
        )
        problems = [f"{name} {why}" for name, why in report.skipped] + report.warnings
        if problems:
            shutil.rmtree(index_dir)
            raise ValueError(f"the corpus wasn't indexed in full: {'; '.join(problems)}")
    return str(index_dir)


def load_documents(corpus_dir: Path) -> list[Document]:
    """Every document of a set in file-name order, as pieces that can be cited: PDF pages, or whole
    text and Word files."""
    warnings: list[str] = []
    entries = []
    for name in ingest.list_ingestible_files(str(corpus_dir)):
        found = [e for e in ingest.load_doc(str(corpus_dir / name), warnings) if e[0].strip()]
        if not found:
            warnings.append(f"{name} has no text")
        entries += found
    if len(entries) > MAX_PIECES:
        warnings.append(f"{len(entries)} pages, but citation IDs only go up to {MAX_PIECES}")
    if warnings:
        raise ValueError(f"the documents can't all go into one prompt: {'; '.join(warnings)}")
    ids = ingest.assign_chunk_ids((source, loc, text) for text, source, loc in entries)
    return [Document(page_content=text, metadata={"chunk_id": cid, "source": source, "loc": loc})
            for (text, source, loc), cid in zip(entries, ids, strict=True)]


def _evidence_dicts(evidence) -> list[dict]:
    return [{"eid": e.eid, "chunk_id": e.chunk_id, "source": e.source, "loc": e.loc, "text": e.text} for e in evidence]


def _mismatches(answer: str, evidence, rules: Optional[AnswerRules]) -> int:
    return len(numeric_mismatches(without_answer_line(answer) if rules else answer, evidence))


def run_standard(case: Case, retriever, model: ChatModel, rules: Optional[AnswerRules] = None) -> dict:
    t = time.perf_counter()
    try:
        out = r.build_rag_chain(retriever, chat_model=model, rules=rules).invoke(case.question)
    except LLMError as e:
        return {"error": f"{type(e).__name__}: {e}", "latency_s": round(time.perf_counter() - t, 3),
                "llm_calls": 1, "retrieval_calls": 1}
    rep = out["citations"]
    llm = out["llm"]
    return {
        "answer": out["answer"], "abstained": rep.abstained,
        "evidence": _evidence_dicts(out["evidence"]), "cited_ids": rep.valid_ids,
        "citations": rep.to_dict(), "numeric_mismatches": _mismatches(out["answer"], out["evidence"], rules),
        "llm_calls": 1, "retrieval_calls": 1,
        "prompt_tokens": llm.prompt_tokens, "completion_tokens": llm.completion_tokens,
        "latency_s": round(time.perf_counter() - t, 3), "status": "answered",
    }


def run_agentic(case: Case, retriever, model: ChatModel, cfg: EvalConfig) -> dict:
    res = run_agent(case.question, retriever, model, settings=agent_settings(cfg))
    rep = res.citations
    return {
        "answer": res.answer, "abstained": bool(rep and rep.abstained),
        "evidence": _evidence_dicts(res.evidence), "cited_ids": rep.valid_ids if rep else [],
        "citations": rep.to_dict() if rep else None,
        "numeric_mismatches": _mismatches(res.answer, res.evidence, cfg.rules),
        "verification": res.verification.to_dict() if res.verification else None,
        "status": res.status, "route": res.route, "planner_fallback": res.planner_fallback,
        "revision_count": res.revision_count, "llm_calls": res.llm_calls, "retrieval_calls": res.retrieval_calls,
        "prompt_tokens": res.prompt_tokens, "completion_tokens": res.completion_tokens,
        "latency_s": round(res.elapsed_s, 3), "error": res.error,
        "trace": [f"{e['node']}: {e['summary']}" for e in res.trace],
        "source_selections": res.source_selections,
    }


def run_team_mode(case: Case, retriever, model: MeteredModel, cfg: EvalConfig) -> dict:
    res = run_team(case.question, retriever, model, settings=team_settings(cfg))
    rep = res.citations
    # The agents work one after another, and each entry counts every call it sent. So the calls can be
    # dealt out in order, and the team doesn't need to know that it is measured.
    makers = [a for a in res.agents for _ in range(a["llm_calls"])]
    if len(makers) == len(model.calls):
        for call, a in zip(model.calls, makers, strict=True):
            call.update(agent=a["name"], task=a["task"])
    return {
        "answer": res.answer, "abstained": bool(rep and rep.abstained),
        "evidence": _evidence_dicts(res.evidence), "cited_ids": rep.valid_ids if rep else [],
        "citations": rep.to_dict() if rep else None,
        "numeric_mismatches": _mismatches(res.answer, res.evidence, cfg.rules),
        "status": res.status, "revision_count": res.revision_count, "llm_calls": res.llm_calls,
        "retrieval_calls": res.retrieval_calls, "prompt_tokens": res.prompt_tokens,
        "completion_tokens": res.completion_tokens, "latency_s": round(res.elapsed_s, 3),
        "error": res.error or (res.status if res.status in ("failed", "timeout") else None),
        "trace": [f"{e['node']}: {e['summary']}" for e in res.trace], "events": res.trace,
        **{name: getattr(res, name) for name in ("plan", "agents", "failures", "researchers", "passages_read",
                                                 "passage_reads", "sent_back", "checker_verdict", "checker_reply", "sent_back_by")},
    }


def everything_tokens(cfg: EvalConfig, case: Case, documents: list[Document]) -> int:
    """Estimated tokens of the prompt with every document. The first line has the same length for every answer."""
    system, *rest = r.build_standard_messages(case.question, build_evidence(documents), cfg.rules)
    line = _first_line(cfg)
    return estimate_tokens([{**system, "content": f"{line}\n\n{system['content']}"} if line else system, *rest])


def run_everything(case: Case, documents: list[Document], model: MeteredModel, cfg: EvalConfig,
                   fits: Optional[bool] = None) -> dict:
    """Every document in one prompt, or a "does_not_fit" record if they are too long for the window.

    fits: decided for the whole run, so that a fair run does this for every question or for none. None
    decides it for this question alone.

    This is the single search with all documents in place of the passages it finds: same rules, same
    prompt (documents first, then the question) and same citation check. The one difference is that a
    citation points to a page or a whole file, not to a short passage, so it is easier to get right.
    """
    needed = model.estimate(r.build_standard_messages(case.question, build_evidence(documents), cfg.rules))
    if not (needed + cfg.answer_room <= cfg.num_ctx if fits is None else fits):
        return {"status": "does_not_fit", "estimated_tokens": needed, "window": cfg.num_ctx,
                "answer_room": cfg.answer_room, "llm_calls": 0, "retrieval_calls": 0}
    rec = run_standard(case, lambda _question: documents, model, cfg.rules)
    # The documents are the same for every answer, so they are saved once, next to the records.
    return {**rec, "evidence": [], "evidence_file": "documents.jsonl", "retrieval_calls": 0}


def run_no_documents(case: Case, model: ChatModel, cfg: EvalConfig) -> dict:
    """The bare question: no documents, no rules and no citations. In a fair run it asks for the same
    last line as the others, except that the model says when it doesn't know, not when the documents don't."""
    prompt = case.question
    if cfg.fair:
        prompt = f"{prompt}\n\n{ANSWER_LINE} If you do not know the answer, say in that line that it is unknown."
    t = time.perf_counter()
    try:
        llm = model.complete([{"role": "user", "content": prompt}])
    except LLMError as e:
        return {"error": f"{type(e).__name__}: {e}", "latency_s": round(time.perf_counter() - t, 3),
                "llm_calls": 1, "retrieval_calls": 0}
    return {"answer": llm.text.strip(), "evidence": [], "cited_ids": [], "citations": None,
            "llm_calls": 1, "retrieval_calls": 0, "prompt_tokens": llm.prompt_tokens,
            "completion_tokens": llm.completion_tokens, "latency_s": round(time.perf_counter() - t, 3),
            "status": "answered"}


class RunStopped(RuntimeError):
    """The run stopped because of a fault in this program or its search. The message never quotes a question."""


def _fault(e: Exception, start: float, metered: MeteredModel, search: TimedRetriever) -> dict:
    """The record of an answer that failed because of us. _handle_failure() decides whether it is saved."""
    where = " < ".join(f"{Path(f.filename).name}:{f.lineno}" for f in traceback.extract_tb(e.__traceback__)[:-5:-1])
    return {"error": f"ProgramError: {type(e).__name__}", "latency_s": round(time.perf_counter() - start, 3),
            "llm_calls": len(metered.calls), "retrieval_calls": search.searches,
            "program_error": {"error": "ProgramError", "type": type(e).__name__, "where": where, "message": str(e)[:500],
                              "in_search": bool(search.error)}}


def _first_line(cfg: EvalConfig, *parts) -> str:
    """The line that makes the prompts of one answer unlike any other's. The same run repeats the same lines."""
    if not cfg.fair:
        return ""
    return "Request " + hashlib.sha256("/".join(map(str, (cfg.question_set, *parts))).encode()).hexdigest()[:12]


def run_case(mode: str, case: Case, repeat: int, retriever, model: ChatModel, cfg: EvalConfig,
             documents: list[Document], everything_fits: Optional[bool] = None) -> dict:
    """One answer, with its search time, its model time and one entry per model call."""
    line = _first_line(cfg, repeat, case.id, mode)
    search = TimedRetriever(inner=retriever)
    metered = MeteredModel(model, cfg.num_ctx, line, cfg.answer_room if cfg.fair else None)
    start = time.perf_counter()
    try:
        if mode == "standard":
            rec = run_standard(case, search, metered, cfg.rules)
        elif mode == "agentic":
            rec = run_agentic(case, search, metered, cfg)
        elif mode == "team":
            rec = run_team_mode(case, search, metered, cfg)
        elif mode == "everything":
            rec = run_everything(case, documents, metered, cfg, everything_fits)
        else:
            rec = run_no_documents(case, metered, cfg)
    except PromptTooLongError as e:
        # It would be too long every time, so it counts as an answer that failed.
        rec = {"error": f"{type(e).__name__}: {e}", "latency_s": round(time.perf_counter() - start, 3),
               "llm_calls": len(metered.calls), "retrieval_calls": search.searches}
    except Exception as e:
        if not cfg.fair:
            raise
        rec = _fault(e, start, metered, search)
    if cfg.fair and search.error:                # the agent or the team may have gone on without it
        rec = _fault(search.error, start, metered, search)
    calls = metered.calls
    rec.update({
        "search_s": round(search.seconds, 3), "model_s": round(metered.seconds, 3), "calls": calls,
        "prompt_may_be_cut": any(c.get("prompt_may_be_cut") for c in calls),
        "thinking_found": has_thinking(rec.get("answer") or "") or any(c.get("thinking") for c in calls),
        "over_app_time_limit": rec.get("latency_s", 0) > config.AGENT_TIME_BUDGET_S,
    })
    if mode == "everything" and cfg.fair and rec.get("status") == "answered" and not server_failure(calls):
        # Its own first line made the model read every document from the start, and that is the time
        # recorded above. Asking something else behind the same line and documents shows how long
        # the reading takes when the server can reuse it. This isn't part of the answer or its time.
        again = MeteredModel(model, cfg.num_ctx, line)
        try:
            again.complete(r.build_standard_messages(REREAD_QUESTION, build_evidence(documents), cfg.rules))
        except Exception as e:                   # the answer is there, so nothing that goes wrong here may lose it
            again.calls = again.calls or [{}]
            again.calls[0].setdefault("error", type(e).__name__)
        rec["reread"] = again.calls[0]
    return rec


# Four approaches: each is once in every place, and once directly before and directly after each other one.
_FOUR_ORDERS = ((0, 1, 3, 2), (1, 2, 0, 3), (2, 3, 1, 0), (3, 0, 2, 1))


def turn_order(modes: list[str], question: int, repeat: int) -> list[str]:
    """The order of the approaches for one question (0, 1, ...) and repeat.

    With up to three approaches, the start moves on with every second question and every repeat, and
    odd questions run the order backwards. With three, questions 0 to 5 use all six orders, and so does
    every six after them, so each approach is equally often first, second and third, and before and
    after each other one. Over three repeats, each approach takes every place once on the same question.
    With four approaches, every four questions use the four orders above, and so do four repeats.
    """
    if len(modes) > 4:
        raise ValueError(f"there is no balanced order for {len(modes)} approaches yet")
    if len(modes) == 4:
        return [modes[i] for i in _FOUR_ORDERS[(question + repeat - 1) % 4]]
    shift = (question // 2 + repeat) % len(modes) if modes else 0
    order = modes[shift:] + modes[:shift]
    return order if question % 2 == 0 else order[::-1]


def running_order(cfg: EvalConfig, everything_fits: bool = True) -> dict[str, list[str]]:
    """Which approaches of a fair run take turns, and which come after them on every question.

    no_documents isn't compared, and "everything" makes no model call if the documents don't fit. Among
    the others, either would leave one approach more often behind a pause or a short prompt.
    """
    modes = [m for m in cfg.modes if m != "original"]
    after = [m for m in modes if m == "everything" and not everything_fits] + [m for m in modes if m == "no_documents"]
    return {"in_turn": [m for m in modes if m not in after], "after_them": after}


def schedule(cfg: EvalConfig, cases: list[Case], everything_fits: bool = True) -> Iterator[tuple[int, Case, str, int]]:
    """(repeat, case, mode, position) for every answer, in the order they run.

    In a fair run, the turns are counted through one question type after the other, although the questions
    run in the order of the file. So the order is balanced within each type too, as far as its number of
    questions allows. What isn't balanced is which question comes before which.
    """
    modes = [m for m in cfg.modes if m != "original"]
    order = running_order(cfg, everything_fits)
    turn = {c.id: i for i, c in enumerate(sorted(cases, key=lambda c: c.category))}
    for repeat in range(1, cfg.repeats + 1):
        if cfg.fair:
            for c in cases:
                turns = turn_order(order["in_turn"], turn[c.id], repeat) + order["after_them"]
                for position, mode in enumerate(turns, start=1):
                    yield repeat, c, mode, position
        else:
            for position, mode in enumerate(modes, start=1):
                for c in cases:
                    yield repeat, c, mode, position


def _earlier_reply(cfg: EvalConfig) -> int:
    """Estimated tokens of a reply at the limit, when it is part of a later prompt. It counts one and a half
    times, because estimates run up to 1.4 times too high (see estimate_tokens). Text with more symbols
    than that can still be too long. That one answer then counts as an error."""
    return cfg.answer_room * 3 // 2


def densest_passages(cfg: EvalConfig, chunks: list[dict]) -> list:
    """As many passages as an answer may use, those with the most tokens."""
    longest = sorted(chunks, key=lambda c: estimate_tokens([{"role": "user", "content": c["text"]}]),
                     reverse=True)[:cfg.top_k]
    return build_evidence(Document(page_content=c["text"], metadata=c) for c in longest)


def team_prompts(cfg: EvalConfig, question: str, passages: list) -> dict[str, int]:
    """Tokens of the longest prompt of each member of the team, with room for its reply.

    That is the lead's rewrite, and the second try of a researcher and of the checker after a reply
    that wasn't valid. The prompts are the team's own, filled with the longest texts they allow.
    """
    reply = cfg.answer_room
    earlier_reply = _earlier_reply(cfg)
    full = "of " * (MAX_QUESTION_CHARS // 3)     # text at the limit, one token for three characters

    def second_try(schema) -> int:               # llm/structured.py: the failed reply, what was wrong, the schema
        return earlier_reply + 400 + estimate_tokens([{"role": "user", "content": json.dumps(schema.model_json_schema())}])

    feedback = correction_feedback("", [full] * MAX_PROBLEMS, [e.eid for e in passages])
    names = [max((e.source for e in passages), key=len, default="")] * MAX_NAMED_DOCUMENTS
    return {
        "lead": estimate_tokens(r.build_standard_messages(question, passages, cfg.rules, feedback)) + earlier_reply + reply,
        "researcher": estimate_tokens(research_messages(full, names, passages, [full] * MAX_NOTES, full))
        + second_try(ResearchNotes) + reply,
        "checker": estimate_tokens(check_messages(question, "", passages, cited_only=False)) + earlier_reply
        + second_try(CheckReply) + reply,
    }


def check_window(cfg: EvalConfig, cases: list[Case], chunks: list[dict]) -> None:
    """Stop before the first question if the longest prompt might not fit the window.

    The agent's longest prompt is a second try at checking an answer: the passages, the answer and the
    failed reply. The team's are in team_prompts().
    """
    passages = densest_passages(cfg, chunks)
    question = max((c.question for c in cases), key=len, default="")
    needed = estimate_tokens(r.build_standard_messages(question, passages, cfg.rules)) + cfg.answer_room
    if "agentic" in cfg.modes:
        needed += 2 * _earlier_reply(cfg)
    if "team" in cfg.modes:
        needed = max(needed, *team_prompts(cfg, question, passages).values())
    if needed > cfg.num_ctx:
        raise ValueError(f"the longest prompt and its answer could need about {needed:,} tokens, more than the window of "
                         f"{cfg.num_ctx:,}. Use a larger --num-ctx, fewer --passages or a lower --answer-tokens")


def default_model_factory(cfg: EvalConfig) -> Callable[[int], ChatModel]:
    def make(repeat: int) -> ChatModel:
        kwargs = {"model": cfg.generator_model, "num_ctx": cfg.num_ctx, "timeout_s": cfg.call_timeout_s,
                  "options": dict(cfg.sampling or {}), "request": {}}
        if cfg.answer_tokens is not None:
            kwargs["options"]["num_predict"] = cfg.answer_tokens
        if cfg.think is not None:
            kwargs["request"]["think"] = cfg.think
        if cfg.fair:                             # an error instead of a prompt cut without a word
            kwargs["request"].update(truncate=False, shift=False)
        if cfg.temperature is not None:
            kwargs["temperature"] = cfg.temperature
        if cfg.base_seed is not None:
            kwargs["seed"] = cfg.base_seed + repeat
        return OllamaChatModel(**kwargs)
    return make


def _read_lines(path: Path) -> list[dict]:
    """The entries of a file that a run adds to. Cuts off a last line that a crash left half written."""
    if not path.exists():
        return []
    data = path.read_bytes()
    whole = data[:data.rfind(b"\n") + 1]
    if whole != data:
        os.truncate(path, len(whole))            # the saved answers before it are never written again
    return [json.loads(line) for line in whole.decode().split("\n") if line]


def _answer_key(rec: dict) -> tuple:
    return rec["mode"], rec["repeat"], rec["case_id"]


def _ask_something_neutral(cfg: EvalConfig, model: ChatModel, tokens: int = 0, timeout_s: Optional[float] = None) -> dict:
    """A prompt of about this many tokens that has nothing to do with the documents. Returns the entry of its call.

    Before the first answer, it loads the model, so that the first answer doesn't pay for that.
    """
    metered = MeteredModel(model, cfg.num_ctx)
    prompt = REREAD_QUESTION
    if tokens:                                   # its own first line, so that no server reuses an earlier reading
        one = [{"role": "user", "content": FILLER}]
        each = estimate_tokens([{"role": "user", "content": FILLER * 2}]) - estimate_tokens(one)
        prompt = f"Test {time.time_ns()}. {FILLER * max(0, (tokens - estimate_tokens(one)) // each)}\n\n{REREAD_QUESTION}"
    metered.complete([{"role": "user", "content": prompt}], timeout_s=timeout_s)
    return metered.calls[0]


def _server_works(cfg: EvalConfig, model: ChatModel, tokens: int) -> bool:
    """Whether the server answers a neutral prompt of this length within the normal time limit."""
    for attempt in range(TRIES):
        if attempt:
            time.sleep(PAUSE_S)
        try:
            _ask_something_neutral(cfg, model, tokens)
            return True
        except LLMError:
            pass
    return False


def _search_works(retriever, cfg: EvalConfig) -> bool:
    try:
        retriever.search(NEUTRAL_SEARCH, k=cfg.top_k)
    except Exception:
        return False
    return True


def _failed_tokens(calls: list[dict]) -> int:
    """The length of the longest prompt that failed. Without one, of the longest prompt."""
    return max((c["estimated_tokens"] for c in ([c for c in calls if c.get("error")] or calls)), default=0)


def _test_before_asking_again(earlier: list[dict], who: str, retriever, cfg: EvalConfig, model: ChatModel) -> None:
    """An answer that failed in an earlier start is only asked again when search and the server work without it.

    So a sick server stops the run here, and a question that breaks a healthy one can be told apart from
    it, also when the server is gone after every try.
    """
    if any(a.get("in_search") for a in earlier) and not _search_works(retriever, cfg):
        raise RunStopped(f"search doesn't work, also not for a neutral query. {who} was not asked again. Find the cause, then run "
                         "the same command again to continue.")
    if not _server_works(cfg, model, _failed_tokens([c for a in earlier for c in a["calls"]])):
        raise LLMUnavailableError(f"{who} was not asked again, because the model server doesn't answer a neutral prompt of the same "
                                  "length. Check the server or restart it, then run the same command again to continue.")


def _handle_timeout(rec: dict, earlier: list[dict], cfg: EvalConfig, model: ChatModel) -> None:
    """A timeout is a real result if the server still answers a neutral prompt of the same length, or did so
    just before the answer was asked again. Otherwise stop the run without saving it."""
    if not earlier and not _server_works(cfg, model, _failed_tokens(rec["calls"])):
        raise LLMUnavailableError(
            f"the model server took too long at {rec['case_id']} ({rec['mode']}), and it doesn't answer a neutral prompt of the same "
            "length either. That answer wasn't saved. Check the server or restart it, then run the same command again to "
            "continue. If the answer then takes too long again, it is saved as a timeout.")


def _handle_failure(rec: dict, failure: dict, earlier: list[dict], questions_before: int, accept: bool, retriever,
                    cfg: EvalConfig, model: ChatModel) -> None:
    """Stop the run, or mark the answer as failed if it can't be made.

    That takes two failures in two starts, of the same kind and with the same message, and a server or a
    search that still works right after. If it doesn't, or the message is another one, it takes three. Each
    time, _test_before_asking_again() has shown that everything worked without this answer.
    questions_before: how many different questions just before this one have answers that were saved this way.
    accept: save the answer even if there are too many of those.
    """
    ours = failure["error"] == "ProgramError"

    def kind(f: dict) -> tuple:                  # numbers in a message can be addresses or ports
        return (*(f.get(k) for k in ("error", "http_status", "type", "where")), re.sub(r"0x\w+|\d+", "#", f.get("server_said") or ""))

    def works() -> bool:
        return _search_works(retriever, cfg) if failure.get("in_search") else _server_works(cfg, model, _failed_tokens(rec["calls"]))

    why = (f"{failure['type']} in {failure['where']}" if ours else
           " ".join(filter(None, (failure["error"], str(failure.get("http_status") or ""), failure.get("server_said")))))
    who, stop = ("a fault in this program or its search", RunStopped) if ours else ("the model server failed", LLMUnavailableError)
    where = f"{who} at {rec['case_id']} ({rec['mode']}): {why}. That answer wasn't saved. "
    if len(earlier) < 2 and not (kind(failure) in map(kind, earlier) and works()):
        raise stop(where + "Run the same command again to continue. If it keeps failing although everything else works, it is saved "
                           "as an error.")
    if questions_before + 1 >= MAX_FAILED_IN_A_ROW and not accept:
        raise stop(where + f"{questions_before + 1} different questions in a row now have answers that keep failing, although the server "
                   "and search work otherwise. That is rarely chance, so look for the cause first. If it can't be removed, run the "
                   "same command with --accept-failures, and such answers are saved as errors.")
    if not ours:
        rec.update(server_failed=True, error=f"{failure['error']}: the server kept failing at this answer ({why})")


def _failed_questions_in_a_row(records: list[dict], current: tuple) -> int:
    """How many different questions just before the current one have an answer that was saved as a failure
    of the server or of this program. One bad question counts once, however many approaches it breaks."""
    failed: dict[tuple, bool] = {}
    for rec in records:
        if rec.get("status") != "does_not_fit":
            key = rec["repeat"], rec["case_id"]
            failed[key] = failed.get(key, False) or bool(rec.get("server_failed") or rec.get("program_error"))
    failed.pop(current, None)
    return len({case_id for _, case_id in takewhile(failed.get, reversed(failed))})


def _search_all(retriever, cases: list[Case], cfg: EvalConfig) -> dict[str, dict]:
    """What the shared retriever finds for each question. In a fair run, one question that breaks search doesn't
    stop the others, but a search that doesn't work at all does."""
    found = {}
    for c in cases:
        entry = {"case_id": c.id, "texts": [], "sources": []}
        try:
            docs = retriever.search(c.question, k=cfg.top_k)
            entry.update(texts=[d.page_content for d in docs], sources=[d.metadata["source"] for d in docs])
        except Exception as e:
            if not cfg.fair:
                raise
            if not _search_works(retriever, cfg):
                raise RunStopped(f"search doesn't work, also not for a neutral query ({type(e).__name__}). Find the cause, then run "
                                 "the same command again.") from e
            entry["error"] = type(e).__name__
        found[c.id] = entry
    return found


def run(
    cfg: EvalConfig,
    model_factory: Optional[Callable[[int], ChatModel]] = None,
    embeddings=None,
    cases: Optional[list[Case]] = None,
    progress: Callable[[str], None] = print,
    locked_file: Optional[str] = None,
    resume_reason: Optional[str] = None,
    accept_failures: bool = False,
) -> Path:
    """accept_failures: see _handle_failure()."""
    if (problem := config_problem(cfg)):
        raise ValueError(problem)
    locks = [Path(cfg.out_dir).resolve() / "run.lock"]
    if cfg.part == "locked":                     # these also share the list of locked runs
        locks.append(lock.RUNS_FILE.with_suffix(".lock"))
    with lock.only_one(*locks):
        return _run(cfg, model_factory, embeddings, cases, progress, locked_file, resume_reason, accept_failures)


def _run(cfg: EvalConfig, model_factory, embeddings, cases, progress, locked_file, resume_reason, accept_failures) -> Path:
    env = environment(cfg)
    locked = cfg.part == "locked"
    if locked:
        cases = lock.check(cfg, locked_file, env, resume_reason)
    corpus_dir = question_set(cfg.question_set).corpus_dir
    if cfg.question_set != "small" and (changed := manifest_problems(corpus_dir)):
        raise ValueError(f"the corpus differs from its manifest: {'; '.join(changed)}")
    selected = select_cases(cfg, cases)
    too_long = sum(not _searchable(c.question) for c in selected)
    if too_long:
        raise ValueError(f"{too_long} question(s) are too long for the agent's search tool, which takes 300 characters")

    run_dir = Path(cfg.out_dir).resolve()
    started = time.time()
    previous = json.loads((run_dir / "config.json").read_text()) if (run_dir / "config.json").exists() else {}
    settings = json.loads(json.dumps(asdict(cfg)))
    before = {**_ADDED_LATER, **previous["config"]} if previous else {}
    changed = [name for name, value in before.items()
               if name not in _MAY_CHANGE and settings.get(name) != value]
    if changed:
        raise ValueError(f"{run_dir} was started with other settings ({', '.join(changed)}). Use a new folder")

    make_model = model_factory or default_model_factory(cfg)
    index_dir = build_index(cfg, run_dir, embeddings)
    retriever = r.get_retriever(index_dir=index_dir, embed_model=cfg.embed_model, top_k=cfg.top_k,
                                reranking=cfg.reranking, embeddings=embeddings, candidate_pool=cfg.candidate_pool,
                                rerank_model=cfg.rerank_model, rerank_fallback=not cfg.fair,
                                device=cfg.search_device)
    if cfg.fair:
        check_window(cfg, selected, r.load_tfidf(index_dir)[2])
    documents: list[Document] = []
    everything_fits = None                       # decided question by question, except in a fair run
    if "everything" in cfg.modes:
        documents = load_documents(corpus_dir)
        if cfg.fair:
            longest = max((everything_tokens(cfg, c, documents) for c in selected), default=0)
            everything_fits = longest + cfg.answer_room <= cfg.num_ctx
        (run_dir / "documents.jsonl").write_text(
            "".join(json.dumps(e) + "\n" for e in _evidence_dicts(build_evidence(documents))))

    # Fixed-budget retrieval: the shared retriever's top-k for each question,
    # recorded once and used for every mode's retrieval metrics.
    found, found_path = _search_all(retriever, selected, cfg), run_dir / "fixed_retrieval.jsonl"
    first = {e["case_id"]: e for e in _read_lines(found_path)} if cfg.fair else {}     # stays as it was at the first start
    partial = found_path.with_suffix(".partial")
    partial.write_text("".join(json.dumps(entry) + "\n" for entry in {**found, **first}.values()))
    partial.replace(found_path)

    meta = {"config": asdict(cfg), "environment": env, "cases": [c.id for c in selected],
            "dataset_review_status": sorted({c.review_status for c in selected}),
            "app_time_limit_s": config.AGENT_TIME_BUDGET_S, "runtime": previous.get("runtime", [])}
    if cfg.rules:
        meta["instructions"] = asdict(cfg.rules)
    if "team" in cfg.modes:
        meta["team"] = {k: v for k, v in asdict(team_settings(cfg)).items() if k != "answer_rules"}
    if cfg.fair:
        meta["order"] = running_order(cfg, everything_fits is not False)
    if documents:
        meta["everything"] = {"documents": list(dict.fromkeys(d.metadata["source"] for d in documents)),
                              "pieces": len(documents), "documents_before_question": True}

    records_path, attempts_path = run_dir / "records.jsonl", run_dir / "failed_attempts.jsonl"
    saved = _read_lines(records_path)
    done = set(map(_answer_key, saved))
    kinds = [kind for rec in saved if (kind := failure_kind(rec))]
    attempts: dict[tuple, list[dict]] = {}
    for attempt in _read_lines(attempts_path):
        attempts.setdefault(_answer_key(attempt), []).append(attempt)
    todo = [job for job in schedule(cfg, selected, everything_fits is not False) if (job[2], job[0], job[1].id) not in done]

    changes = previous.get("search_changes", [])
    if (changed := [q for q in dict.fromkeys(job[1].id for job in todo) if q in first and first[q] != found[q]]):
        # The index is the same, so this is the search models' doing. The run goes on, and the report says so.
        now = {"at": lock.now(), "case_ids": changed}
        changes = [*changes, now]
        with open(run_dir / "fixed_retrieval_changes.jsonl", "a") as f:
            f.writelines(json.dumps({"at": now["at"], **found[q]}) + "\n" for q in changed)
    if changes:
        meta["search_changes"] = changes

    warm_up = _ask_something_neutral(cfg, make_model(1)) if cfg.fair and todo else None      # not an answer, so not in the records
    if locked:
        entry = lock.record_start(cfg, env, resume_reason, accept_failures)
        meta.update(starts=entry["starts"], locked={"sha256": entry["locked_sha256"]})
    elif cfg.fair:
        meta["starts"] = previous.get("starts", []) + ([lock.new_start(env, accept_failures=accept_failures)] if todo else [])
    lock.save_json(run_dir / "config.json", meta)

    model, model_repeat = None, None
    with open(records_path, "a") as out:
        for repeat, c, mode, position in todo:
            if repeat != model_repeat:
                model, model_repeat = make_model(repeat), repeat
            earlier = attempts.get((mode, repeat, c.id), [])
            if earlier:
                _test_before_asking_again(earlier, f"{c.id} ({mode})", retriever, cfg, model)
            rec = run_case(mode, c, repeat, retriever, model, cfg, documents, everything_fits)
            rec.update({"mode": mode, "repeat": repeat, "case_id": c.id, "category": c.category,
                        "seed": getattr(model, "seed", None), "position": position})
            if cfg.fair:
                failure = rec.get("program_error") or server_failure(rec["calls"])
                try:
                    if failure:
                        _handle_failure(rec, failure, earlier, _failed_questions_in_a_row(saved, (repeat, c.id)),
                                        accept_failures, retriever, cfg, model)
                    elif timed_out(rec["calls"]):
                        _handle_timeout(rec, earlier, cfg, model)
                except (LLMUnavailableError, RunStopped):
                    with open(attempts_path, "a") as f:
                        f.write(json.dumps({"mode": mode, "repeat": repeat, "case_id": c.id, "at": lock.now(),
                                            **(failure or {"error": "LLMTimeoutError"}), "calls": rec["calls"]}) + "\n")
                    raise
                if earlier:
                    rec["failed_attempts"] = [{k: v for k, v in a.items() if k not in ("mode", "repeat", "case_id")}
                                              for a in earlier]
            out.write(json.dumps(rec, default=str) + "\n")
            out.flush()
            saved.append(rec)
            if (kind := failure_kind(rec)):
                kinds.append(kind)
            late = kinds.count("timeout")
            progress(f"[{mode} r{repeat}] {c.id} {kind or rec.get('status', '')} {rec.get('latency_s', '')}s · "
                     f"{len(kinds) - late} errors, {late} timeouts so far")

    original_error = None
    if "original" in cfg.modes:
        try:
            run_original(cfg, run_dir, selected, progress)
        except subprocess.CalledProcessError as e:
            original_error = f"original-code subprocess failed with exit status {e.returncode}"
            progress(f"[original] {original_error}; other modes are unaffected")

    if locked:
        lock.record_finish(cfg, env)
    if original_error:
        meta.setdefault("mode_errors", []).append({"mode": "original", "error": original_error})
    meta["runtime"].append({
        "started": datetime.fromtimestamp(started, timezone.utc).isoformat(timespec="seconds"),
        "finished": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "seconds": round(time.time() - started, 1),
        **({"warm_up": warm_up} if warm_up else {}),
    })
    lock.save_json(run_dir / "config.json", meta)
    return run_dir


def run_original(cfg: EvalConfig, run_dir: Path, cases: list[Case], progress=print) -> None:
    """Run the pre-upgrade code in an isolated subprocess on the same corpus."""
    snapshot = (run_dir / f"original_{cfg.original_ref}").resolve()
    if not snapshot.exists():
        # Extract into a temporary directory and rename, so an interrupted
        # extraction never leaves a partial snapshot that looks complete.
        partial = snapshot.with_name(snapshot.name + ".partial")
        shutil.rmtree(partial, ignore_errors=True)
        partial.mkdir(parents=True)
        archive = subprocess.run(["git", "archive", cfg.original_ref], cwd=REPO, capture_output=True, check=True)
        subprocess.run(["tar", "-x", "-C", str(partial)], input=archive.stdout, check=True)
        partial.rename(snapshot)
    cmd = [sys.executable, "-I", str(EVALS / "original_snapshot.py"), "--snapshot", str(snapshot),
           "--corpus", str(question_set(cfg.question_set).corpus_dir), "--index-dir", str(run_dir / "original_index"),
           "--cases", json.dumps([{"id": c.id, "category": c.category, "question": c.question} for c in cases]),
           "--repeats", str(cfg.repeats), "--model", cfg.generator_model, "--top-k", str(cfg.top_k),
           "--out", str(run_dir / "records.jsonl")]
    progress(f"[original] running snapshot {cfg.original_ref} in a subprocess")
    subprocess.run(cmd, check=True)
