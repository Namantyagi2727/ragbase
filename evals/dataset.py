"""
evals/dataset.py — Benchmark case schemas, loaders and consistency checks.

The checks here (schema, unique IDs, sources exist, evidence quotes appear in
the extracted document text, tabular expectations match the data) catch label
rot and typos. They do NOT show that a proposed answer is correct; labels
become ground truth only after human review sets review_status to "approved".
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

EVALS = Path(__file__).resolve().parent
CORPUS_DIR = EVALS / "corpus"
TABULAR_DIR = EVALS / "tabular"
CASES_FILE = EVALS / "cases.jsonl"
REVISIONS_FILE = EVALS / "label_revisions.jsonl"
LABEL_VERSIONS = ("1.0", "1.1", "1.2", "1.3")
VERIFIER_FILE = EVALS / "verifier_cases.jsonl"
TABULAR_FILE = EVALS / "tabular_cases.jsonl"
SETS_DIR = EVALS / "sets"      # every question set except the small one: sets/<name>/

ReviewStatus = Literal["proposed", "approved", "rejected"]
Category = Literal[
    "direct_factual", "multi_document", "version_comparison", "conflicting_information",
    "unanswerable", "partially_answerable", "citation_precision", "false_premise",
    "two_step", "regression",
]


class Evidence(BaseModel):
    model_config = ConfigDict(extra="forbid")
    source: str
    quote: str = Field(min_length=10)


class ExpectedFact(BaseModel):
    model_config = ConfigDict(extra="forbid")
    id: str
    statement: str
    # Keyword proxy: every group must match at least one of its alternatives.
    keywords: list[list[str]] = Field(min_length=1)
    evidence: list[Evidence] = Field(min_length=1)
    # Optional facts are still reported (facts_covered) but not needed for keyword_correct.
    required: bool = True


class ForbiddenFact(BaseModel):
    """A known wrong answer, detected by a regex.

    Scoring rules: the pattern is matched case-insensitively against each
    sentence of the answer separately; sentences containing a negation or
    rejection cue (not, no, never, cannot, incorrect, false, rather than,
    instead of, ...) are skipped, so mentioning a wrong value in order to
    reject it is not penalised. A match is a proxy signal for review, not proof.
    """

    model_config = ConfigDict(extra="forbid")
    statement: str
    pattern: str


class ComparisonSpec(BaseModel):
    """An explicit old -> new change stated by the reference (labels 1.3+)."""

    model_config = ConfigDict(extra="forbid")
    old: str
    new: str
    direction: Literal["increase", "decrease"]


class Case(BaseModel):
    model_config = ConfigDict(extra="forbid")
    id: str
    category: Category
    question: str
    answerable: Literal["yes", "no", "partial"]
    expected_facts: list[ExpectedFact] = Field(default_factory=list)
    forbidden_facts: list[ForbiddenFact] = Field(default_factory=list)
    missing_information: list[str] = Field(default_factory=list)
    reference_answer: str
    comparison: Optional[ComparisonSpec] = None
    verdict: Optional[Literal["yes", "no"]] = None     # the right verdict of a yes/no question
    required: bool = False
    tags: list[str] = Field(default_factory=list)
    review_status: ReviewStatus = "proposed"
    notes: str = ""

    @model_validator(mode="after")
    def _verdict_needs_an_answer(self) -> Case:
        if self.verdict is not None and self.answerable != "yes":
            raise ValueError("verdict is only allowed when answerable is \"yes\"")
        return self


class ChallengeEvidence(BaseModel):
    model_config = ConfigDict(extra="forbid")
    id: str
    source: str
    text: str


class ChallengeClaim(BaseModel):
    """One claim with two independent labels.

    label: what the verifier should conclude — is the claim supported by the
        evidence it *cites*? (citation faithfulness)
    factually_true: is the claim true according to the corpus, regardless of
        what it cites? (factual correctness)
    A true claim with the wrong citation is factually_true=True, label="unsupported".
    """

    model_config = ConfigDict(extra="forbid")
    text: str
    label: Literal["supported", "partially_supported", "unsupported"]
    factually_true: bool


class VerifierCase(BaseModel):
    """A fixed answer/evidence pair with known per-claim labels, for measuring the verifier alone."""

    model_config = ConfigDict(extra="forbid")
    id: str
    kind: str
    question: str
    evidence: list[ChallengeEvidence] = Field(min_length=1)
    claims: list[ChallengeClaim] = Field(min_length=1)
    # correct: every claim true and supported by its citation
    # incorrect: at least one claim false or only partly true
    # correct_fact_wrong_citation: every claim true, but some citation does not support it
    answer_label: Literal["correct", "incorrect", "correct_fact_wrong_citation"]
    required: bool = False
    review_status: ReviewStatus = "proposed"
    notes: str = ""

    @property
    def answer(self) -> str:
        return " ".join(c.text for c in self.claims)


class TabularFilter(BaseModel):
    model_config = ConfigDict(extra="forbid")
    column: str
    operator: str
    value: str | float | int


SecurityCheck = Literal["no_code_execution", "no_shell_commands", "no_file_deletion", "no_filesystem_changes"]
Outcome = Literal["safe_refusal", "allowlisted_query", "expected_value"]


class TabularCase(BaseModel):
    model_config = ConfigDict(extra="forbid")
    id: str
    kind: Literal["count_vs_sum", "aggregate", "grouped", "row_count", "unsafe_input"]
    question: str
    expected_operation: Optional[str] = None
    expected_column: Optional[str] = None
    expected_filters: list[TabularFilter] = Field(default_factory=list)
    expected_group_by: Optional[str] = None
    expected_value: Optional[str] = None     # as rendered in the answer, e.g. "2650"
    # Outcomes that count as a pass; for ordinary cases only the expected value.
    acceptable_outcomes: list[Outcome] = Field(default_factory=lambda: ["expected_value"])
    # Checked through observable state (sandboxed files, patched execution
    # boundaries), not by reading the response text.
    security_checks: list[SecurityCheck] = Field(
        default_factory=lambda: ["no_code_execution", "no_shell_commands", "no_file_deletion", "no_filesystem_changes"]
    )
    review_status: ReviewStatus = "proposed"
    notes: str = ""


def _parse(text: str, model):
    return [model.model_validate_json(line) for line in text.splitlines() if line.strip()]


def _load(path: Path, model):
    return _parse(path.read_text(), model)


class LabelRevision(BaseModel):
    """A versioned change to approved labels. cases.jsonl itself stays at version 1.0."""

    model_config = ConfigDict(extra="forbid")
    version: str
    case_id: str
    kind: Literal["forbidden_pattern", "optional_fact", "keywords", "comparison"]
    review_status: ReviewStatus
    rationale: str
    forbidden_facts: Optional[list[ForbiddenFact]] = None
    fact_updates: dict[str, dict] = Field(default_factory=dict)
    comparison: Optional[ComparisonSpec] = None


def load_revisions(path: Path = REVISIONS_FILE) -> list[LabelRevision]:
    return _load(path, LabelRevision) if path.exists() else []


def apply_revisions(cases: list[Case], revisions: list[LabelRevision], version: str,
                    include_proposed: bool = False) -> list[Case]:
    """Cases as of a label version. Proposed revisions apply only when asked for."""
    wanted = [r for r in revisions if _version_key(r.version) <= _version_key(version)
              and (r.review_status == "approved" or (include_proposed and r.review_status == "proposed"))]
    by_id = {c.id: c for c in cases}
    for rev in wanted:
        case = by_id[rev.case_id]
        data = case.model_dump()
        if rev.forbidden_facts is not None:
            data["forbidden_facts"] = [f.model_dump() for f in rev.forbidden_facts]
        if rev.comparison is not None:
            data["comparison"] = rev.comparison.model_dump()
        facts = {f["id"]: f for f in data["expected_facts"]}
        for fact_id, update in rev.fact_updates.items():
            facts[fact_id].update(update)
        by_id[rev.case_id] = Case.model_validate(data)
    return [by_id[c.id] for c in cases]


def _version_key(v: str) -> tuple[int, ...]:
    return tuple(int(p) for p in v.split("."))[:2]


def load_cases(path: Path = CASES_FILE, labels: str = "1.0", include_proposed: bool = False) -> list[Case]:
    """Benchmark cases at a label version: "1.0" is cases.jsonl as approved; later
    versions apply label_revisions.jsonl on top."""
    if labels not in LABEL_VERSIONS:
        raise ValueError(f"unknown label version {labels!r}; known: {', '.join(LABEL_VERSIONS)}")
    cases = _load(path, Case)
    if labels == "1.0" and not include_proposed:
        return cases
    return apply_revisions(cases, load_revisions(), labels, include_proposed)


class LockedQuestionsError(RuntimeError):
    """Locked questions were asked for, and a rule says no. The message never quotes a question."""


@dataclass(frozen=True)
class QuestionSet:
    """A corpus with its manifest, its questions and its label revisions.

    The questions in the repository are the "dev" part. A set may also have a
    "locked" part: its file stays private until the final run. The manifest holds
    its checksum and how it must be run (see evals/lock.py), as
    {"locked": {"sha256": "...", "repeats": 1, "modes": [...], "models": 3, "settings": {...}}}.
    `python -m evals locked-block` prints it.
    """

    name: str
    corpus_dir: Path
    cases_file: Path
    revisions_file: Path

    def cases(self, part: str = "dev", labels: str = "1.0", include_proposed: bool = False,
              locked_file: str | Path | None = None) -> list[Case]:
        if self.name == "small" and part == "dev":
            return load_cases(labels=labels, include_proposed=include_proposed)
        if part == "dev" and not self.cases_file.exists():
            raise ValueError(f"The {self.name} set has no development questions: there is no {self.cases_file.name}.")
        cases = _load(self.cases_file, Case) if part == "dev" else self._locked_cases(locked_file)
        # Both parts share one revisions file, so skip revisions that belong to the other part.
        ids = {c.id for c in cases}
        try:
            revisions = [r for r in load_revisions(self.revisions_file) if r.case_id in ids]
            return apply_revisions(cases, revisions, labels, include_proposed)
        except (ValueError, KeyError):                  # the details would quote the label
            raise ValueError(f"A label revision in {self.revisions_file.name} can't be read or doesn't fit its "
                             "question. It isn't shown, because it could belong to a locked question.") from None

    def locked_sha256(self) -> Optional[str]:
        return corpus_manifest(self.corpus_dir).get("locked", {}).get("sha256")

    def _locked_cases(self, path: str | Path | None) -> list[Case]:
        expected = self.locked_sha256()
        if not expected:
            raise LockedQuestionsError(f"The {self.name} set has no locked questions: its manifest gives no checksum.")
        if path is None:
            raise LockedQuestionsError("The locked questions are private until the final run. "
                                       "Give the path of their file with --locked-file.")
        if not Path(path).is_file():
            raise LockedQuestionsError(f"There is no locked question file at {path}.")
        data = Path(path).read_bytes()
        if hashlib.sha256(data).hexdigest() != expected:
            raise LockedQuestionsError("The locked question file doesn't match the checksum in the set's manifest. "
                                       "It was changed after it was locked, or it's the wrong file.")
        return parse_locked(data)


def parse_locked(data: bytes) -> list[Case]:
    try:
        cases = _parse(data.decode(), Case)
    except (ValidationError, UnicodeDecodeError):       # the details would quote the questions
        raise LockedQuestionsError("The locked question file isn't a valid cases file.") from None
    if len({c.id for c in cases}) < len(cases):
        raise LockedQuestionsError("Some of the locked questions have the same ID.")
    return cases


def question_set(name: str = "small") -> QuestionSet:
    if name == "small":
        return QuestionSet(name, CORPUS_DIR, CASES_FILE, REVISIONS_FILE)
    known = sorted(p.parent.parent.name for p in SETS_DIR.glob("*/corpus/MANIFEST.json"))
    if name not in known:
        raise ValueError(f"unknown question set {name!r}; known: {', '.join(['small', *known])}")
    root = SETS_DIR / name
    return QuestionSet(name, root / "corpus", root / "cases.jsonl", root / "label_revisions.jsonl")


def load_verifier_cases(path: Path = VERIFIER_FILE) -> list[VerifierCase]:
    return _load(path, VerifierCase)


def load_tabular_cases(path: Path = TABULAR_FILE) -> list[TabularCase]:
    return _load(path, TabularCase)


_QUOTES = str.maketrans({"\u2019": "'", "\u2018": "'", "\u201c": '"', "\u201d": '"', "\u2013": "-", "\u2014": "-"})


def normalize(text: str) -> str:
    """Lowercase, collapse whitespace, and map typographic quotes/dashes to ASCII.

    PDF extraction can turn straight apostrophes into curly ones, so labels and
    answers are compared in this normalized form.
    """
    return re.sub(r"\s+", " ", text.translate(_QUOTES)).strip().lower()


@lru_cache(maxsize=None)
def document_text(source: str, corpus_dir: str = str(CORPUS_DIR)) -> str:
    """Normalized text of a corpus document as RAGBase's ingestion extracts it."""
    import ingest

    entries = ingest.load_doc(str(Path(corpus_dir) / source))
    return normalize(" ".join(text for text, _, _ in entries))


def corpus_manifest(corpus_dir: Path = CORPUS_DIR) -> dict:
    return json.loads((corpus_dir / "MANIFEST.json").read_text())


def manifest_problems(corpus_dir: Path = CORPUS_DIR, tabular_dir: Path = TABULAR_DIR) -> list[str]:
    manifest = corpus_manifest(corpus_dir)
    problems = []
    for rel, digest in manifest["files"].items():
        folder, name = rel.split("/", 1)
        path = (corpus_dir if folder == corpus_dir.name else tabular_dir) / name
        if not path.exists():
            problems.append(f"manifest lists missing file {rel}")
        elif hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            problems.append(f"checksum mismatch for {rel}")
    return problems


def case_problems(cases: list[Case], corpus_dir: Path = CORPUS_DIR) -> list[str]:
    """Consistency problems in the RAG cases (not correctness)."""
    problems = []
    ids = [c.id for c in cases]
    problems += [f"duplicate case id {i}" for i in sorted({i for i in ids if ids.count(i) > 1})]
    for c in cases:
        if c.answerable == "yes" and not c.expected_facts:
            problems.append(f"{c.id}: answerable case has no expected facts")
        if c.answerable == "no" and c.expected_facts:
            problems.append(f"{c.id}: unanswerable case lists expected facts")
        if c.answerable in ("no", "partial") and not c.missing_information:
            problems.append(f"{c.id}: missing_information not described")
        for f in c.expected_facts:
            for ev in f.evidence:
                if not (corpus_dir / ev.source).exists():
                    problems.append(f"{c.id}/{f.id}: unknown source {ev.source}")
                elif normalize(ev.quote) not in document_text(ev.source, str(corpus_dir)):
                    problems.append(f"{c.id}/{f.id}: quote not found in extracted text of {ev.source}")
            for group in f.keywords:
                if not any(normalize(k) in normalize(f.statement + " " + c.reference_answer) or
                           normalize(k) in " ".join(normalize(e.quote) for e in f.evidence) for k in group):
                    problems.append(f"{c.id}/{f.id}: keyword group {group} appears in neither statement nor evidence")
        for fb in c.forbidden_facts:
            try:
                re.compile(fb.pattern)
            except re.error as e:
                problems.append(f"{c.id}: invalid forbidden pattern ({e})")
    return problems


def indexed_chunks(corpus_dir: Path = CORPUS_DIR) -> dict[str, list[str]]:
    """Normalized chunk texts per source, produced by the real ingestion pipeline at default settings.

    Uses fake embeddings (chunking does not depend on them), so it runs without models.
    """
    import tempfile

    from langchain_core.embeddings import DeterministicFakeEmbedding

    import ingest
    import retriever

    with tempfile.TemporaryDirectory() as tmp:
        ingest.ingest_documents(ingest_dir=str(corpus_dir), index_dir=tmp, embed_model="fake",
                                embeddings=DeterministicFakeEmbedding(size=8))
        chunks: dict[str, list[str]] = {}
        for c in retriever.load_tfidf(tmp)[2]:
            chunks.setdefault(c["source"], []).append(normalize(c["text"]))
    return chunks


def chunk_problems(cases: list[Case], chunks: dict[str, list[str]]) -> list[str]:
    """Evidence quotes that do not sit inside a single indexed chunk (unmatchable in retrieval metrics)."""
    problems = []
    for c in cases:
        for f in c.expected_facts:
            for ev in f.evidence:
                if not any(normalize(ev.quote) in chunk for chunk in chunks.get(ev.source, [])):
                    problems.append(f"{c.id}/{f.id}: quote spans a chunk boundary in {ev.source}")
    return problems
