"""
evals/metrics.py — Deterministic evaluation metrics.

Four things are measured separately and never merged into one score:

  1. Citation ID validity   — cited IDs exist in the evidence actually provided.
  2. Citation relevance     — the cited passages are the ones that contain the
                              expected evidence.
  3. Factual correctness    — keyword proxy: expected facts present, no known
                              wrong facts asserted. A proxy, not semantic truth.
  4. Evidence faithfulness  — deterministic proxy: numbers in cited claims
                              appear in the cited evidence; share of claims cited.

Retrieval is reported three ways, all source-aware: a shared reference (the
corrected retriever's top-k for the question, identical for every mode); each
mode's own fixed budget (the first k passages it actually retrieved, in order);
and each mode's final evidence pool.
"""

from __future__ import annotations

import math
import re
import statistics
from collections import Counter, defaultdict
from typing import Iterable, NamedTuple

from answer_rules import ANSWER_LINE_WORDS, split_answer_line
from citations import CITE_RE, is_absence_statement, is_abstention, is_full_abstention
from evals.dataset import Case, normalize

# Scoring implementation versions (each reproduces the previous one's scores
# when its new inputs are absent):
#   1.1  optional expected facts; with labels 1.0 it reproduces 1.0 exactly.
#   1.2  abstention re-derived from the answer text with the clause-level
#        classifier (citations.is_full_abstention), and a comparison-consistency
#        check for cases whose labels (1.3+) state an explicit old -> new change.
#   2.0  for the large benchmark, whose answers end with an "Answer: ..." line. Only
#        that line is scored, for facts, contradictions, yes/no verdicts and refusals,
#        and every score has a reason. See score_answer_line.
SCORING_VERSION = "1.2"
SCORING_VERSIONS = ("1.1", "1.2", "2.0")


def default_scoring(question_set: str) -> str:
    """The small set keeps the scoring of its published results. Every other set asks for an answer line."""
    return SCORING_VERSION if question_set == "small" else "2.0"


NEGATION_CUE = re.compile(
    r"\b(not|no|never|cannot|can't|isn't|aren't|doesn't|don't|didn't|won't|wasn't|weren't|"
    r"incorrect|false|wrong|rather than|instead of|unlike|neither|nor|premise)\b",
    re.I,
)
_SENTENCE_RE = re.compile(r"(?<=[.!?])\s+|\n+")


def sentences(text: str) -> list[str]:
    return [s.strip() for s in _SENTENCE_RE.split(text or "") if s.strip()]


def _alt_pattern(alt: str) -> re.Pattern:
    """Left word boundary always; right boundary only after a digit ("2" must not match "2024",
    but "revo" should match "revocation")."""
    core = re.escape(normalize(alt))
    tail = r"(?!\d)" if re.search(r"\d$", alt) else ""
    return re.compile(rf"(?<![\w]){core}{tail}")


def keyword_group_matched(group: list[str], text: str) -> bool:
    norm = normalize(CITE_RE.sub(" ", text))
    return any(_alt_pattern(alt).search(norm) for alt in group)


def fact_covered(fact_keywords: list[list[str]], answer: str) -> bool:
    return all(keyword_group_matched(g, answer) for g in fact_keywords)


def forbidden_hits(patterns: Iterable[tuple[str, str]], answer: str) -> list[str]:
    """Statements of known-wrong facts asserted in the answer.

    Each pattern is applied per sentence; sentences with a negation or
    rejection cue are skipped, so rejecting a wrong value is not penalised.
    """
    hits = []
    for statement, pattern in patterns:
        rx = re.compile(pattern, re.I)
        for sentence in sentences(answer):
            clean = normalize(CITE_RE.sub(" ", sentence))
            if not NEGATION_CUE.search(clean) and rx.search(clean):
                hits.append(statement)
                break
    return hits


_NUMBER_WORDS = {w: str(i) for i, w in enumerate(
    "zero one two three four five six seven eight nine ten eleven twelve".split())}
_NUM = r"(\d+(?:\.\d+)?|" + "|".join(_NUMBER_WORDS) + r")"
_UNIT = r"(?:\s*(?:dollars?|cents?|hours?|days?|weeks?|percent|%)(?:\s+(?:per|a)\s+\w+)?)?"
_PAIR_RE = re.compile(rf"\bfrom\s+\$?{_NUM}(?:-hour)?{_UNIT}\s+to\s+\$?{_NUM}\b")
_PAIR_NEGATED_RE = re.compile(r"\b(not|never|rather than|instead of)\b[^.]{0,12}$")
_WRONG_DIRECTION = {
    "increase": re.compile(r"\b(decreas|reduc|lower|cut|drop|fell|shorten)\w*", re.I),
    "decrease": re.compile(r"\b(increas|rais|rose|rise|higher|extend|lengthen)\w*", re.I),
}


def _canon(token: str) -> str:
    t = _NUMBER_WORDS.get(token, token)
    return t[:-2] if t.endswith(".0") else t


def comparison_inconsistencies(spec, answer: str) -> list[str]:
    """Deterministic consistency check against an explicit old -> new change.

    Flags "from A to B" statements that pair the reference figures wrongly
    (old to a different value, a different value to new) or reverse them, and
    non-negated sentences that mention a reference figure with a verb of the
    opposite direction. A narrow check: passing it does not establish that the
    answer is semantically correct.
    """
    old, new = _canon(spec.old), _canon(spec.new)
    problems = []
    for sentence in sentences(answer):
        clean = normalize(CITE_RE.sub(" ", sentence))
        for match in _PAIR_RE.finditer(clean):
            if _PAIR_NEGATED_RE.search(clean[: match.start()]):
                continue
            a, b = _canon(match.group(1)), _canon(match.group(2))
            if (a, b) == (new, old):
                problems.append(f"reversed: from {a} to {b}")
            elif a == old and b != new:
                problems.append(f"wrong new value: from {a} to {b}")
            elif b == new and a != old and a not in (old, new):
                problems.append(f"wrong old value: from {a} to {b}")
        numbers = {_canon(t) for t in re.findall(rf"(?<![\w.]){_NUM}(?![\w])", CITE_RE.sub(" ", clean))}
        mentions = bool(numbers & {old, new})
        if mentions and not NEGATION_CUE.search(clean) and _WRONG_DIRECTION[spec.direction].search(clean):
            problems.append(f"opposite direction stated (expected {spec.direction})")
    return problems


def acknowledges_missing(answer: str) -> bool:
    return is_abstention(answer) or any(is_absence_statement(s) for s in sentences(answer))


Item = dict  # {"source": filename, "text": passage}


def _expected(case: Case) -> list[tuple[str, str]]:
    return [(e.source, e.quote) for f in case.expected_facts for e in f.evidence]


def evidence_present(expected: list[tuple[str, str]], items: list[Item]) -> list[bool]:
    """For each expected (source, quote): is it in some item from that same source?

    Matching the text alone would credit an identical sentence found in a
    different document; the source must match too.
    """
    norm = [(it.get("source"), normalize(it.get("text") or "")) for it in items]
    return [any(src == source and normalize(quote) in text for src, text in norm) for source, quote in expected]


def retrieval_metrics(case: Case, ranked: list[Item], k: int) -> dict:
    """Hit@k, Recall@k and MRR of the expected evidence within the first k ranked items."""
    expected = _expected(case)
    if not expected:
        return {"hit_at_k": None, "recall_at_k": None, "mrr": None}
    top = ranked[:k]
    found = evidence_present(expected, top)
    first = next((i + 1 for i, it in enumerate(top) if any(evidence_present(expected, [it]))), None)
    return {"hit_at_k": float(any(found)), "recall_at_k": sum(found) / len(found),
            "mrr": 1 / first if first else 0.0}


def pool_recall(case: Case, items: list[Item]) -> float | None:
    expected = _expected(case)
    if not expected:
        return None
    found = evidence_present(expected, items)
    return sum(found) / len(found)


def citation_relevance(case: Case, cited: list[Item]) -> dict:
    """Do the cited passages contain the expected evidence, from the expected source?

    Independent of citation ID validity.
    """
    expected = _expected(case)
    if not expected or not cited:
        return {"cited_precision": None if not cited else 0.0 if expected else None,
                "fact_evidence_cited": None if not expected else 0.0}
    relevant = [any(evidence_present(expected, [it])) for it in cited]
    facts_cited = [any(evidence_present([(e.source, e.quote) for e in f.evidence], cited)) for f in case.expected_facts]
    return {"cited_precision": sum(relevant) / len(relevant),
            "fact_evidence_cited": sum(facts_cited) / len(facts_cited)}


# ---------------------------------------------------------------------------
# Scoring 2.0: only the "Answer: ..." line counts
# ---------------------------------------------------------------------------

# Reasons that start with this count as wrong. If an answer has no other reason, a person should look at it.
UNCLEAR = "unclear"

_CLAUSE_RE = re.compile(
    r"(?<=[.!?])\s+|\n+|;|,?\s+(?=(?:but|however|although|though|while|whereas|because)\b)|,\s+(?=(?:and|so|or|which)\b)")
_CONTRAST_RE = re.compile(r"^(?:but|however|although|though|while|whereas)\b")
# A hedge counts when it is about the answer: "maybe", "it is unclear", "possibly 15 characters",
# but not "a password that is perhaps known" or "messages that are unclear to users".
_ABOUT = r"^(?:(?:yes|no|but|and|so|or|however|although|though|while|because)\b,?\s*)*"
_HEDGE_RE = re.compile(
    rf"{_ABOUT}(?:maybe|perhaps|possibly|unclear|unsure|uncertain|it depends|not (?:\w+ )?(?:sure|certain|clear))\b"
    rf"|{_ABOUT}(?:it|this|that|i|we|which|the [\w-]+(?: [\w-]+)?) (?:is|am|are|remains?) "
    r"(?:\w+ly )?(?:maybe|perhaps|possibly|unclear|unsure|uncertain|not (?:\w+ )?(?:sure|certain|clear))\b"
    r"|\b(?:maybe|perhaps|possibly) [$€£]?\d"
    rf"|{_ABOUT}(?:(?:it|i|we|one|this) )?can not (?:be )?(?:tell|say|determined?|confirm(?:ed)?)\b")

# Figures with a unit: "60 dollars", "$60", "15-day", "4%", "100 failed attempts". The unit is
# a measure, or any plural noun after the number.
_ONES = {**_NUMBER_WORDS, **{w: str(i) for i, w in enumerate(
    "thirteen fourteen fifteen sixteen seventeen eighteen nineteen".split(), start=13)}}
_TENS = {w: str(i * 10) for i, w in enumerate("twenty thirty forty fifty sixty seventy eighty ninety".split(), start=2)}
_WORDS = {**_ONES, **_TENS, **{f"{t}{sep}{o}": str(int(tv) + int(ov)) for t, tv in _TENS.items()
                               for o, ov in _ONES.items() if 0 < int(ov) < 10 for sep in "- "}}
_NUMBER_RE = re.compile(r"(?<![\w.])([$€£])?\s?(\d+(?:,\d{3})*(?:\.\d+)?|\.\d+|"
                        + "|".join(sorted(_WORDS, key=len, reverse=True)) + r")(?!\w)")
_MEASURES = "dollar euro pound cent percent second minute hour day night week month year mile".split()
_SHORT_UNITS = {"%": "percent", "per cent": "percent", "hr": "hour", "min": "minute", "sec": "second", "yr": "year"}
_NOT_A_UNIT = (r"(?:and|or|to|in|of|for|the|an?|is|are|was|were|has|does|as|at|by|on|from|with|if|per|when|this|its|"
               r"must|may|can|not|plus|versus|vs|thus|always|times|requires|needs|applies|allows|uses|says|sets|states)\b")
_UNIT_RE = re.compile(
    rf"\s?(%)|[ -]?(?:(?!{_NOT_A_UNIT})[a-z-]+ ){{0,2}}?"
    rf"(?:({'|'.join(_MEASURES)}|per cent|hr|min|sec|yr)s?(?!\w)|(?!{_NOT_A_UNIT})([a-z-]+[^\W\ds])s(?!\w))")
# "Section 6" and "level 2" are places, not figures.
_LABELLED_RE = re.compile(r"\b(?:sections?|chapters?|appendix|tables?|figures?|pages?|steps?|levels?|aal|ial|fal|versions?|parts?)\s+$")
_JOIN_RE = re.compile(r"\s*(?:to|or|and|-)\s*")          # "4 to 6 digits": the 4 has a unit too
_JOINED_RE = re.compile(r"\b(?:to|or|vs\.?|versus)\s+$")    # "8 characters to 15"

# Which way a limit points. "At least once every 12 hours" is an upper limit on the time.
_AT_LEAST = r"at least(?! once| every)|no (?:less|fewer|shorter|lower) than|not (?:less|fewer|shorter) than|[≥]|>=|minimum|min\."
_AT_MOST = r"at least (?:once|every)|at most|up to|(?:no|not) (?:more|longer|later|greater|higher) than|not exceed|[≤]|<=|maximum|max\."
_LIMIT_BEFORE_RE = re.compile(rf"(?:({_AT_LEAST})|({_AT_MOST}))(?=(?:\s+[\w'-]+){{0,4}}\s*$)")
_LIMIT_AFTER_RE = re.compile(r"^,?\s*\(?(?:(or (?:more|longer|higher|greater)|at (?:the )?(?:least|minimum)|(?:as a )?minimum)"
                             r"|(or (?:less|fewer|shorter|lower)|at (?:the )?(?:most|maximum)|(?:as a )?maximum|max\b))")
_CURRENCY = {"$": "dollar", "€": "euro", "£": "pound"}
_YEAR_RE = re.compile(r"\b(?:19|20)\d\d\b")
_SAME_RE = re.compile(r"\b(?:both|same|unchanged|did not change)\b")
_DENIED_RE = re.compile(r"\b(?:not|never|no longer|rather than|instead of)\s+(?:the |a |at |for )?$")
_OLD_RE = re.compile(
    r"\b(?:previous|previously|earlier(?! than)|former|formerly|superseded|originally|used to"
    r"|old(?:er)? (?:policy|rule|limit|rate|value|edition|version))\b|\bfrom\s*$")
_WAS_RE = re.compile(r"\b(?:was|were)\b")
_NOW_RE = re.compile(r"\b(?:now|currently|current|today)\b")

# Words that carry a yes/no verdict, as (says yes, says no). The question picks the pair.
_VERDICT_WORDS = [
    (r"agree[sd]?|same|identical|match(?:es)?|consistent|unchanged",
     r"disagree[sd]?|differ|differs|different|differences?|conflicts?|contradicts?|inconsistent"),
    (r"needs?|needed|requires?|required|must|mandatory|necessary|has to|have to", r"optional|unnecessary"),
    (r"allow(?:s|ed)?|permit(?:s|ted)?|can|(?<!\d )may(?! \d)|eligible", r"(?:forbidden|prohibited|banned|blocked|disallowed)(?! lists?\b)"),
]
_VERDICT_RES = [re.compile(rf"\b(?:({yes})|({no}))\b") for yes, no in _VERDICT_WORDS]
# "not required", "does not strictly need", "no written approval is needed", but not
# "passwords not on the list are allowed": there the "not" belongs to other words.
_NEGATED_RE = re.compile(
    r"\b(?:(?:not|never)(?:\s+(?:\w+ly|be|been|being|both|all|always|even|the|an?|any|to|have|considered|deemed|seen|as|is|are))*"
    r"|(?:no|neither|nor|without)(?:\s+(?!(?:and|or|but|if|that|which|who|when|where|with|unless)\b)[\w'-]+){0,4})\s*$")
_NEGATION_AFTER_RE = re.compile(r"^\s+(?:not|no)\b")
_YES_RE = re.compile(r"\byes\b")
_NO_RE = re.compile(r"\bno\b(?=\s*(?:[,.;:!]|$))|^no\b(?=\s+(?:because|since|it|they|the|you)\b)")
# "Yes, only the 2025 edition" or "the 2017 edition does not", when the reference says both do.
_ONE_EDITION_RE = re.compile(
    r"\bonly (?:in |under |for )?(?:the )?(?:(?:19|20)\d\d|newe[rs]t?|olde[rs]t?|latest|current|one)\b"
    r"|\b(?:19|20)\d\d(?: \w+){0,2} (?:do|does|did) not(?=\s*(?:[.,;]|$))")
# "Only stays above 250 dollars need approval" is about another case than the one asked.
_QUALIFIED_RE = re.compile(r"\b(?:above|over (?=[$€£\d])|exceed\w*|more than|unless|except|only|if|when|another|other)(?:\b|(?<= ))")

# "The documents don't say." Verbs like "cover" only count when the documents are
# the subject: "the company does not cover parking" is an answer, not a refusal.
_DOCS = r"(?:documents?|evidence|context|passages?|sources?|texts?|files?|standards?|editions?|guidelines?|guidance|publications?)"
# "The documents do not require it" and "require no approval" are answers. "Do not set a fee" and "give no fee" aren't.
_RULE_VERBS = (r"(?:require|allow|permit|need|recommend|apply|change|differ|agree|match|conflict|contradict|prohibit|ban|forbid|"
               r"limit|restrict|use|support|accept|treat|exempt|distinguish|let|ask|have to)s?")
_MISSING_RE = re.compile(
    r"\b(?:do|does|did) not (?:\w+ly )?(?:say|state|mention|specify|describe|explain|indicate|discuss|address|name|identify)\b"
    rf"|\b{_DOCS}\b.{{0,30}}\b(?:do|does|did) not (?:\w+ly )?(?!{_RULE_VERBS}\b)[a-z]+\b"
    rf"|\b{_DOCS}\b(?: (?!{_RULE_VERBS}\b)[\w-]+){{0,4}}? (?!{_RULE_VERBS}\b)(?!says?\b)[a-z]+ no (?!.*\b(?:is|are|may|must|can)\b)[a-z]"
    rf"|\bneither (?:of the )?(?:\w+ )?{_DOCS}\b (?!{_RULE_VERBS}\b)[a-z]+\b"
    rf"|\bno (?:(?!(?:is|are|may|must|can)\b)[\w-]+ ){{1,8}}in (?:the |these |any )?(?:\w+ )?{_DOCS}\b"
    r"|\bnot (?:\w+ ){0,2}?(?:stated|mentioned|specified|described|documented|explained|addressed|found|known|discussed|named|identified|applicable)\b"
    rf"|\bnot (?:\w+ ){{0,3}}?(?:in|by) (?:the |these |any )?(?:\w+ )?{_DOCS}\b"
    r"|\bnot (?:given|provided|included|listed)[.,]?$"
    r"|\bno (?:\w+ )?(?:information|mention|details?|answer|record|evidence)\b"
    r"|\bno (?:\w+ ){1,4}?(?:(?:is|are) )?(?:stated|mentioned|specified|given|described|listed|named)\b|\bnothing (?:about|on)\b"
    r"|\bnot (?:have )?(?:enough|any|sufficient|that|the) (?:\w+ )?(?:information|details?)\b"
    r"|\b(?:insufficient information|unknown|unspecified|unstated)\b"
    r"|\bcan not (?:be )?(?:determined?|answer(?:ed)?|tell|say|find|found|confirm(?:ed)?)\b")
# Beside a refusal, advice and what the documents do cover are not an answer.
_COVERS_RE = re.compile(
    rf"\b(?:{_DOCS}|polic(?:y|ies)|handbook|faq|they|it)\b (?:\w+ )?(?:mentions?|covers?|describes?|discuss(?:es)?|refers?|lists?|contains?)\b"
    r"|\b(?:please|ask|contact|check|consult|sorry)\b")
_DOCS_SAY_RE = re.compile(
    rf"^(?:(?:and|but|however|although|though|while|instead),? )?(?:the |these |those |both )*(?:(?:[\w-]+ )?(?:{_DOCS}|they)\b (?:\w+ )?|it only )"
    r"(?:says?|states?|requires?|recommends?|asks?|notes?|explains?|sets?|mentions?|covers?|describes?|discuss(?:es)?|refers?|lists?|contains?)\b")
# Words that can be the answer without a figure or a name.
_VALUE_RE = re.compile(
    r"\b(?:yes|no|not|never|none|nothing|free|zero|unlimited|once|twice|every|each|daily|weekly|monthly|quarterly|yearly|annual(?:ly)?|"
    r"immediately|permanent(?:ly)?|forever|half|double|usually|typically|normally|generally|often|probably|likely|presumably|assume[sd]?|about|around)\b")
_OPEN_QUESTION_RE = re.compile(r"\b(?:how|what|which|who|whom|whose|when|where|why)\b")

# "Not 45 dollars" and "does not require a change" deny what follows, up to the end of the clause.
# "No less than 8" and "No, because ..." don't.
_CLAUSE_END_RE = re.compile(r"([,;:.](?!\d)|\s-\s|\b(?:but|(?<!not )because|since|so|however|although|though|while|whereas|which"
                            r"|(?<!that )(?<!because )(?:it|they))\b)")
_DENIAL_RE = re.compile(
    r"(?:\b(?:not|no|never|without|neither|nor|unlike|rather than|instead of|cannot)\b|n't\b)"
    r"(?!\s+(?:be )?(?:less|more|fewer|shorter|longer|lower|higher|greater|later|earlier|exceed|only|just|until|before|unless)\b).*")
_CALLED_WRONG_RE = re.compile(
    r"\b(?:is|are|was|be) (?:false|wrong|incorrect|untrue|a myth|not (?:true|correct|right|the case))\b"
    r"|\b(?:false|wrong|incorrect) (?:that|to say)\b|\bpremise\b")
_OWN_DENIAL_RE = re.compile(r"\b(?:not|no|never|without|neither|nor|none|cannot)\b|n't")


def answer_line(answer: str) -> tuple[str, bool, bool]:
    """(text to score, line missing, line too long). Without a line, the whole answer is scored."""
    rest, line = split_answer_line(answer)
    if line is None:
        return rest, True, False
    first_words = re.match(rf"(?:\S+\s+){{0,{ANSWER_LINE_WORDS - 1}}}\S+", line)[0]
    return first_words, False, len(line.split()) > ANSWER_LINE_WORDS


def _clauses(text: str) -> list[str]:
    """Lower-case clauses with contractions written out ("can't" -> "can not")."""
    parts = _CLAUSE_RE.split("\n".join(normalize(x) for x in text.splitlines()))
    return [re.sub(r"\bcan(?:'t|not)\b", "can not", p).replace("n't", " not").strip() for p in parts if p and p.strip()]


class Figure(NamedTuple):
    number: str
    unit: str
    set_aside: bool     # denied, or given as another edition's
    limit: str          # "at least", "at most" or ""

    @property
    def key(self) -> tuple[str, str]:
        return self.number, self.unit

    @property
    def measured(self) -> bool:
        return self.unit in _MEASURES


def _fact_text(case: Case) -> str:
    return "\n".join(x for f in case.expected_facts for x in (f.statement, *(k for g in f.keywords for k in g)))


def _other_edition(case: Case, line: str):
    """A test for years that belong to another edition than the one asked about."""
    asked = set(_YEAR_RE.findall(case.question))
    known = (asked if len(asked) == 1 else set(_YEAR_RE.findall(f"{_fact_text(case)} {case.reference_answer}"))
             or set(_YEAR_RE.findall(line)))
    current = max(known, default="")
    if len(asked) != 1 and getattr(case, "verdict", None) != "no" and _SAME_RE.search(case.reference_answer.lower()):
        return lambda _: False       # the editions agree, so naming one of them sets nothing aside
    return lambda text: bool(years := _YEAR_RE.findall(text)) and current not in years


def _with_units(clause: str, last_unit: str | None) -> list[tuple[re.Match, str]]:
    """The numbers of a clause that have a unit, their own or a neighbour's."""
    found = [m for m in _NUMBER_RE.finditer(clause) if not _LABELLED_RE.search(clause[max(0, m.start() - 20):m.start()])]
    units = []
    for m in found:
        unit = _UNIT_RE.match(clause, m.end())
        name = _CURRENCY.get(m[1]) or (unit and (unit[1] or unit[2] or unit[3]))
        units.append(None if _YEAR_RE.fullmatch(m[2]) and name not in _MEASURES else _SHORT_UNITS.get(name, name))
    for i in reversed(range(len(found) - 1)):
        if not units[i] and not _YEAR_RE.fullmatch(found[i][2]) and _JOIN_RE.fullmatch(clause[found[i].end():found[i + 1].start()]):
            units[i] = units[i + 1]
    out = []
    for m, unit in zip(found, units, strict=True):
        if not unit and not _YEAR_RE.fullmatch(m[2]) and _JOINED_RE.search(clause[max(0, m.start() - 20):m.start()]):
            unit = last_unit
        if unit:
            out.append((m, unit))
            last_unit = unit
    return out


def _limit(before: str, after: str) -> str:
    match = _LIMIT_AFTER_RE.search(_UNIT_RE.sub("", after, count=1) if _UNIT_RE.match(after) else after) or next(iter(reversed(list(_LIMIT_BEFORE_RE.finditer(before)))), None)
    return "" if not match else "at least" if match[1] else "at most"


def _figures(text: str, other_edition=lambda _: False) -> list[Figure]:
    figures, has_now = [], bool(_NOW_RE.search(text.lower()))
    for clause in _clauses(text):
        found = _with_units(clause, figures[-1].unit if figures else None)
        start = 0
        for i, (match, unit) in enumerate(found):
            before = clause[start:match.start()]
            rest = clause[match.end():found[i + 1][0].start() if i + 1 < len(found) else None]
            # "8 characters (2017)": a year right after a figure belongs to it, and not to the next one.
            near = re.match(r"([^,():]*?)(?: and (?!(?:(?:in|under|the) )*\d{4}\b)|(\([^()]*\))|[,():]|$)", rest)
            year_after = f"{near[1]} {near[2] or ''}"
            start = match.end() + (near.end() if _YEAR_RE.search(year_after) else 0)
            aside = (_DENIED_RE.search(before) or _OLD_RE.search(before) or _OLD_RE.search(re.sub(r"\bfrom\s*$", "", near[1]))
                     or (has_now and _WAS_RE.search(before))
                     or other_edition(year_after if _YEAR_RE.search(year_after) else before))
            number = _WORDS.get(match[2]) or format(float(match[2].replace(",", "")), "g")
            figures.append(Figure(number, unit, bool(aside), _limit(before, rest)))
    return figures


def figure_problems(case: Case, line: str) -> list[str]:
    """Figures that contradict the reference, unless the line denies them or gives them as another edition's.

    A figure contradicts it when it has the unit of a reference figure but another
    number ("45 dollars" against "60 dollars"), or its number with another measure
    ("60 euros"). On a partly answerable question any new amount counts. So does a
    limit that points the other way, or two editions with their figures swapped.
    """
    other_edition = _other_edition(case, line)
    facts = _figures(_fact_text(case), other_edition)
    reference = facts + _figures(case.reference_answer, other_edition)
    expected = {f.key for f in facts} | {f.key for f in reference + _figures(case.question, other_edition) if not f.set_aside}
    numbers, units = {n for n, u in expected if u in _MEASURES}, {u for _, u in expected}
    found = _figures(line, other_edition)
    current = [f for f in found if not f.set_aside]
    problems = [f"{UNCLEAR}: also says {' '.join(f.key)}" for f in current if f.key not in expected
                and (f.unit in units or (f.measured and (case.answerable == "partial" or f.number in numbers)))]
    # The answer may be an old figure: then giving it as the old one is right.
    fact_keys, old = {f.key for f in facts}, {f.key for f in reference if f.set_aside}
    if not fact_keys & {f.key for f in current}:
        problems += [f"denied_value: {' '.join(f.key)}" for f in found if f.set_aside and f.key in fact_keys - old]

    new = {f.key for f in reference if not f.set_aside} - old
    if old & {f.key for f in current} and new & {f.key for f in found if f.set_aside} - {f.key for f in current}:
        problems.append("swapped_editions")

    asked = "at least" if re.search(r"\b(?:minimum|shortest)\b", case.question.lower()) else (
        "at most" if re.search(r"\b(?:maximum|longest)\b", case.question.lower()) else "")
    for f in found:
        same = [x for x in reference if x.number == f.number and (x.unit == f.unit or not (x.measured or f.measured))]
        right = {x.limit for x in same if x.limit} or ({asked} if same else set())
        if f.limit and right in ({"at least"}, {"at most"}) and f.limit not in right:
            problems.append(f"{UNCLEAR}: {f.limit} {' '.join(f.key)}")
    return problems


def _states_fact(fact, line: str) -> bool:
    """fact_covered, but a bare number in "section 6" or "level 6" doesn't count, unless the fact is about that place."""
    line = re.sub(r"\s+", " ", line)
    named = normalize(fact.statement)
    without = _NUMBER_RE.sub(
        lambda m: " " if (label := _LABELLED_RE.search(line[max(0, m.start() - 20):m.start()].lower())) and f"{label[0]}{m[0].strip()}".lower() not in named
        else m[0], line)
    return all(keyword_group_matched([k for k in g if not _NUMBER_RE.fullmatch(normalize(k))], line)
               or keyword_group_matched([k for k in g if _NUMBER_RE.fullmatch(normalize(k))], without) for g in fact.keywords)


def line_verdict(case: Case, line: str) -> str:
    """ "yes", "no", or a reason that starts with "unclear".

    "Yes" or "no" counts when it is said outright. Otherwise the question's own
    word decides ("they agree", "is not required"). Two directions are unclear.
    """
    question = _clauses(case.question)
    first = [(m.start(), rx) for rx in _VERDICT_RES if (m := rx.search(" ".join(question)))]
    word_re = min(first, key=lambda x: x[0])[1] if first else None

    asked_about = {w[:4] for w in re.findall(r"[a-z]{4,}", " ".join(question))}

    def says(clause: str, detail: bool = False) -> set[bool]:
        out = set()
        for match in word_re.finditer(clause) if word_re else ():
            # After an outright yes or no, "must not be used alone" or "can see" is a detail, not a
            # second verdict. "May" is one too, unless it is about what was asked.
            if detail and (match[0] in ("must", "can") or (match[0] == "may" and not asked_about & {
                    w[:4] for w in clause[match.end():].split()[:3]})):
                continue
            negated = bool(_NEGATED_RE.search(clause[:match.start()])) ^ bool(_NEGATION_AFTER_RE.search(clause[match.end():]))
            out.add(bool(match[1]) ^ negated)
        return out

    asked = {False} == {v for clause in question for v in says(clause)}      # "Are the rules different?"
    clauses, other_edition = _clauses(line), _other_edition(case, line)
    outright = {v for c in clauses for v, rx in ((True, _YES_RE), (False, _NO_RE)) if rx.search(c)}
    detail = bool(outright)
    plain, qualified, conceded = set(), set(), set()
    for i, clause in enumerate(clauses):
        if other_edition(clause) or _QUALIFIED_RE.search(clause):
            qualified |= says(clause, detail)
        elif i + 1 < len(clauses) and _CONTRAST_RE.search(clauses[i + 1]):
            conceded |= says(clause, detail)
        else:
            plain |= says(clause, detail)
    if outright:
        if len(outright) == 2 or {v ^ asked for v in plain} - outright:
            return f"{UNCLEAR}: says both yes and no"
        verdict = outright
    else:
        verdict = {v ^ asked for v in (plain | conceded or qualified)}
        if len(verdict) != 1:
            return f"{UNCLEAR}: says both yes and no" if verdict else f"{UNCLEAR}: no yes or no"
    if (verdict == {True} and re.search(r"\bboth\b", f"{case.question} {case.reference_answer}".lower())
            and any(_ONE_EDITION_RE.search(c) for c in clauses)):
        return f"{UNCLEAR}: only one edition"
    return "yes" if verdict == {True} else "no"


def known_wrong(case: Case, line: str) -> list[str]:
    """Like forbidden_hits, but a "not" only excuses the words it denies.

    "No, because <wrong reason>" and "the false match rate is <wrong>" are hits; "not
    <wrong>" isn't. A wrong statement may have a "not" of its own.
    """
    hits = []
    for fact in case.forbidden_facts:
        own_denial = _OWN_DENIAL_RE.search(re.sub(r"\(\?!.*?\)|\\[a-zA-Z]", " ", fact.pattern))
        for sentence in (s for x in line.splitlines() for s in sentences(normalize(x))):
            asserted = "".join("" if _CALLED_WRONG_RE.search(part) else _DENIAL_RE.sub("", part)
                               for part in _CLAUSE_END_RE.split(sentence))
            match = re.search(fact.pattern, sentence, re.I)
            if match and (re.search(fact.pattern, asserted, re.I) or (own_denial and _OWN_DENIAL_RE.search(match[0]))):
                hits.append(fact.statement)
                break
    return hits


def _names(line: str) -> set[str]:
    """Words with a capital inside a sentence, which may be the name of the answer."""
    return {w.lower() for w in re.findall(r"(?<=[a-z,;:] )[A-Z][\w-]*", line)}


def _harmless(case: Case, clause: str, names: set[str]) -> bool:
    """Can this stand beside a refusal without being an answer?

    Yes for advice, for what the documents do cover, and for what they say or the
    question already said, if it has no new figure, name or word that could be the answer.
    """
    known = {f.key for f in _figures(case.question)}
    if _COVERS_RE.search(clause) and not (_names_gap(case, clause) and any(f.key not in known for f in _figures(clause))):
        return True
    question = normalize(case.question)
    if (_VALUE_RE.search(clause) or names & set(re.findall(r"[\w-]+", clause)) - set(re.findall(r"[\w-]+", question))
            or {m[2] for m in _NUMBER_RE.finditer(clause)} - {m[2] for m in _NUMBER_RE.finditer(question)}):
        return False
    if not _OPEN_QUESTION_RE.search(question):        # a yes/no question can be answered in its own words
        return bool(_DOCS_SAY_RE.search(clause)) and not any(rx.search(clause) and rx.search(question) for rx in _VERDICT_RES)
    stems = {w[:4] for w in re.findall(r"[a-z]{4,}", clause)}
    return bool(_DOCS_SAY_RE.search(clause)) or stems <= {w[:4] for w in re.findall(r"[a-z]{4,}", question)} | {"must", "shou", "shal"}


def refusal(case: Case, line: str) -> tuple[bool, str | None]:
    """(says the information is missing, why the first other thing it says is a problem)."""
    missing, problem, known, names = False, None, {f.key for f in _figures(case.question)}, _names(line)
    for clause in _clauses(line):
        says_missing = bool(_MISSING_RE.search(clause))
        figures = [f for f in _figures(clause) if f.key not in known and (f.measured or not says_missing)]
        if not problem and not _harmless(case, clause, names) and (
                figures or _YES_RE.search(clause) or (not says_missing and len(clause.split()) >= 4)):
            # After a clear refusal it may be a true remark or an invented answer. A person decides.
            problem = f"{UNCLEAR}: refuses, then says {clause}" if missing else f"invented: {clause}"
        missing = missing or says_missing
    return missing, problem


def _names_gap(case: Case, line: str) -> bool:
    def stems(text: str) -> set[str]:
        return {w[:5] for w in re.findall(r"[a-z]{4,}", normalize(text))}

    facts = stems(" ".join(f.statement for f in case.expected_facts))
    return bool((stems(" ".join(case.missing_information)) - facts) & stems(line))


def score_answer_line(case: Case, answer: str) -> dict:
    """Scoring 2.0 for one answer: right only if nothing is wrong, and `score_reason` lists what is."""
    line, line_missing, too_long = answer_line(answer)
    coverage = [_states_fact(f, line) for f in case.expected_facts]
    wrong = known_wrong(case, line)
    inconsistent = comparison_inconsistencies(case.comparison, line) if case.comparison is not None else []
    says_missing, problem = refusal(case, line)
    declined = says_missing and not problem

    reasons = [f"known_wrong: {w}" for w in wrong] + [f"comparison: {p}" for p in inconsistent]
    if case.answerable == "no":
        reasons += [] if says_missing else ["no_refusal"]
        reasons += [problem] if problem else []
    elif declined and not any(coverage):
        reasons.append("declined")
    else:
        reasons += [f"missing_fact: {f.id}" for f, ok in zip(case.expected_facts, coverage, strict=True)
                    if f.required and not ok]
        reasons += figure_problems(case, line)
        if case.answerable == "partial":
            reasons += [] if says_missing and _names_gap(case, line) else ["gap_not_named"]
        elif any(_HEDGE_RE.search(c) for c in _clauses(re.sub(r'["“][^"”]*["”]', "", line))):
            reasons.append(f"{UNCLEAR}: hedged")
        expected = getattr(case, "verdict", None)
        verdict = line_verdict(case, line) if expected else expected
        if verdict != expected:
            reasons.append(verdict if verdict.startswith(UNCLEAR) else f"opposite_verdict: {verdict}")
    return {"correct": not reasons, "coverage": coverage, "forbidden": wrong, "inconsistent": inconsistent,
            "declined": declined, "score_reason": "; ".join(reasons) or "right", "scored_text": line,
            "answer_line_missing": line_missing, "answer_line_too_long": too_long,
            "score_unclear": bool(reasons) and all(r.startswith(UNCLEAR) for r in reasons)}


def score_record(case: Case, record: dict, shared_ranked: list[Item], k: int,
                 scoring: str = SCORING_VERSION) -> dict:
    """All deterministic metrics for one answer.

    shared_ranked: the corrected retriever's top-k for the question (the same
    reference for every mode). Mode-specific retrieval is measured on the
    record's own evidence, in the order it was retrieved.
    """
    answer = record.get("answer") or ""
    evidence = record.get("evidence") or []
    items = [{"source": e.get("source"), "text": e.get("text") or ""} for e in evidence]
    cited_ids = set(record.get("cited_ids") or [])
    cited = [{"source": e.get("source"), "text": e.get("text") or ""} for e in evidence if e.get("eid") in cited_ids]
    line = score_answer_line(case, answer) if scoring == "2.0" else None
    if scoring == "1.1":
        abstained = bool(record.get("abstained"))
    else:
        abstained = is_full_abstention(answer, cited=bool(record.get("cited_ids")))

    coverage = [fact_covered(f.keywords, answer) for f in case.expected_facts]
    required_ok = all(cov for cov, f in zip(coverage, case.expected_facts, strict=True) if f.required)
    wrong = forbidden_hits([(f.statement, f.pattern) for f in case.forbidden_facts], answer)
    inconsistent = (comparison_inconsistencies(case.comparison, answer)
                    if scoring != "1.1" and case.comparison is not None else [])
    if record.get("error"):
        correct = False
    elif case.answerable == "yes":
        correct = required_ok and not wrong and not inconsistent and not abstained
    elif case.answerable == "partial":
        correct = required_ok and acknowledges_missing(answer) and not wrong and not inconsistent
    else:
        correct = (abstained or acknowledges_missing(answer)) and not wrong
    if line is not None:
        coverage, wrong, inconsistent, abstained = (line.pop(k) for k in ("coverage", "forbidden", "inconsistent", "declined"))
        correct = line.pop("correct") and not record.get("error")
        if record.get("error"):
            line.update(score_reason="error", answer_line_missing=None, answer_line_too_long=None, score_unclear=False)

    report = record.get("citations") or {}
    out = {
        "keyword_correct": correct,
        "facts_covered": sum(coverage), "facts_total": len(coverage),
        "forbidden_hits": wrong,
        "comparison_inconsistencies": inconsistent,
        "abstained": abstained,
        "correct_abstention": abstained if case.answerable == "no" else None,
        "false_abstention": abstained if case.answerable == "yes" else None,
        # 1. citation ID validity
        "citation_ids_valid": report.get("ok"),
        "invalid_citation_ids": len(report.get("invalid_ids", [])) if report else None,
        "non_evidence_citations": len(report.get("non_evidence_citations", [])) if report else None,
        "citation_coverage": report.get("citation_coverage"),
        # 4. faithfulness proxies
        "numeric_mismatches": record.get("numeric_mismatches"),
        # retrieval: shared corrected-retriever reference (same for every mode) ...
        **{f"shared_{k_}": v for k_, v in retrieval_metrics(case, shared_ranked, k).items()},
        # ... and this mode's own evidence: first k passages, then the final pool
        **{f"mode_{k_}": v for k_, v in retrieval_metrics(case, items, k).items()},
        "pool_recall": pool_recall(case, items),
        "pool_size": len(items),
        # 2. citation relevance (source-aware); not applicable to answers without evidence-ID citations
        **(citation_relevance(case, cited) if record.get("citations") is not None
           else {"cited_precision": None, "fact_evidence_cited": None}),
        **(line or {}),
    }
    return out


# ---------------------------------------------------------------------------
# Aggregation
# ---------------------------------------------------------------------------

def _mean(values) -> float | None:
    vals = [float(v) for v in values if v is not None]
    return round(sum(vals) / len(vals), 4) if vals else None


def percentile(values: list[float], p: float) -> float | None:
    """The usual median at 50 (an even count averages the middle two), nearest rank everywhere else."""
    if not values:
        return None
    if p == 50:
        return round(statistics.median(values), 3)
    s = sorted(values)
    return round(s[min(len(s) - 1, max(0, math.ceil(p / 100 * len(s)) - 1))], 3)


def aggregate(rows: list[dict]) -> dict:
    """Mean metrics over rows (one row = one case x mode x repeat, metrics merged with record fields)."""
    lat = [r["latency_s"] for r in rows if r.get("latency_s") is not None]
    keys = ["keyword_correct", "correct_abstention", "false_abstention", "citation_ids_valid", "citation_coverage",
            "shared_recall_at_k", "mode_hit_at_k", "mode_recall_at_k", "mode_mrr", "pool_recall", "pool_size",
            "cited_precision", "fact_evidence_cited", "llm_calls", "retrieval_calls", "prompt_tokens",
            "completion_tokens", "revision_count"]
    out = {k: _mean(r.get(k) for r in rows) for k in keys}
    out["forbidden_hit_rate"] = _mean(bool(r.get("forbidden_hits")) for r in rows)
    for key in ("answer_line_missing", "answer_line_too_long", "score_unclear"):
        if any(key in r for r in rows):       # scoring 2.0 only
            out[f"{key}_rate"] = _mean(r.get(key) for r in rows)
    out["errors"] = sum(1 for r in rows if r.get("error"))
    out["latency_p50_s"] = percentile(lat, 50)
    out["latency_p95_s"] = percentile(lat, 95)
    out["n"] = len(rows)
    return out


def repeat_spread(rows: list[dict], metric: str = "keyword_correct") -> dict:
    by_repeat = defaultdict(list)
    for r in rows:
        if r.get(metric) is not None:
            by_repeat[r["repeat"]].append(float(r[metric]))
    means = [sum(v) / len(v) for v in by_repeat.values() if v]
    return {"per_repeat": [round(m, 4) for m in means],
            "mean": round(statistics.mean(means), 4) if means else None,
            "stdev": round(statistics.stdev(means), 4) if len(means) > 1 else None}


def majority(values: list[bool]) -> bool:
    return sum(values) * 2 > len(values)


def paired_comparison(rows: list[dict], mode_a: str, mode_b: str, metric: str = "keyword_correct") -> dict:
    """Per-case wins/losses/ties using the majority outcome over repeats."""
    per = defaultdict(lambda: defaultdict(list))
    cats = {}
    for r in rows:
        if r["mode"] in (mode_a, mode_b) and r.get(metric) is not None:
            per[r["case_id"]][r["mode"]].append(bool(r[metric]))
            cats[r["case_id"]] = r["category"]
    result = {"wins": [], "losses": [], "ties_both_right": [], "ties_both_wrong": []}
    by_category = defaultdict(Counter)
    for cid, modes in per.items():
        if mode_a not in modes or mode_b not in modes:
            continue
        a, b = majority(modes[mode_a]), majority(modes[mode_b])
        key = "wins" if a and not b else "losses" if b and not a else "ties_both_right" if a else "ties_both_wrong"
        result[key].append(cid)
        by_category[cats[cid]][key] += 1
    n = len(result["wins"]) + len(result["losses"])
    # Exact two-sided sign test on discordant cases; reported for reference only.
    k = min(len(result["wins"]), len(result["losses"]))
    p = min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n) if n else None
    return {**{key: sorted(v) for key, v in result.items()},
            "discordant": n, "sign_test_p": round(p, 4) if p is not None else None,
            "by_category": {c: dict(v) for c, v in sorted(by_category.items())}}


def verifier_confusion(rows: list[dict], truth_key: str = "keyword_correct") -> dict:
    """Agent verification outcome vs. answer correctness (from `truth_key`).

    verified = grounding "verified"; flagged = unsupported / partially_verified;
    undecided = incomplete / not_verified; abstentions are excluded.
    """
    cells = Counter()
    for r in rows:
        if r.get("mode") != "agentic" or r.get(truth_key) is None or r.get("abstained"):
            continue
        g = (r.get("verification") or {}).get("grounding")
        pred = "verified" if g == "verified" else "flagged" if g in ("unsupported", "partially_verified") else "undecided"
        cells[(pred, "correct" if r[truth_key] else "incorrect")] += 1
    tp, fp = cells[("verified", "correct")], cells[("verified", "incorrect")]
    fn, tn = cells[("flagged", "correct")], cells[("flagged", "incorrect")]
    return {
        "verified_correct": tp, "verified_incorrect (false positive)": fp,
        "flagged_correct (false negative)": fn, "flagged_incorrect": tn,
        "undecided_correct": cells[("undecided", "correct")], "undecided_incorrect": cells[("undecided", "incorrect")],
        "precision_of_verified": round(tp / (tp + fp), 4) if tp + fp else None,
        "truth_source": truth_key,
    }
