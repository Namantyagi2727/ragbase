"""Deterministic parts of verification."""

import pytest

from agent.schemas import ClaimVerdict, VerifierOutput
from agent.verifier import assess, numbers_in, numeric_mismatches, revision_feedback
from citations import Evidence, split_claims, validate_citations

EV = [
    Evidence("1", "a", "p.txt", "txt", "The limit is .08 percent for adults and 1,200 dollars fines."),
    Evidence("2", "b", "q.txt", "txt", "Leave accrues at 1.5 days per month, 18 days a year."),
]


@pytest.mark.parametrize("text,expected", [
    (".08 percent", {"0.08"}),
    ("0.08 percent", {"0.08"}),
    ("1,200 dollars", {"1200"}),
    ("45% of claims", {"45"}),
    ("1.50 days", {"1.5"}),
    ("cited [12] only", set()),
])
def test_number_normalization(text, expected):
    assert numbers_in(text) == expected


def test_numbers_present_in_cited_evidence_pass():
    assert numeric_mismatches("The adult limit is 0.08 percent [1].", EV) == []


def test_number_from_uncited_evidence_is_a_mismatch():
    problems = numeric_mismatches("Leave accrues at 1.5 days per month [1].", EV)
    assert problems and "1.5" in problems[0]


def test_uncited_claims_are_not_numerically_checked():
    assert numeric_mismatches("The fine is 9,999 dollars for everyone here.", EV) == []


def test_a_sentence_after_a_trailing_citation_is_checked_against_its_own_evidence():
    # 0.08 is in passage 1, but the second sentence cites passage 2.
    problems = numeric_mismatches("The fine is 1,200 dollars. [1] The adult limit is 0.08 percent. [2]", EV)
    assert problems == ["The adult limit is 0.08 percent [2]. (not in cited evidence: 0.08)"]


def test_a_figure_that_opens_a_sentence_is_checked():
    assert numeric_mismatches("99 dollars is the highest fine [1].", EV) == [
        "99 dollars is the highest fine [1]. (not in cited evidence: 99)"]


def _assess(answer, verdicts=None, recommendation="accept", **kw):
    out = None if verdicts is None else VerifierOutput(
        verdicts=[ClaimVerdict(**v) for v in verdicts], recommendation=recommendation, **kw)
    return assess(answer, EV, validate_citations(answer, EV), out, claims=split_claims(answer))


def test_verdicts_citing_unknown_evidence_are_ignored_and_reported():
    v = _assess("The adult limit is 0.08 percent [1].",
                [{"claim_number": 1, "status": "supported", "evidence_ids": ["7"]}])
    assert v.grounding == "incomplete" and v.claims_verified == 0
    assert any("unknown evidence 7" in i for i in v.issues)


def test_partial_support_requests_revision():
    v = _assess("The adult limit is 0.08 percent [1].",
                [{"claim_number": 1, "status": "partially_supported", "evidence_ids": ["1"]}])
    assert v.grounding == "partially_verified" and v.decision == "revise"


def test_supported_but_incomplete_answer_with_followup_requests_revision():
    v = _assess("The adult limit is 0.08 percent [1].",
                [{"claim_number": 1, "status": "supported", "evidence_ids": ["1"]}],
                recommendation="insufficient_evidence", followup_query="limit for drivers under 21")
    assert v.grounding == "verified" and v.decision == "revise"
    assert v.followup_query == "limit for drivers under 21"


def test_two_sentences_with_trailing_citations_each_need_a_verdict():
    v = _assess("The adult limit is 0.08 percent. [1] Leave accrues at 1.5 days per month. [2]",
                [{"claim_number": 1, "status": "supported", "evidence_ids": ["1"]}])
    assert v.claims_checked == 2 and v.claims_verified == 1 and v.grounding == "incomplete"
    assert v.unverified_claims == ["Leave accrues at 1.5 days per month [2]."]


def test_verifier_schema_requires_claim_verdicts():
    import pydantic

    with pytest.raises(pydantic.ValidationError):
        VerifierOutput(verdicts=[], recommendation="accept")


def test_feedback_lists_concrete_problems():
    v = _assess("Leave accrues at 1.5 days per month [1].",
                [{"claim_number": 1, "status": "unsupported", "evidence_ids": ["1"]}])
    fb = revision_feedback(v)
    assert "not supported by the evidence: Leave accrues" in fb and "1.5" in fb


def test_numbers_in_the_cited_source_name_count_as_available():
    ev = [Evidence("1", "a", "policy_2023.txt", "txt", "Reports are due within 30 days.")]
    assert numeric_mismatches("Under the 2023 policy, reports are due within 30 days [1].", ev) == []


def test_verdict_evidence_ids_in_legacy_style_are_normalized():
    v = _assess("The adult limit is 0.08 percent [1].",
                [{"claim_number": 1, "status": "supported", "evidence_ids": ["E1"]}])
    assert v.grounding == "verified"


def test_verdict_schema_requires_evidence_ids():
    import pydantic

    with pytest.raises(pydantic.ValidationError):
        ClaimVerdict(claim_number=1, status="supported", evidence_ids=[])
