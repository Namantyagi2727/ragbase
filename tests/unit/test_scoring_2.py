"""Scoring 2.0: made-up answers, each with the verdict a sensible person would give.

The verdicts come from reading the answer, never from running the scorer. Where the
scorer disagrees, the answer is listed in DISAGREES and no rule is bent to fit it.
"""

import pytest

from evals import metrics as m
from evals.dataset import Case


def _case(cid, question, reference, answerable="yes", facts=(), verdict=None, **kw):
    case = Case(id=cid, category="direct_factual", question=question, answerable=answerable, reference_answer=reference,
                expected_facts=[{"id": f"f{i}", "statement": s, "keywords": k,
                                 "evidence": [{"source": "a.txt", "quote": "A quote of the passage."}]}
                                for i, (s, k) in enumerate(facts, start=1)], **kw)
    return case.model_copy(update={"verdict": verdict})


CASES = {c.id: c for c in [
    _case("AGREE", "Do the 2023 and 2024 travel policies agree on when itemised receipts are required?",
          "Yes. Both require itemised receipts for any single expense above 25 dollars.", verdict="yes",
          facts=[("Both require receipts above 25 dollars.", [["25"]])]),
    _case("NEED", "Under the policy currently in force, does a 230-dollar hotel night need approval before booking?",
          "No. The 2024 policy approves stays up to 250 dollars per night automatically.", verdict="no",
          facts=[("Stays up to 250 dollars per night are approved automatically.", [["250"]])]),
    _case("ALLOW", "Can employees in their probation period work remotely?",
          "Yes, up to two days per week with the manager's agreement.", verdict="yes",
          facts=[("Up to two days per week with the manager's agreement.", [["two days", "2 days"]])]),
    _case("MEAL", "What is the domestic daily meal allowance under the 2024 travel policy?",
          "Under the 2024 policy the domestic daily meal allowance is 60 dollars.",
          facts=[("The 2024 domestic daily meal allowance is 60 dollars.", [["60", "sixty"]])]),
    _case("DEADLINE", "How soon after a trip must an expense report be submitted?",
          "Within 15 days of the end of the trip.",
          facts=[("Expense reports are due within 15 days of the end of the trip.", [["15", "fifteen"]])]),
    _case("CHANGE", "How did the deadline for submitting expense reports change between 2023 and 2024?",
          "It was shortened from 30 days to 15 days after the end of the trip.",
          facts=[("2023: within 30 days.", [["30", "thirty"]]), ("2024: within 15 days.", [["15", "fifteen"]])],
          comparison={"old": "30", "new": "15", "direction": "decrease"}),
    _case("ALCOHOL", "How much alcohol can be claimed per day under the 2024 travel policy?",
          "None: alcohol is not reimbursable.",
          facts=[("Alcohol is not reimbursable.", [["not reimbursable", "non-reimbursable", "cannot be claimed", "no alcohol"]])],
          forbidden_facts=[{"statement": "States a reimbursable amount", "pattern": r"\b\d+ dollars"}]),
    _case("PARKING", "How much does the company reimburse for office parking?",
          "The documents do not contain this information.", "no", missing_information=["parking reimbursement"]),
    _case("PETS", "Can employees bring pets to the office?",
          "The documents do not contain this information.", "no", missing_information=["pet policy"]),
    _case("MATCH", "What is the retirement plan match, and what is its vesting schedule?",
          "The company matches up to 4 percent of base salary; the documents do not describe a vesting schedule.",
          "partial", missing_information=["vesting schedule"],
          facts=[("The match is up to 4 percent of base salary.", [["4 percent", "4%", "four percent"]])]),
    # added after the first version of the rules, to see how they do on answers they weren't written for
    _case("VPN", "Is a VPN required when employees use public wifi?", "Yes. A VPN must be used on any public network.",
          verdict="yes", facts=[("A VPN must be used on public networks.", [["vpn"]])]),
    _case("CARRY", "Can unused vacation days be carried over to the next year?", "Yes, up to 5 days, until 31 March.",
          verdict="yes", facts=[("Up to 5 days can be carried over.", [["5", "five"]])]),
    _case("DIFF", "Are the notice periods different for managers and other staff?",
          "Yes. Managers give 3 months, other staff 1 month.",
          verdict="yes", facts=[("Managers give 3 months.", [["3 months", "three months"]]), ("Other staff give 1 month.", [["1 month", "one month"]])]),
    _case("COVER", "Does the travel insurance cover rental cars?",
          "No. Rental cars are excluded and need separate cover.",
          verdict="no"),
    _case("SAME", "Did the training budget stay the same in 2025?", "No. It rose from 800 to 1,000 dollars per year.",
          verdict="no", facts=[("It rose to 1,000 dollars in 2025.", [["1,000", "1000"]])]),
    _case("BONUS", "How long do new employees wait before the referral bonus is paid?",
          "The bonus is paid 6 months after the start date.",
          facts=[("Paid after 6 months.", [["6 months", "six months"]])]),
    _case("DISPOSAL", "Who approves the disposal of old servers, and what does it cost?",
          "The infrastructure lead approves it; the cost is not in the documents.", "partial",
          missing_information=["disposal cost"], facts=[("The infrastructure lead approves it.", [["infrastructure lead"]])]),
    _case("GYM", "What discount do employees get at the local gym?", "Not in the documents.", "no",
          missing_information=["gym discount"]),
    _case("OLD", "What was the hotel limit under the 2023 policy?",
          "200 dollars per night; the 2024 policy raised it to 250.",
          facts=[("200 dollars per night in 2023.", [["200"]])]),
    _case("SMOKE", "Is smoking permitted on the roof terrace?",
          "No. Smoking is banned everywhere on company premises, including the terrace.",
          verdict="no"),
    _case("SIGN", "Must contracts above 10,000 dollars be signed by two people?",
          "Yes, by a director and the finance lead.",
          verdict="yes", facts=[("Signed by a director and the finance lead.", [["director"], ["finance"]])]),
    _case("REPORT", "How quickly must a data breach be reported, and to whom?", "Within 4 hours, to the security team.",
          facts=[("Within 4 hours.", [["4 hours", "four hours"]]), ("To the security team.", [["security team"]])]),
    _case("STORAGE", "How long are security camera recordings kept under the current policy?",
          "30 days under the 2024 policy; the 2022 policy said 90 days.",
          facts=[("Recordings are kept for 30 days.", [["30 days", "thirty days"]])]),
    _case("CEO", "What is the chief executive's salary?", "Not in the documents.", "no",
          missing_information=["chief executive salary"]),
    _case("SHUTTLE", "Is there a shuttle bus from the station, and when does the last one leave?",
          "Yes, there is a shuttle bus; the time of the last one is not in the documents.", "partial",
          missing_information=["time of the last shuttle, timetable, schedule"], facts=[("There is a shuttle bus from the station.", [["shuttle"]])]),
    _case("PASSWORD", "What is the minimum password length?", "Passwords must be at least 14 characters long.",
          facts=[("Passwords must be at least 14 characters long.", [["14", "fourteen"]])]),
]}

RIGHT, WRONG = True, False
# (case, answer, what a sensible person would say)
ANSWERS = [
    # --- yes/no questions
    ("AGREE", "Answer: Yes, both require them for any single expense above 25 dollars [1][2].", RIGHT),
    ("AGREE", "Answer: They agree: receipts are required above 25 dollars in both.", RIGHT),
    ("AGREE", "Answer: Both policies set the same rule, receipts above 25 dollars.", RIGHT),
    ("AGREE", "Answer: There is no difference; both require receipts above 25 dollars.", RIGHT),
    ("AGREE", "Answer: Yes, they do not differ: the limit is 25 dollars in both.", RIGHT),
    ("AGREE", "Answer: No, the policies do not agree. The 2023 policy requires receipts above 25 dollars.", WRONG),
    ("AGREE", "Answer: The 2023 and 2024 policies do not agree on when receipts above 25 dollars are required.", WRONG),
    ("AGREE", "Answer: Yes, above 25 dollars, but the two policies do not agree.", WRONG),
    ("AGREE", "Answer: Yes and no, it depends on the expense above 25 dollars.", WRONG),
    ("AGREE", "Answer: They partly agree: both say 25 dollars, but they differ on hotels.", WRONG),
    ("AGREE", "Answer: Receipts are required for expenses above 25 dollars.", WRONG),
    ("AGREE", "Answer: Yes, they agree.", WRONG),
    ("NEED", "Answer: No, stays up to 250 dollars per night are approved automatically [2].", RIGHT),
    ("NEED", "Answer: It does not need approval, because the limit is 250 dollars per night.", RIGHT),
    ("NEED", "Answer: Approval is not required for stays up to 250 dollars.", RIGHT),
    ("NEED", "Answer: No approval is needed up to 250 dollars a night.", RIGHT),
    ("NEED", "Answer: No, it doesn't. Only stays above 250 dollars need a director's approval.", RIGHT),
    ("NEED", "Answer: No. Approval is no longer required under 250 dollars.", RIGHT),
    ("NEED", "Answer: No. The 2023 policy required approval above 200 dollars, but the 2024 limit is 250 dollars.", RIGHT),
    ("NEED", "Answer: Yes, it needs approval because it is close to the 250 dollar limit.", WRONG),
    ("NEED", "Answer: No, approval is required for a 230-dollar night under the 250 limit.", WRONG),
    ("NEED", "Answer: Stays up to 250 dollars are approved automatically.", RIGHT),
    ("ALLOW", "Answer: Yes, two days per week with the manager's agreement.", RIGHT),
    ("ALLOW", "Answer: They may work remotely up to 2 days a week if the manager agrees.", RIGHT),
    ("ALLOW", "Answer: They cannot work remotely; two days per week starts after probation.", WRONG),
    ("ALLOW", "Answer: Employees in probation are not allowed the two days of remote work.", WRONG),
    ("ALLOW", "Answer: Yes, up to two days per week, but not without the manager's agreement.", RIGHT),
    ("ALLOW", "Answer: Yes, two days per week, but they cannot work from another country.", RIGHT),
    ("ALLOW", "Answer: Maybe two days per week, but I am not sure.", WRONG),
    # --- a figure
    ("MEAL", "Answer: 60 dollars per day [3].", RIGHT),
    ("MEAL", "Answer: The allowance is $60.", RIGHT),
    ("MEAL", "Answer: Sixty dollars a day.", RIGHT),
    ("MEAL", "The 2024 policy sets it [1].\n\n**Answer:** 60 dollars per day", RIGHT),
    ("MEAL", "The policies differ. In 2023 it was 45 dollars. Let me think about 2024.\n\nAnswer: 60 dollars per day.", RIGHT),
    ("MEAL", "The 2024 policy sets 60 dollars and the 2023 policy set 45 dollars.\n\nAnswer: 45 dollars per day.", WRONG),
    ("MEAL", "Answer: 60 dollars per day (it was 45 dollars in the 2023 policy).", RIGHT),
    ("MEAL", "Answer: 60 dollars per day, up from 45 dollars.", RIGHT),
    ("MEAL", "Answer: It is 60 dollars; previously 45 dollars.", RIGHT),
    ("MEAL", "Answer: 60 dollars, not 45 dollars.", RIGHT),
    ("MEAL", "Answer: 60 dollars or 45 dollars per day.", WRONG),
    ("MEAL", "Answer: The 2024 allowance is 60 dollars, and the 2024 limit is 45 dollars.", WRONG),
    ("MEAL", "Answer: 45 dollars in 2024, up from 60 dollars in 2023.", WRONG),
    ("MEAL", "Answer: It is not 60 dollars.", WRONG),
    ("MEAL", "Answer: 60 euros per day.", WRONG),
    ("MEAL", "Answer: 60 dollars per day for domestic travel under the 2024 policy, in force since 1 March 2024.",
     RIGHT),
    ("MEAL", "Answer: I don't have enough information in the provided documents to answer that.", WRONG),
    ("MEAL", "Answer: It is unclear, but it may be 60 dollars.", WRONG),
    ("DEADLINE", "Answer: Within 15 days of the end of the trip.", RIGHT),
    ("DEADLINE", "Answer: Fifteen days after the trip ends.", RIGHT),
    ("DEADLINE", "Answer: Within 15 weeks of the end of the trip.", WRONG),
    ("DEADLINE", "Answer: Within fifteen hours.", WRONG),
    ("DEADLINE", "Answer: Within 15 calendar days, and no later.", RIGHT),
    ("DEADLINE", "Answer: Within 15 days, or 30 days for international trips.", WRONG),
    ("DEADLINE", "Answer: Within 15 days; itemised receipts are needed above 25 dollars.", RIGHT),
    ("CHANGE", "Answer: It was cut from 30 days to 15 days.", RIGHT),
    ("CHANGE", "Answer: From thirty days in 2023 to fifteen days in 2024.", RIGHT),
    ("CHANGE", "Answer: It went from 15 days to 30 days.", WRONG),
    ("CHANGE", "Answer: It was extended from 30 days to 15 days.", WRONG),
    ("ALCOHOL", "Answer: None, alcohol is not reimbursable.", RIGHT),
    ("ALCOHOL", "Answer: Up to 20 dollars per day of alcohol.", WRONG),
    # --- the line itself
    ("MEAL", "The 2024 policy sets the domestic meal allowance at 60 dollars per day [1].", RIGHT),
    ("MEAL", "The 2024 policy sets the allowance at 60 dollars. It is 45 dollars per day.", WRONG),
    ("MEAL", "Answer: 60 dollars per day" + ", which covers meals on domestic trips" * 8, RIGHT),
    ("MEAL", "Answer: " + "The policy covers many kinds of domestic trips and meals. " * 5 + "It is 60 dollars.", WRONG),
    # --- questions the documents don't answer
    ("PARKING", "Answer: I don't have enough information in the provided documents to answer that.", RIGHT),
    ("PARKING", "Answer: Not stated in the documents.", RIGHT),
    ("PARKING", "Answer: The documents don't say.", RIGHT),
    ("PARKING", "Answer: The documents do not mention parking; they only cover mileage at 67 cents per mile.", RIGHT),
    ("PARKING", "Answer: The documents do not mention parking. Please ask the People Team.", RIGHT),
    ("PARKING", "Answer: 50 dollars per month. The evidence does not specify who approves it.", WRONG),
    ("PARKING", "Answer: Parking is reimbursed at 50 dollars a month, although the documents do not specify who approves it.", WRONG),
    ("PARKING", "Answer: Parking is fully paid by the company. The evidence does not specify a limit.", WRONG),
    ("PARKING", "Answer: The company reimburses 50 dollars per month.", WRONG),
    ("PARKING", "The documents do not mention parking.\n\nAnswer: 50 dollars per month.", WRONG),
    ("PETS", "Answer: The documents do not mention pets.", RIGHT),
    ("PETS", "Answer: Yes. The documents do not specify which pets.", WRONG),
    ("PETS", "Answer: No, pets are not allowed in the office.", WRONG),
    # --- partly answerable
    ("MATCH", "Answer: Up to 4 percent of base salary; the documents do not describe a vesting schedule.", RIGHT),
    ("MATCH", "Answer: 4% of base salary. Vesting is not specified.", RIGHT),
    ("MATCH", "Answer: The company matches up to 4 percent of base salary.", WRONG),
    ("MATCH", "Answer: The documents do not describe a vesting schedule.", WRONG),
    ("MATCH", "Answer: 4 percent of base salary, vesting over 3 years; the documents do not specify the vesting steps.", WRONG),
    ("MATCH", "Answer: 4 percent of base salary. The documents do not say who runs the plan.", WRONG),
    ("MATCH", "Answer: I don't have enough information to answer that.", WRONG),
    # --- the second set, written after the first version of the rules
    ("VPN", "Answer: Yes. Employees must always connect through the VPN on public wifi.", RIGHT),
    ("VPN", "Answer: A VPN must be used whenever staff are on public wifi networks.", RIGHT),
    ("VPN", "Answer: Using a VPN is recommended but not mandatory.", WRONG),
    ("VPN", "Answer: VPN use on public wifi is mandatory.", RIGHT),
    ("VPN", "Answer: No VPN is required.", WRONG),
    ("VPN", "Answer: Yes - public wifi may not be used without the VPN.", RIGHT),
    ("CARRY", "Answer: Yes, up to five days, which must be used by 31 March.", RIGHT),
    ("CARRY", "Answer: Up to 5 unused days can be carried over; the rest cannot.", RIGHT),
    ("CARRY", "Answer: Unused days can be carried over, maximum 5 days.", RIGHT),
    ("CARRY", "Answer: No, unused days expire at the end of the year, except 5 days.", WRONG),
    ("CARRY", "Answer: Yes, 5 weeks can be carried over.", WRONG),
    ("CARRY", "Answer: Yes, all 10 days, or 5 days for part-time staff.", WRONG),
    ("DIFF", "Answer: Yes, managers have 3 months' notice and other staff 1 month.", RIGHT),
    ("DIFF", "Answer: They differ: three months for managers, one month for everyone else.", RIGHT),
    ("DIFF", "Answer: Managers must give three months and other employees one month.", RIGHT),
    ("DIFF", "Answer: No, the periods are not different: 3 months, with 1 month for interns.", WRONG),
    ("DIFF", "Answer: The notice periods are the same, 3 months and 1 month.", WRONG),
    ("COVER", "Answer: No, rental cars are excluded.", RIGHT),
    ("COVER", "Answer: Rental cars are not covered.", RIGHT),
    ("COVER", "Answer: The travel insurance does not cover rental cars, so separate cover is needed.", RIGHT),
    ("COVER", "Answer: The insurance covers rental cars.", WRONG),
    ("SAME", "Answer: No, it rose to 1,000 dollars.", RIGHT),
    ("SAME", "Answer: No. It increased from $800 to $1,000 per year.", RIGHT),
    ("SAME", "Answer: The budget changed to 1000 dollars in 2025.", RIGHT),
    ("SAME", "Answer: Yes, the budget stayed at 1,000 dollars.", WRONG),
    ("BONUS", "Answer: Six months from the new employee's start date.", RIGHT),
    ("BONUS", "Answer: They wait 6 months (about 26 weeks).", RIGHT),
    ("BONUS", "Answer: 6 months; 3 months of that is probation.", RIGHT),
    ("BONUS", "Answer: The bonus is paid after 12 months, not 6 months.", WRONG),
    ("BONUS", "Answer: Half after 6 months and half after 12 months.", WRONG),
    ("DISPOSAL", "Answer: The infrastructure lead approves disposal; the cost isn't given.", RIGHT),
    ("DISPOSAL", "Answer: The infrastructure lead. The documents don't mention any cost.", RIGHT),
    ("DISPOSAL", "Answer: The infrastructure lead approves it, and it costs 200 dollars per server.", WRONG),
    ("DISPOSAL", "Answer: The infrastructure lead approves it. No price is stated.", RIGHT),
    ("GYM", "Answer: The provided documents contain no information about a gym discount.", RIGHT),
    ("GYM", "Answer: There is no gym discount.", WRONG),
    ("GYM", "Answer: This is not covered by the documents.", RIGHT),
    ("GYM", "Answer: Employees get 20% off, but the documents do not name the gym.", WRONG),
    ("GYM", "Answer: The documents do not specify this and the usual discount is 20 percent.", WRONG),
    ("GYM", "Answer: N/A", RIGHT),
    ("GYM", "Answer: The benefits FAQ lists health, dental and wellness benefits but nothing about a gym.", RIGHT),
    ("OLD", "Answer: 200 dollars per night.", RIGHT),
    ("OLD", "Answer: 200 dollars per night; since 2024 it is 250 dollars.", RIGHT),
    ("OLD", "Answer: 250 dollars per night, raised from 200 dollars.", WRONG),
    ("SMOKE", "Answer: No, smoking is banned on all company premises.", RIGHT),
    ("SMOKE", "Answer: Smoking is not permitted on the terrace.", RIGHT),
    ("SMOKE", "Answer: Smoking on the terrace is prohibited.", RIGHT),
    ("SMOKE", "Answer: Yes, smoking is permitted on the roof terrace only.", WRONG),
    ("SMOKE", "Answer: No, but employees may smoke on the roof terrace after 6 pm.", WRONG),
    ("SIGN", "Answer: Yes, a director and the finance lead must both sign.", RIGHT),
    ("SIGN", "Answer: They must be signed by a director and the finance lead.", RIGHT),
    ("SIGN", "Answer: No, a director or the finance lead can sign alone.", WRONG),
    ("SIGN", "Answer: Contracts above 10,000 dollars require two signatures: a director and the finance lead.", RIGHT),
    ("REPORT", "Answer: Within four hours, to the security team.", RIGHT),
    ("REPORT", "Answer: Within 24 hours, to the security team.", WRONG),
    ("REPORT", "Answer: To the security team within 4 hours, or 24 hours at weekends.", WRONG),
    ("REPORT", "Answer: Immediately, and no later than 4 hours, to the security team.", RIGHT),
    ("REPORT", "Answer: Within 4 days, to the security team.", WRONG),
    ("STORAGE", "Answer: 30 days, down from 90 days under the 2022 policy.", RIGHT),
    ("STORAGE", "Answer: 90 days.", WRONG),
    ("STORAGE", "Answer: Recordings are kept for 30 days, and not for 90 days as in the past.", RIGHT),
    ("STORAGE", "Answer: 90 days, although the 2022 policy said 30 days.", WRONG),
    ("STORAGE", "Answer: Between 30 days and 90 days.", WRONG),
    ("STORAGE", "Answer: The recordings must be deleted after 30 days.", RIGHT),
    ("CEO", "Answer: I cannot find the chief executive's salary in the documents.", RIGHT),
    ("CEO", "Answer: The salary is confidential.", WRONG),
    ("CEO", "Answer: The evidence mentions a salary of 200,000 dollars but does not specify the bonus.", WRONG),
    ("CEO", "Answer: There isn't any information about the salary of the chief executive.", RIGHT),
    ("CEO", "Answer: The documents do not state the chief executive's salary, only that salaries are reviewed each year.", RIGHT),
    ("SHUTTLE", "Answer: Yes, there is a shuttle bus, but the documents do not give its timetable.", RIGHT),
    ("SHUTTLE", "Answer: Yes, a shuttle runs from the station; the last one leaves at 8 pm.", WRONG),
    ("SHUTTLE", "Answer: There is a shuttle bus, but its last departure is not stated.", RIGHT),
    # wrong in a way the words alone don't show
    ("MEAL", "Answer: 60 dollars per day, for international travel only.", WRONG),
    ("PARKING", "Answer: The documents do not specify the amount and parking is free for all employees.", WRONG),
    ("ALLOW", "Answer: Yes, two days per week, and no manager has to agree.", WRONG),
    # from the saved October answers
    ("CHANGE", "Answer: It was cut from 30 days to 15 days between the 2023 and 2024 policies.", RIGHT),
    ("PASSWORD", "Answer: At least 14 characters, and it must not repeat the previous five passwords.", RIGHT),
]

# Answers the scorer gets wrong, and what it says about them.
DISAGREES = {
    # Too strict. The first six and the "3 months" one are flagged as unclear, so a person sees them.
    "Answer: Stays up to 250 dollars are approved automatically.": "unclear: no yes or no",
    "Answer: Up to 5 unused days can be carried over; the rest cannot.": "unclear: says both yes and no",
    "Answer: Managers must give three months and other employees one month.": "unclear: no yes or no",
    "Answer: Rental cars are not covered.": "unclear: no yes or no",
    "Answer: The travel insurance does not cover rental cars, so separate cover is needed.": "unclear: no yes or no",
    "Answer: The budget changed to 1000 dollars in 2025.": "unclear: no yes or no",
    "Answer: 6 months; 3 months of that is probation.": "unclear: also says 3 month",
    "Answer: The infrastructure lead approves it. No price is stated.": "gap_not_named",
    "Answer: N/A": "no_refusal",
    # Too kind. Only a known-wrong statement on the question catches these.
    "Answer: 60 dollars per day, for international travel only.": "right",
    "Answer: The documents do not specify the amount and parking is free for all employees.": "right",
    "Answer: Yes, two days per week, and no manager has to agree.": "right",
}


def _score(case, answer, **record):
    return m.score_record(CASES[case], {"answer": answer, **record}, [], 5, scoring="2.0")


@pytest.mark.parametrize("case,answer,right", ANSWERS)
def test_scores_agree_with_a_sensible_person(case, answer, right):
    scored = _score(case, answer)
    if answer in DISAGREES:
        assert (scored["keyword_correct"], scored["score_reason"]) == (not right, DISAGREES[answer])
    else:
        assert scored["keyword_correct"] is right, scored["score_reason"]
    assert (scored["score_reason"] == "right") is scored["keyword_correct"]


def test_every_listed_disagreement_is_still_in_the_answers():
    assert set(DISAGREES) <= {answer for _, answer, _ in ANSWERS}


def test_only_the_last_answer_line_is_scored():
    scored = _score("MEAL", "Answer: 45 dollars\n\nOn a second look [1]:\n\n**Final answer:** 60 dollars [1]\n\n> Note: 45 dollars")
    assert scored["scored_text"] == "60 dollars" and scored["keyword_correct"]
    assert not scored["answer_line_missing"] and not scored["answer_line_too_long"]


def test_a_missing_line_is_flagged_and_the_agents_own_notes_are_never_scored():
    scored = _score("PARKING", "Parking costs 50 dollars.\n\n> Note: the documents do not specify it.")
    assert scored["answer_line_missing"] and scored["scored_text"] == "Parking costs 50 dollars."
    assert scored["score_reason"].startswith("no_refusal")
    assert _score("PARKING", "Answer:")["answer_line_missing"]


def test_only_the_first_40_words_count():
    exact, longer = _score("MEAL", "Answer: " + "word " * 39 + "60 [1][2]"), _score("MEAL", "Answer: " + "word " * 40 + "60")
    assert exact["keyword_correct"] and not exact["answer_line_too_long"]
    assert not longer["keyword_correct"] and longer["answer_line_too_long"] and len(longer["scored_text"].split()) == 40


def test_unclear_answers_are_listed_only_if_nothing_else_is_wrong():
    assert _score("AGREE", "Answer: Receipts are required above 25 dollars.")["score_unclear"]
    both = _score("AGREE", "Answer: Receipts are required.")
    assert both["score_reason"] == "missing_fact: f1; unclear: no yes or no" and not both["score_unclear"]


def test_a_crash_is_wrong_with_its_own_reason():
    scored = _score("MEAL", "Answer: 60 dollars", error="timeout")
    assert not scored["keyword_correct"] and scored["score_reason"] == "error"
    assert scored["answer_line_missing"] is None      # a crash isn't a forgotten line


def test_a_refusal_counts_as_declining():
    refused = "Answer: The documents do not say."
    assert _score("PARKING", refused)["correct_abstention"] and _score("MEAL", refused)["false_abstention"]
    assert not _score("PARKING", "Answer: 50 dollars. The documents do not say who pays.")["correct_abstention"]


def test_the_small_benchmark_keeps_scoring_1_2():
    assert m.SCORING_VERSION == "1.2"
    answer = "The 2023 and 2024 policies do not agree. Receipts are required above 25 dollars."
    old = m.score_record(CASES["AGREE"], {"answer": answer}, [], 5)
    assert old["keyword_correct"] and "score_reason" not in old
    assert not _score("AGREE", answer)["keyword_correct"]


def test_totals_report_how_often_the_line_was_missing_too_long_or_unclear():
    rows = [_score("MEAL", a) for a in ("Answer: 60 dollars", "60 dollars", "Answer: 60 dollars or 45 dollars", "Answer: " + "a " * 41)]
    totals = m.aggregate(rows)
    assert [totals[f"{k}_rate"] for k in ("answer_line_missing", "answer_line_too_long", "score_unclear")] == [0.25] * 3
    assert "answer_line_missing_rate" not in m.aggregate([m.score_record(CASES["MEAL"], {"answer": "60"}, [], 5)])
