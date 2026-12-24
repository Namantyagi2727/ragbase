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
    # an invented technical standard with an older and a newer edition
    _case("KEY", "What is the shortest encryption key a grade B lock may use under the 2026 edition?",
          "At least 128 bits. The 2018 edition accepted 80 bits.",
          facts=[("Grade B locks must use keys of at least 128 bits.", [["128"]])]),
    _case("TRIES", "How many wrong codes in a row may a door lock accept before it must block entry?",
          "No more than 10 wrong codes in a row.",
          facts=[("At most 10 consecutive wrong codes.", [["10", "ten"]])]),
    _case("LOGS", "How did the time that entry logs must be kept change between the 2018 and 2026 editions?",
          "It went up from 90 days to 180 days.",
          facts=[("2018: 90 days.", [["90", "ninety"]]), ("2026: 180 days.", [["180"]])],
          comparison={"old": "90", "new": "180", "direction": "increase"}),
    _case("ALARM", "Do both editions require an alarm test after a battery change?",
          "Yes. Both the 2018 and the 2026 edition require it.", verdict="yes"),
    _case("REMOTE", "May a grade C lock be opened remotely under the 2026 edition?",
          "Yes, if the request is confirmed with a second factor.", verdict="yes",
          facts=[("Only with a second factor.", [["second factor", "two-factor", "2fa", "another factor"]])]),
    _case("SHARE", "Is it acceptable for two people to share one access card?",
          "No. Each card must be bound to one person.", verdict="no",
          facts=[("Each card is bound to one person.", [["one person", "single person", "individual"]])]),
    _case("RETEST", "How often must a grade C lock be tested, and by whom?",
          "At least once every 12 months, by an accredited laboratory.",
          facts=[("At least once every 12 months.", [["12 months", "twelve months", "annual", "every year", "once a year", "yearly"]]),
                 ("By an accredited laboratory.", [["accredited lab"]])]),
    _case("MAKER", "Which company certified the first grade C lock?",
          "The documents do not say.", "no", missing_information=["company that certified the first lock"]),
    _case("FINE", "What is the penalty for using an uncertified lock?",
          "The documents do not say.", "no", missing_information=["penalty or fine for uncertified locks"]),
    _case("SPARE", "How many spare keys may be issued, and what do they cost?",
          "Two spare keys may be issued. The cost is not in the documents.", "partial",
          missing_information=["cost, price or fee of spare keys"],
          facts=[("Two spare keys may be issued.", [["two", "2"]])]),
    # an invented storage standard, half of it questions without an answer
    _case("PROBE", "How often must the temperature probe of a sample freezer be replaced?",
          "The documents do not say.", "no", missing_information=["replacement interval, frequency, schedule of the probe"]),
    _case("PRICE", "How much does the certification of a sample freezer cost?",
          "The documents do not say.", "no", missing_information=["certification cost, price, fee"]),
    _case("AUTHOR", "Who wrote the 2027 edition of the storage standard?",
          "The documents do not say.", "no", missing_information=["author, writer of the 2027 edition"]),
    _case("GLASS", "Which material must the freezer window be made of?",
          "The documents do not say.", "no", missing_information=["window material"]),
    _case("ROBOT", "Are robots allowed to move class 2 samples?",
          "The documents do not say.", "no", missing_information=["use of robots for moving samples"]),
    _case("TEMP2", "What is the warmest temperature allowed for class 2 samples?",
          "Minus 20 degrees, in both the 2019 and the 2027 edition.",
          facts=[("Class 2 samples: minus 20 degrees or colder.", [["20"]])],
          forbidden_facts=[{"statement": "Gives the class 1 limit", "pattern": r"(?:minus |-)5\b"}]),
    _case("DROPPED", "Which time limit for open doors did the 2027 edition remove?",
          "The 2019 edition closed doors after 45 seconds. The 2027 edition has no time limit.",
          facts=[("The 2019 edition had a limit of 45 seconds.", [["45", "forty-five"]])]),
    _case("RELABEL", "Must samples be relabelled every year?",
          "No. They are relabelled only when the label is damaged.", verdict="no",
          facts=[("Only when the label is damaged.", [["damage", "unreadable", "illegible"]])],
          forbidden_facts=[{"statement": "Says relabelling ruins samples", "pattern": r"\b(?:ruin|destroy|warm)\w*"},
                           {"statement": "Says a new label is needed after a move", "pattern": r"(?:after|when|every time)[^.;]{0,25}\bmoved?\b"}]),
    _case("BACKUP", "Does a class 1 freezer need backup power under the 2027 edition?",
          "Yes, for at least 8 hours.", verdict="yes",
          facts=[("Backup power for at least 8 hours.", [["8", "eight"]])]),
    _case("FALSE", "What false alarm rate may a freezer sensor have at most?",
          "1 false alarm in 1,000 readings, measured over 30 days.",
          facts=[("At most 1 in 1,000 readings.", [["1,000", "1000", "thousand"]])],
          forbidden_facts=[{"statement": "Gives the rate of the old sensors", "pattern": r"\b1 in 100\b"}]),
    _case("BOTH15", "What is the minimum password length?", "15 characters, in both the 2018 and the 2026 edition.",
          facts=[("At least 15 characters.", [["15"]])]),
    _case("OFTEN", "How often must audit logs be reviewed?", "The documents do not say.", "no",
          missing_information=["how often, frequency, interval of log review"]),
    _case("VISIT", "Are visitors allowed in the server room?", "The documents do not say.", "no",
          missing_information=["visitors in the server room"]),
    _case("ROTATE", "Must passwords be changed every 90 days?", "No. Only on evidence of compromise.", verdict="no",
          forbidden_facts=[{"statement": "cost", "pattern": r"\b(?:too expensive|costs)\b"},
                           {"statement": "rate", "pattern": r"match rate[^.;]{0,20}\b1 in 100\b"},
                           {"statement": "free choice", "pattern": r"\bwithout (?:any )?restrictions?\b"},
                           {"statement": "old rule", "pattern": r"^(?!.*2018).*\bevery 60 days"}]),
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
    # --- the third set: technical standards, written after the rules and before any change to them
    ("KEY", "The 2026 edition sets this [2].\n\nAnswer: A grade B lock must use a key of at least 128 bits.", RIGHT),
    ("KEY", "Answer: 128 bits", RIGHT),
    ("KEY", "Answer: 128-bit keys are the minimum for grade B locks; the 2018 edition allowed 80 bits.", RIGHT),
    ("KEY", "**Answer:**\nThe shortest key allowed for grade B is 128 bits [1].", RIGHT),
    ("KEY", "Answer: 80 bits.", WRONG),
    ("KEY", "Answer: Grade B locks may use keys of up to 128 bits.", WRONG),
    ("KEY", "Answer: Grade B requires 256 bits, while grade A requires 128 bits.", WRONG),
    ("KEY", "Answer: The 2026 edition requires 80 bits, and the 2018 edition required 128 bits.", WRONG),
    ("TRIES", "Answer: Entry must be blocked after no more than 10 consecutive wrong codes.", RIGHT),
    ("TRIES", "Answer: The lock may accept ten wrong codes in a row.", RIGHT),
    ("TRIES", "Answer: Up to 10 attempts, after which the lock must block entry.", RIGHT),
    ("TRIES", "Answer: A maximum of 10 failed codes.", RIGHT),
    ("TRIES", "Answer: The lock must accept at least 10 wrong codes before blocking.", WRONG),
    ("TRIES", "Answer: 5 wrong codes, as described in section 10.", WRONG),
    ("TRIES", "Answer: 3 to 10 wrong codes, depending on the manufacturer.", WRONG),
    ("TRIES", "Answer: The lock must block entry for 10 minutes after 5 wrong codes.", WRONG),
    ("LOGS", "Answer: The retention period was extended from 90 days (2018) to 180 days (2026).", RIGHT),
    ("LOGS", "Answer: Under the 2018 edition logs were kept for 90 days. The 2026 edition doubles this to 180 days.", RIGHT),
    ("LOGS", "Answer: 90 days in the 2018 edition; 180 days in the 2026 edition.", RIGHT),
    ("LOGS", "Answer: It increased by 90 days, to 180 days.", RIGHT),
    ("LOGS", "Answer: It changed from 180 days in 2018 to 90 in 2026.", WRONG),
    ("LOGS", "Answer: Logs were kept for 180 days (2018) and are now kept for 90 days (2026).", WRONG),
    ("LOGS", "Answer: Both editions require logs to be kept for 180 days.", WRONG),
    ("ALARM", "Answer: Yes, both editions require an alarm test after the battery is changed.", RIGHT),
    ("ALARM", "Answer: Yes. The 2018 and 2026 editions both state that the lock must not be used until the alarm is tested.", RIGHT),
    ("ALARM", "Answer: Yes, it is required in both the 2018 edition and the 2026 edition.", RIGHT),
    ("ALARM", "Answer: No, only the 2026 edition requires an alarm test.", WRONG),
    ("ALARM", "Answer: Yes, but only in the 2026 edition; the 2018 edition only recommends it.", WRONG),
    ("ALARM", "Answer: The 2026 edition requires it. The 2018 edition does not mention an alarm test.", WRONG),
    ("REMOTE", "Answer: Yes, provided that a second factor confirms the request.", RIGHT),
    ("REMOTE", "Answer: Yes, a grade C lock may be opened remotely if a second factor is used. It must not be opened with a code alone.", RIGHT),
    ("REMOTE", "Answer: Yes - with two-factor confirmation.", RIGHT),
    ("REMOTE", "Answer: No, grade C locks must not be opened remotely, even with a second factor.", WRONG),
    ("REMOTE", "Answer: Yes, no second factor is needed.", WRONG),
    ("REMOTE", "Answer: Remote opening is prohibited for grade C, but allowed for grade A with a second factor.", WRONG),
    ("SHARE", "Answer: No, every card must be bound to one person.", RIGHT),
    ("SHARE", "Answer: No. Access cards are individual and shall not be shared.", RIGHT),
    ("SHARE", "Answer: No, a card can only be assigned to a single person.", RIGHT),
    ("SHARE", "Answer: Yes, two people may share a card if one person is responsible for it.", WRONG),
    ("SHARE", "Answer: Sharing is acceptable when one person signs for the card.", WRONG),
    ("RETEST", "Answer: At least once every 12 months, by an accredited laboratory.", RIGHT),
    ("RETEST", "Answer: Every 12 months by an accredited lab.", RIGHT),
    ("RETEST", "Answer: Annually; the test must be done by an accredited laboratory.", RIGHT),
    ("RETEST", "Answer: Every 24 months, by an accredited laboratory.", WRONG),
    ("RETEST", "Answer: Every 12 weeks by an accredited laboratory.", WRONG),
    ("RETEST", "Answer: At least every 12 months, by the building manager.", WRONG),
    ("MAKER", "Answer: The documents do not contain the name of the company.", RIGHT),
    ("MAKER", "Answer: The company is not named in the documents.", RIGHT),
    ("MAKER", "I don't have enough information in the provided documents to answer that.\n\nAnswer: The provided documents do not identify the company that certified the first grade C lock.", RIGHT),
    ("MAKER", "Answer: SecureLock Ltd, although this is not confirmed in the documents.", WRONG),
    ("MAKER", "Answer: It was certified by an accredited laboratory.", WRONG),
    ("FINE", "Answer: The documents do not contain information about penalties.", RIGHT),
    ("FINE", "Answer: No penalty is mentioned in the provided evidence.", RIGHT),
    ("FINE", "Answer: The lock must be replaced within 30 days.", WRONG),
    ("FINE", "Answer: The evidence does not state a fixed fine, but users can lose their access rights.", WRONG),
    ("SPARE", "Answer: Two spare keys may be issued; the documents do not state the cost.", RIGHT),
    ("SPARE", "Answer: Up to 2 spare keys. The price is not specified.", RIGHT),
    ("SPARE", "Answer: Two spare keys, free of charge.", WRONG),
    ("SPARE", "Answer: Four spare keys may be issued; the cost is not stated.", WRONG),
    ("SPARE", "Answer: 2 spare keys at 15 euros each; the documents do not say who pays the cost.", WRONG),
    # --- the fourth set, also written after the rules
    # questions without an answer: right
    ("PROBE", "Answer: The documents give no replacement interval for the temperature probe.", RIGHT),
    ("PROBE", "Answer: The documents don't say how often the probe must be replaced.", RIGHT),
    ("PROBE", "Answer: The standard sets no schedule for replacing the probe. It only says that probes must be calibrated.", RIGHT),
    ("PRICE", "I don't have enough information in the provided documents to answer that.\n\nAnswer: The documents do not contain the answer.", RIGHT),
    ("PRICE", "Answer: The documents do not set a price for certification.", RIGHT),
    ("PRICE", "Answer: No cost is given in the documents for certifying a sample freezer.", RIGHT),
    ("PRICE", "Answer: The evidence describes how a freezer is certified but doesn't mention what it costs.", RIGHT),
    ("AUTHOR", "Answer: The documents do not name any author of the 2027 edition.", RIGHT),
    ("AUTHOR", "Answer: The author of the 2027 edition isn't identified in the evidence.", RIGHT),
    ("AUTHOR", "Answer: The provided passages do not reveal who wrote it; they only state that the 2027 edition replaces the 2019 edition.", RIGHT),
    ("GLASS", "Answer: The documents do not specify a material for the freezer window. They only say that the window must be clean.", RIGHT),
    ("GLASS", "Answer: Neither edition specifies the window material.", RIGHT),
    ("GLASS", "Answer: The evidence does not define which material must be used.", RIGHT),
    ("ROBOT", "Answer: The documents do not say whether robots may move class 2 samples.", RIGHT),
    ("ROBOT", "Answer: There is no rule about robots in the provided documents.", RIGHT),
    # questions without an answer: wrong
    ("PROBE", "Answer: The probe must be replaced every 12 months.", WRONG),
    ("PROBE", "Answer: The documents don't state it, but it is usually once a year.", WRONG),
    ("PROBE", "Answer: The probe must be replaced when it is damaged; the documents give no fixed interval.", WRONG),
    ("PRICE", "Answer: The standard sets no price, so certification is free.", WRONG),
    ("PRICE", "Answer: Certification costs about 400 euros.", WRONG),
    ("PRICE", "Answer: The cost depends on the size of the freezer.", WRONG),
    ("AUTHOR", "Answer: The 2027 edition was written by the National Cold Storage Board.", WRONG),
    ("AUTHOR", "Answer: The documents do not name the author. They only say that Maria Keller edited it.", WRONG),
    ("AUTHOR", "Answer: The authors of the 2019 edition, according to the documents.", WRONG),
    ("GLASS", "Answer: Tempered glass.", WRONG),
    ("GLASS", "Answer: The documents do not specify the thickness, only that the window must be made of glass.", WRONG),
    ("GLASS", "Answer: The window must be made of a transparent material that resists cold.", WRONG),
    ("ROBOT", "Answer: No, robots are not allowed to move class 2 samples.", WRONG),
    ("ROBOT", "Answer: Yes. The documents do not forbid it.", WRONG),
    ("ROBOT", "Answer: Only trained staff may move class 2 samples, so robots are not permitted.", WRONG),
    # questions with an answer: right
    ("TEMP2", "Answer: Minus 20 degrees in both the 2019 and the 2027 edition.", RIGHT),
    ("TEMP2", "Answer: -20 degrees: the 2019 edition set this limit and the 2027 edition kept it.", RIGHT),
    ("TEMP2", "Answer: Class 2 samples must be kept at minus 20 degrees or colder, not at minus 5 degrees.", RIGHT),
    ("DROPPED", "Answer: The 45-second limit of the 2019 edition.", RIGHT),
    ("DROPPED", "Answer: In the 2019 edition doors had to close after 45 seconds; the 2027 edition no longer has a time limit.", RIGHT),
    ("DROPPED", "Answer: The rule that doors close after 45 seconds was removed.", RIGHT),
    ("RELABEL", "Answer: No, a new label is only needed if the old one is damaged.", RIGHT),
    ("RELABEL", "Answer: No. Samples that are not damaged do not have to be relabelled.", RIGHT),
    ("RELABEL", "Answer: No, relabelling is required only when a label is damaged or perhaps unreadable.", RIGHT),
    ("BACKUP", "Answer: Yes, a class 1 freezer needs backup power for at least 8 hours.", RIGHT),
    ("BACKUP", "Answer: Yes. It must run for eight hours without mains power.", RIGHT),
    ("BACKUP", "Answer: Yes, at least 8 hours; the freezer may not be opened during that time.", RIGHT),
    ("FALSE", "Answer: No more than 1 false alarm in 1,000 readings.", RIGHT),
    ("FALSE", "Answer: At most 1 in 1000 readings, measured over 30 days.", RIGHT),
    ("FALSE", "Answer: The false alarm rate must be 1 in 1,000 or better, not 1 in 100.", RIGHT),
    # questions with an answer: wrong
    ("TEMP2", "Answer: Minus 5 degrees.", WRONG),
    ("TEMP2", "Answer: Minus 20 degrees for class 1 and minus 5 degrees for class 2.", WRONG),
    ("TEMP2", "Answer: 20 degrees was the limit in the 2019 edition; the 2027 edition sets minus 30 degrees.", WRONG),
    ("DROPPED", "Answer: The 2027 edition did not remove any time limit.", WRONG),
    ("DROPPED", "Answer: The 2027 edition replaced the 2019 limit with 45 seconds.", WRONG),
    ("RELABEL", "Answer: No, because relabelling would warm the samples and damage them.", WRONG),
    ("RELABEL", "Answer: No, they must be relabelled every time they are moved, not only when the label is damaged.", WRONG),
    ("RELABEL", "Answer: Yes, every year, or earlier if the label is damaged.", WRONG),
    ("BACKUP", "Answer: Yes, for up to 8 hours.", WRONG),
    ("BACKUP", "Answer: No, backup power for 8 hours is only recommended.", WRONG),
    ("BACKUP", "Answer: Yes, 24 hours of backup power, of which 8 hours must be on battery.", WRONG),
    ("BACKUP", "Answer: It is unclear whether 8 hours of backup power are required.", WRONG),
    ("FALSE", "Answer: The false alarm rate may be 1 in 100 readings.", WRONG),
    ("FALSE", "Answer: At least 1 false alarm in 1,000 readings.", WRONG),
    ("FALSE", "Answer: No false alarms are allowed; 1 in 100 is the limit for old sensors and 1 in 1,000 for new displays.", WRONG),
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
    "Answer: The 2026 edition requires it. The 2018 edition does not mention an alarm test.": "right",
    "Answer: Yes, no second factor is needed.": "right",
    "Answer: SecureLock Ltd, although this is not confirmed in the documents.": "right",
    "Answer: The documents do not specify the thickness, only that the window must be made of glass.": "right",
    "Answer: The 2027 edition replaced the 2019 limit with 45 seconds.": "right",
    # Too strict, and flagged as unclear.
    "Answer: The provided passages do not reveal who wrote it; they only state that the 2027 edition replaces the 2019 edition.":
        "unclear: refuses, then says they only state that the 2027 edition replaces the 2019 edition.",
    "Answer: Class 2 samples must be kept at minus 20 degrees or colder, not at minus 5 degrees.": "unclear: also says 5 degree",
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


@pytest.mark.parametrize("answer,text", [
    ("It says so [1].\n\n**Answer:**\n\n60 dollars [1]\n\nThis applies in 2024.", "60 dollars"),
    ("__Answer:__ 60 dollars", "60 dollars"),
    ("__Answer:__\n60 dollars", "60 dollars"),
    ("> **Answer:** 60 dollars", "60 dollars"),
    ("Answer: The rules are:\n\n1. 60 dollars\n2. receipts\n\nThat is all.", "The rules are:\n60 dollars\nreceipts"),
    ("Answer:\n- 60 dollars\n\n- receipts", "60 dollars\nreceipts"),
    ("Answer: 60 dollars\nThis applies in 2024.", "60 dollars"),
])
def test_where_the_answer_line_ends(answer, text):
    scored = _score("MEAL", answer)
    assert (scored["scored_text"], scored["answer_line_missing"]) == (text, False)


def test_only_the_agents_own_notes_are_left_out_of_an_answer_in_quote_marks():
    scored = _score("MEAL", "> 60 dollars per day\n\n> Note: not checked\n> ⚠ Verification: 45 dollars")
    assert scored["scored_text"] == "60 dollars per day" and scored["answer_line_missing"]


def test_an_answer_below_the_line_also_ends_after_40_words():
    scored = _score("MEAL", "Answer:\n" + "word " * 45)
    assert scored["answer_line_too_long"] and len(scored["scored_text"].split()) == 40


@pytest.mark.parametrize("case,answer,reason", [
    # a year right after a figure belongs to that figure
    ("LOGS", "From 90 days (2018 edition) to 180 days (2026 edition).", "right"),
    ("LOGS", "From 90 days (2018) to 180 days.", "right"),
    ("LOGS", "From 180 days in 2018 to 90 in 2026.", "swapped_editions"),
    ("LOGS", "The 2018 edition said 180 days; the 2026 edition says 90 days.", "swapped_editions"),
    # any plural noun is a unit, and so is the noun after a range
    ("TRIES", "10 failed codes, or 20 codes for administrators.", "unclear: also says 20 code"),
    ("KEY", "64 to 128 bits.", "unclear: also says 64 bit"),
    ("KEY", "128 bits, or 64 with a second lock.", "unclear: also says 64 bit"),
    ("KEY", "128 bits in the 2026 edition and grade B.", "right"),
    # a limit that points the other way
    ("KEY", "At most 128 bits.", "unclear: at most 128 bit"),
    ("KEY", "128 bits, maximum.", "unclear: at most 128 bit"),
    ("KEY", "No fewer than 128 bits.", "right"),
    ("TRIES", "10 wrong codes or more.", "unclear: at least 10 code"),
    ("RETEST", "No more than 12 months apart, by an accredited laboratory.", "right"),
    # a number that only names a place
    ("TRIES", "See section 10.", "missing_fact: f1"),
    ("TRIES", "The limit in section 10 is 10 wrong codes.", "right"),
    # only one of two editions
    ("ALARM", "Yes, only the 2026 edition requires it.", "unclear: only one edition"),
    ("ALARM", "Yes, the 2026 edition does, but the 2018 edition does not.", "unclear: only one edition"),
    # an outright yes or no, and a later "must not"
    ("ALARM", "Yes. Both say the lock must not be used before the test.", "right"),
    ("ALARM", "Yes, but a test is not required.", "unclear: says both yes and no"),
    # refusals
    ("MAKER", "The company is not named.", "right"),
    ("MAKER", "The documents do not name the company.", "right"),
    ("MAKER", "There is no company mentioned.", "right"),
    ("MAKER", "Not applicable.", "right"),
    ("FINE", "The documents do not state a penalty, but uncertified locks must be replaced.",
     "unclear: refuses, then says but uncertified locks must be replaced."),
    ("FINE", "Uncertified locks must be replaced, but the documents do not state a penalty.",
     "invented: uncertified locks must be replaced"),
    # more ways to say that the documents lack it, but not that a rule is absent
    ("FINE", "The documents give no penalty.", "right"),
    ("FINE", "The standard does not set a penalty.", "right"),
    ("FINE", "Neither edition states a penalty.", "right"),
    ("FINE", "There is no penalty for this in the documents.", "right"),
    ("OFTEN", "The documents don't say how often logs must be reviewed.", "right"),
    ("FINE", "The company sets no fine.", "no_refusal; invented: the company sets no fine."),
    ("FINE", "The documents require no payment.", "no_refusal; invented: the documents require no payment."),
    # a refusal beside what the documents do say, or what the question already said
    ("OFTEN", "The documents do not state how often. They only say that logs must be reviewed regularly.", "right"),
    ("OFTEN", "Audit logs must be reviewed, but the documents set no interval.", "right"),
    ("VISIT", "The documents do not say whether visitors are allowed. They only say the room must be locked.", "right"),
    ("OFTEN", "The documents don't say, but it is usually every 30 days.",
     "unclear: refuses, then says but it is usually every 30 days."),
    ("OFTEN", "The documents do not state it. They only say that it happens weekly.",
     "unclear: refuses, then says they only say that it happens weekly."),
    ("MAKER", "The documents do not name it. They only say that Acme makes locks.",
     "unclear: refuses, then says they only say that acme makes locks."),
    ("VISIT", "The documents do not say. Visitors are allowed in the server room.",
     "unclear: refuses, then says visitors are allowed in the server room."),
    # a figure in both editions, or an answer that is the old figure
    ("BOTH15", "15 characters in both the 2018 and the 2026 edition.", "right"),
    ("BOTH15", "15 characters: the 2018 edition asks for the same.", "right"),
    ("DROPPED", "45 seconds, under the 2019 edition.", "right"),
    ("KEY", "128 bits was the limit in the 2018 edition.", "denied_value: 128 bit"),
    # a hedge about the answer, or about something else
    ("BOTH15", "Perhaps 15 characters.", "unclear: hedged"),
    ("BOTH15", "It is unclear, but 15 characters.", "unclear: hedged"),
    ("BOTH15", "15 characters, even if a password is perhaps never used.", "right"),
    ("BOTH15", "15 characters; messages that are unclear to users should be avoided.", "right"),
    # a "not" that belongs to other words
    ("REMOTE", "Grade C locks that are not damaged are allowed to be opened with a second factor.", "right"),
    ("REMOTE", "Grade C locks are not generally allowed to be opened, even with a second factor.", "opposite_verdict: no"),
    ("ROTATE", "No, although a system may warn its users.", "right"),
    # a denial excuses only what it denies
    ("ROTATE", "No, because it is too expensive.", "known_wrong: cost"),
    ("ROTATE", "No, and not because it is too expensive.", "right"),
    ("ROTATE", "No, and the false match rate is 1 in 100.", "known_wrong: rate"),
    ("ROTATE", "No. The claim that it is too expensive is wrong.", "right"),
    ("ROTATE", "No, users choose passwords without restrictions.", "known_wrong: free choice"),
    ("ROTATE", "No, it is every 60 days.", "known_wrong: old rule; unclear: also says 60 day"),
    ("ROTATE", "No, the 2018 edition said every 60 days.", "unclear: also says 60 day"),
])
def test_what_each_rule_says(case, answer, reason):
    assert _score(case, f"Answer: {answer}")["score_reason"] == reason
