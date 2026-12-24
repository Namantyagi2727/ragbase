const onlySearch = "Only the single search was scored right in most runs";

/** Rows of the results chart, written out by hand from the first reading, the second reading and the keyword check in
 *  evals/published/, so that the tests don't repeat the code. `notes` has the single search's first, then the agent's. */
export const CASES = [
  {
    id: "V05", text: "What is the mileage reimbursement rate for personal car use under the policy currently in force?",
    href: undefined, crossed: ["agentic"], label: onlySearch, notes: [undefined, undefined],
  },
  {
    id: "V03", text: "How did the flight length that allows business class change between the two travel policies?",
    href: undefined, crossed: ["agentic"], label: onlySearch,
    notes: [undefined, "Both readings: 3 wrong. Keyword check: 3 right."],
  },
  {
    id: "V04", text: "How did the deadline for submitting expense reports change between 2023 and 2024?",
    href: undefined, crossed: ["agentic"], label: onlySearch,
    notes: [undefined, "First reading: 1 right, 2 partly right. Second reading: 3 right. Keyword check: 3 right."],
  },
  {
    id: "C02", text: "How many days per week can an employee who is still in probation work remotely?",
    href: "#race-C02", crossed: ["standard", "agentic"], label: undefined,
    notes: [undefined, "Both readings: 2 partly right, 1 wrong. Keyword check: 2 right, 1 wrong."],
  },
  {
    id: "FP01", text: "Why did the 2024 travel policy reduce the domestic meal allowance?",
    href: "#race-FP01", crossed: ["standard", "agentic"], label: undefined,
    notes: ["Both readings: 3 partly right. Keyword check: 3 wrong.", "Both readings: 2 partly right, 1 wrong. Keyword check: 3 wrong."],
  },
  {
    id: "M01", text: "What must an employee do if a company laptop they use for remote work is lost?",
    href: "#race-M01", crossed: [], label: undefined,
    notes: ["Both readings: 3 right. Keyword check: 3 wrong.", "Both readings: 3 right. Keyword check: 3 wrong."],
  },
  {
    id: "F01", text: "What is the domestic daily meal allowance under the 2024 travel policy?",
    href: "#race-F01", crossed: [], label: undefined, notes: [undefined, undefined],
  },
];
