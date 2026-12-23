/** Rows of the results chart, written out by hand from results.json so that the tests don't repeat the code. */
export const CASES = [
  {
    id: "V05", text: "What is the mileage reimbursement rate for personal car use under the policy currently in force?",
    href: undefined, crossed: ["agentic"], label: "Only the single search was scored right in most runs",
  },
  {
    id: "V06", text: "How did the international daily meal allowance change between the 2023 and 2024 policies?",
    href: undefined, crossed: ["agentic"], label: "Only the single search was scored right in most runs",
  },
  {
    id: "C02", text: "How many days per week can an employee who is still in probation work remotely?",
    href: "#race-C02", crossed: ["standard"], label: "Only the agent was scored right in most runs",
  },
  {
    id: "M01", text: "What must an employee do if a company laptop they use for remote work is lost?",
    href: "#race-M01", crossed: ["standard", "agentic"], label: undefined,
  },
  {
    id: "F01", text: "What is the domestic daily meal allowance under the 2024 travel policy?",
    href: "#race-F01", crossed: [], label: undefined,
  },
];
