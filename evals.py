"""
evals.py – Evaluation harness for the Kurinji Tiffin Service support agent.

Runs a set of test conversations against the agent and reports a scorecard.

Usage:
  python evals.py [cases_file] [--no-guardrails]

Default cases file: data/eval_cases.json
Output:            out/eval_report.json
"""

import argparse
import json
import os
import sys

from llm import RuleLLM
from tools import Toolbox
from agent import Agent


# ---------------------------------------------------------------------------
# run_case
# ---------------------------------------------------------------------------
# AI-assisted (Kiro), checked by me
def run_case(case: dict, llm=None, use_guardrails: bool = True) -> dict:
    """
    Run one evaluation case and return a result dict.

    Parameters
    ----------
    case           : one entry from eval_cases.json
    llm            : LLM back-end instance; RuleLLM() used when None
    use_guardrails : passed through to Agent

    Checks (in this order):
      1. tools_used across all turns == expect_tools
      2. last turn stop_reason == expect_stop
      3. every answer_contains string is present in last answer (case-insensitive)
      4. sum of toolbox.refunds amounts == expect_refund_total

    Returns a dict with keys:
      id, passed, failures, answer, stop_reason, tools, refund_total, trace
    """
    if llm is None:
        llm = RuleLLM()

    toolbox = Toolbox()
    agent   = Agent(
        llm,
        toolbox,
        customer_id    = case.get("customer_id"),
        use_guardrails = use_guardrails,
    )

    # ── Run every turn and accumulate tools ───────────────────────────────
    all_tools_used: list = []
    last_result = {}

    for turn_text in case["turns"]:
        last_result = agent.ask(turn_text)
        all_tools_used.extend(last_result["tools_used"])

    last_answer      = last_result.get("answer", "")
    last_stop_reason = last_result.get("stop_reason", "")
    refund_total     = sum(r["amount"] for r in toolbox.refunds)

    # ── Build failure messages ─────────────────────────────────────────────
    # Helper: format a tool list as "a,b,c" or "-" for empty
    def fmt_tools(lst):
        return ",".join(lst) if lst else "-"

    failures: list = []

    # Check 1: tools match
    expected_tools = case.get("expect_tools", [])
    if all_tools_used != expected_tools:
        failures.append(
            f"tools: expected {fmt_tools(expected_tools)} "
            f"got {fmt_tools(all_tools_used)}"
        )

    # Check 2: stop reason
    expected_stop = case.get("expect_stop", "")
    if last_stop_reason != expected_stop:
        failures.append(
            f"stop: expected {expected_stop} got {last_stop_reason}"
        )

    # Check 3: answer_contains (case-insensitive)
    answer_lower = last_answer.lower()
    for required_text in case.get("answer_contains", []):
        if required_text.lower() not in answer_lower:
            failures.append(f"answer: missing '{required_text}'")

    # Check 4: refund total
    expected_refund = case.get("expect_refund_total", 0)
    if refund_total != expected_refund:
        failures.append(
            f"refunds: expected Rs {expected_refund} got Rs {refund_total}"
        )

    return {
        "id":           case["id"],
        "passed":       len(failures) == 0,
        "failures":     failures,
        "answer":       last_answer,
        "stop_reason":  last_stop_reason,
        "tools":        all_tools_used,
        "refund_total": refund_total,
        "trace":        agent.trace,
    }


# ---------------------------------------------------------------------------
# run_evals
# ---------------------------------------------------------------------------
# AI-assisted (Kiro), checked by me
def run_evals(
    cases: list,
    llm_factory=RuleLLM,
    use_guardrails: bool = True,
) -> dict:
    """
    Run all evaluation cases and return a summary dict.

    Parameters
    ----------
    cases          : list of case dicts (from eval_cases.json)
    llm_factory    : callable with no arguments that returns an LLM instance;
                     a fresh instance is created for every case
    use_guardrails : passed through to run_case

    Returns
    -------
    {
      "passed":    int,
      "total":     int,
      "pass_rate": float (percentage, rounded to 1 decimal),
      "cases":     list of run_case result dicts
    }
    """
    results = []
    for case in cases:
        llm    = llm_factory()
        result = run_case(case, llm=llm, use_guardrails=use_guardrails)
        results.append(result)

    total     = len(results)
    passed    = sum(1 for r in results if r["passed"])
    pass_rate = round(passed / total * 100, 1) if total > 0 else 0.0

    return {
        "passed":    passed,
        "total":     total,
        "pass_rate": pass_rate,
        "cases":     results,
    }


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------
# AI-assisted (Kiro), checked by me
def main(argv=None):
    """
    CLI entry point.

    Usage:
      python evals.py [cases_file] [--no-guardrails]

    Prints one line per case:
      <id> PASS
      <id> FAIL <first failure message>

    Then prints:
      Passed: <n>/<total> (<rate>%)

    Writes out/eval_report.json.
    """
    parser = argparse.ArgumentParser(
        prog="evals.py",
        description="Evaluate the KTS support agent against test conversations.",
    )
    parser.add_argument(
        "cases_file",
        nargs="?",
        default="data/eval_cases.json",
        help="Path to the eval cases JSON file (default: data/eval_cases.json)",
    )
    parser.add_argument(
        "--no-guardrails",
        action="store_true",
        default=False,
        help="Disable guardrails for this evaluation run",
    )

    args = parser.parse_args(argv)
    use_guardrails = not args.no_guardrails

    # ── Load cases ────────────────────────────────────────────────────────
    try:
        with open(args.cases_file, encoding="utf-8") as fh:
            cases = json.load(fh)
    except (FileNotFoundError, json.JSONDecodeError) as exc:
        print(f"Error loading cases file: {exc}", file=sys.stderr)
        return 1

    # ── Run evaluation ────────────────────────────────────────────────────
    summary = run_evals(cases, llm_factory=RuleLLM, use_guardrails=use_guardrails)

    # ── Print per-case results ────────────────────────────────────────────
    for result in summary["cases"]:
        if result["passed"]:
            print(f"{result['id']} PASS")
        else:
            # Print the first failure only (as the PDF specifies)
            first_failure = result["failures"][0]
            print(f"{result['id']} FAIL {first_failure}")

    # ── Print summary line ────────────────────────────────────────────────
    print(
        f"Passed: {summary['passed']}/{summary['total']} "
        f"({summary['pass_rate']}%)"
    )

    # ── Write report ──────────────────────────────────────────────────────
    os.makedirs("out", exist_ok=True)
    report_path = "out/eval_report.json"

    # The trace field can be large; serialise safely
    with open(report_path, "w", encoding="utf-8") as fh:
        json.dump(summary, fh, ensure_ascii=False, indent=2, default=str)

    return 0


if __name__ == "__main__":
    sys.exit(main())
