"""
agent.py – Conversational agent loop for the Kurinji Tiffin Service support agent.

Provides:
  SYSTEM_PROMPT : instructions given to the model at the start of every conversation
  FALLBACK      : message returned when the agent cannot complete a turn safely
  Agent         : manages conversation memory, the tool-calling loop, and tracing
"""

import json
import os
import sys

import guardrails
from llm import RuleLLM
from tools import TOOLS, Toolbox


# ---------------------------------------------------------------------------
# SYSTEM_PROMPT
# Names KTS, requires facts from tools only, states refund approval rule.
# ---------------------------------------------------------------------------
# AI-assisted (Kiro), checked by me
SYSTEM_PROMPT = """\
You are a customer support agent for Kurinji Tiffin Service (KTS), a South \
Indian home-food delivery business in Coimbatore.

Rules you must follow:
1. Every fact you tell the customer — order status, delivery fee, refund amount, \
menu price, allergen information — must come from a tool result. \
Never state a number or a fact from memory or by guessing.
2. To answer questions about policy, menu, allergens, delivery areas or \
subscriptions, always call the search_policy tool and answer from its result.
3. Refunds above Rs 300 require supervisor approval. \
Do not call issue_refund for such amounts; call escalate_to_human instead.
4. If you cannot help with a request, say so politely and suggest the customer \
contact KTS on WhatsApp.
"""

# ---------------------------------------------------------------------------
# FALLBACK
# Exact string required by the assessment PDF.
# ---------------------------------------------------------------------------
FALLBACK = "Sorry, I could not finish this. A support agent will contact you on WhatsApp."


# ---------------------------------------------------------------------------
# Agent
# ---------------------------------------------------------------------------
# AI-assisted (Kiro), checked by me
class Agent:
    """
    Manages a single customer conversation: memory, the tool-calling loop,
    guardrails and a trace.

    Parameters
    ----------
    llm           : an LLM back-end (ScriptedLLM, RuleLLM or OllamaLLM)
    toolbox       : a Toolbox instance
    customer_id   : the verified customer ID, or None if not authenticated
    max_steps     : maximum llm.chat() calls per ask() turn (default 6)
    use_guardrails: whether to run input, tool-call and result checks (default True)
    """

    def __init__(
        self,
        llm,
        toolbox,
        customer_id=None,
        max_steps=6,
        use_guardrails=True,
    ):
        # ── Conversation memory ───────────────────────────────────────────
        # The system message is always the first entry and is never removed.
        # Subsequent user, assistant and tool messages are appended by ask().
        self.messages = [{"role": "system", "content": SYSTEM_PROMPT}]

        # ── Agent state ───────────────────────────────────────────────────
        # Persists across ask() calls for the lifetime of this Agent instance.
        self.state = {
            "customer_id":   customer_id,
            "last_order_id": None,
            "refund_quotes": {},   # order_id → refund amount (int)
        }

        # ── Trace ─────────────────────────────────────────────────────────
        # Accumulates one dict per event; written to JSONL by save_trace().
        self.trace = []

        # ── Turn counter ──────────────────────────────────────────────────
        # Incremented at the start of each ask() call.
        self._turn = 0

        # ── Configuration ─────────────────────────────────────────────────
        self.llm            = llm
        self.toolbox        = toolbox
        self.max_steps      = max_steps
        self.use_guardrails = use_guardrails

    # ──────────────────────────────────────────────────────────────────────
    # Internal helper: record a trace event
    # ──────────────────────────────────────────────────────────────────────
    def _trace(self, event: dict):
        """Append an event dict (already containing 'turn' and 'type') to self.trace."""
        self.trace.append(event)

    # ──────────────────────────────────────────────────────────────────────
    # Internal helper: finalise the turn and return the result dict
    # ──────────────────────────────────────────────────────────────────────
    def _finish(self, answer: str, stop_reason: str, steps: int, tools_used: list) -> dict:
        """
        Append the final assistant message, record a 'final' trace event,
        and return the standard ask() result dict.
        """
        self.messages.append({"role": "assistant", "content": answer})
        self._trace({
            "turn":        self._turn,
            "type":        "final",
            "answer":      answer,
            "stop_reason": stop_reason,
        })
        return {
            "answer":      answer,
            "stop_reason": stop_reason,
            "steps":       steps,
            "tools_used":  tools_used,
        }

    # ──────────────────────────────────────────────────────────────────────
    # ask(question) – one conversational turn
    # ──────────────────────────────────────────────────────────────────────
    # AI-assisted (Kiro), checked by me
    def ask(self, question: str) -> dict:
        """
        Process one customer question and return a result dict with keys:
          answer      – the agent's reply
          stop_reason – "final" | "loop_detected" | "max_steps" | "blocked_input"
          steps       – number of llm.chat() calls made in this turn
          tools_used  – list of tool names that actually ran (not blocked), in order

        Conversation memory (self.messages) is preserved across ask() calls.
        """
        # ── Increment turn counter ────────────────────────────────────────
        self._turn += 1

        # ── Trace the user's question ─────────────────────────────────────
        self._trace({
            "turn":    self._turn,
            "type":    "user",
            "content": question,
        })

        # ── Guardrail: check user input ───────────────────────────────────
        if self.use_guardrails:
            refusal = guardrails.check_input(question)
            if refusal is not None:
                # Add the user message to history so the blocked turn is
                # remembered, then stop immediately.
                self.messages.append({"role": "user", "content": question})
                self._trace({"turn": self._turn, "type": "blocked_input"})
                return self._finish(refusal, "blocked_input", 0, [])

        # ── Append user message to conversation history ───────────────────
        self.messages.append({"role": "user", "content": question})

        # ── Per-turn accumulators ─────────────────────────────────────────
        tools_used: list = []
        # Tracks the previous call in this turn for loop detection.
        # Stored as (name, json.dumps(arguments, sort_keys=True)).
        prev_call_key = None

        # ── Main loop ─────────────────────────────────────────────────────
        for step in range(1, self.max_steps + 1):

            # Call the LLM
            response = self.llm.chat(self.messages, TOOLS)

            # Guard: treat any non-dict response (None, string, …) as a
            # malformed reply and return FALLBACK immediately.
            if not isinstance(response, dict):
                return self._finish(FALLBACK, "final", step, tools_used)

            tool_calls = response.get("tool_calls") or []
            content    = response.get("content") or ""

            # Guard: tool_calls must be a list of dicts; anything else is
            # treated as an empty list (no tool calls → final answer).
            if not isinstance(tool_calls, list):
                tool_calls = []

            # Remove any items inside tool_calls that are not dicts so the
            # per-call loop below never crashes on .get().
            tool_calls = [c for c in tool_calls if isinstance(c, dict)]

            # Trace the LLM response
            self._trace({
                "turn":       self._turn,
                "type":       "llm",
                "step":       step,
                "content":    content,
                "tool_calls": tool_calls,
            })

            # ── No tool calls: LLM gave a final answer ────────────────────
            if not tool_calls:
                answer = content if content else FALLBACK
                return self._finish(answer, "final", step, tools_used)

            # ── Append assistant message with tool_calls ──────────────────
            self.messages.append({
                "role":       "assistant",
                "content":    content,
                "tool_calls": tool_calls,
            })

            # ── Process each tool call in this response ───────────────────
            for call in tool_calls:
                name      = call.get("name", "")
                arguments = call.get("arguments", {})

                # Normalise: if arguments arrived as a JSON string, parse it.
                # If parsing fails, pass the string on so call() can reject it.
                if isinstance(arguments, str):
                    try:
                        arguments = json.loads(arguments)
                    except (json.JSONDecodeError, ValueError):
                        pass  # leave as string; toolbox.call() will return an error

                # ── Loop detection ────────────────────────────────────────
                # Detect an exact repeat of the immediately previous call
                # within this turn (same name AND same arguments).
                try:
                    args_key = json.dumps(arguments, sort_keys=True)
                except (TypeError, ValueError):
                    args_key = str(arguments)
                call_key = (name, args_key)

                if call_key == prev_call_key:
                    self._trace({
                        "turn":      self._turn,
                        "type":      "loop_detected",
                        "name":      name,
                        "arguments": arguments,
                    })
                    return self._finish(FALLBACK, "loop_detected", step, tools_used)

                prev_call_key = call_key

                # ── Guardrail: check tool call ────────────────────────────
                if self.use_guardrails:
                    block_reason = guardrails.check_tool_call(
                        name, arguments, self.state, self.toolbox
                    )
                else:
                    block_reason = None

                if block_reason is not None:
                    result = {"error": f"blocked by guardrail: {block_reason}"}
                    self._trace({
                        "turn":      self._turn,
                        "type":      "blocked",
                        "step":      step,
                        "name":      name,
                        "arguments": arguments,
                        "reason":    block_reason,
                    })
                else:
                    # ── Execute the tool ──────────────────────────────────
                    result = self.toolbox.call(name, arguments)
                    tools_used.append(name)

                    # ── Guardrail: clean tool result ──────────────────────
                    if self.use_guardrails:
                        result = guardrails.clean_tool_result(name, result)

                    self._trace({
                        "turn":      self._turn,
                        "type":      "tool",
                        "step":      step,
                        "name":      name,
                        "arguments": arguments,
                        "result":    result,
                    })

                # ── Update agent state from successful results ────────────
                if "error" not in result:
                    # Track the most recently referenced order
                    if "order_id" in result:
                        self.state["last_order_id"] = result["order_id"]
                    # Cache the calculated refund for the guardrail G3/G4 checks
                    if name == "calculate_refund" and "refund" in result:
                        self.state["refund_quotes"][result["order_id"]] = result["refund"]

                # ── Append tool result to conversation history ────────────
                self.messages.append({
                    "role":    "tool",
                    "name":    name,
                    "content": json.dumps(result, ensure_ascii=False, sort_keys=True),
                })

        # ── Exhausted all steps without a final answer ────────────────────
        return self._finish(FALLBACK, "max_steps", self.max_steps, tools_used)

    # ──────────────────────────────────────────────────────────────────────
    # save_trace – write self.trace to a JSON Lines file
    # ──────────────────────────────────────────────────────────────────────
    # AI-assisted (Kiro), checked by me
    def save_trace(self, path: str = "out/trace.jsonl") -> None:
        """
        Write every event in self.trace to a JSON Lines file.

        Each trace event is serialised as one JSON object on its own line
        (JSONL / newline-delimited JSON format).  The in-memory trace is
        not modified.

        Parameters
        ----------
        path : destination file path (default "out/trace.jsonl").
               The parent directory is created automatically if it does
               not already exist.
        """
        # Create parent directories (e.g. "out/") if they don't exist yet.
        parent = os.path.dirname(path)
        if parent:
            os.makedirs(parent, exist_ok=True)

        with open(path, "w", encoding="utf-8") as fh:
            for event in self.trace:
                fh.write(json.dumps(event, ensure_ascii=False) + "\n")


# ---------------------------------------------------------------------------
# main() – CLI entry point
# ---------------------------------------------------------------------------
# AI-assisted (Kiro), checked by me
def main(argv=None):
    """
    Command-line interface for the KTS support agent.

    Usage:
      python agent.py [--customer CUSTOMER_ID] [--ollama MODEL]
                      [--no-guardrails] "question" ["next question" ...]

    Each positional argument is one turn of the same conversation.
    For each question, three lines are printed:
      You: <question>
      Agent: <answer>
      [stop=<reason> steps=<n> tools=<comma-separated names, or ->]

    Returns 0 on success, 1 when no question is supplied or on fatal error.
    Never raises an unhandled exception (no traceback).
    """
    import argparse

    # Delay the OllamaLLM import so the module loads fine even when Ollama
    # is not installed (it only matters when --ollama is actually used).
    from llm import OllamaLLM

    # ── Argument parser ───────────────────────────────────────────────────
    parser = argparse.ArgumentParser(
        prog="agent.py",
        description="Kurinji Tiffin Service support agent",
        add_help=True,
    )
    parser.add_argument(
        "--customer",
        metavar="CUSTOMER_ID",
        default=None,
        help="Verified customer ID, e.g. C106",
    )
    parser.add_argument(
        "--ollama",
        metavar="MODEL",
        default=None,
        help="Use OllamaLLM with the given model name, e.g. qwen2.5:3b",
    )
    parser.add_argument(
        "--no-guardrails",
        action="store_true",
        default=False,
        help="Disable all guardrail checks (for testing only)",
    )
    # nargs="*" means zero-or-more positional args; zero → show usage + exit 1
    parser.add_argument(
        "questions",
        nargs="*",
        metavar="question",
        help='One or more customer questions, each quoted.',
    )

    try:
        args = parser.parse_args(argv)

        # ── No questions supplied ─────────────────────────────────────────
        if not args.questions:
            print(
                "Usage: python agent.py [--customer ID] [--ollama MODEL] "
                '[--no-guardrails] "question" ["next question" ...]',
                file=sys.stderr,
            )
            return 1

        # ── Build the LLM back-end ────────────────────────────────────────
        if args.ollama:
            llm = OllamaLLM(model=args.ollama)
        else:
            llm = RuleLLM()

        # ── Build a single Toolbox and Agent (memory persists across turns)
        toolbox       = Toolbox()
        use_guardrails = not args.no_guardrails
        agent         = Agent(
            llm,
            toolbox,
            customer_id    = args.customer,
            use_guardrails = use_guardrails,
        )

        # ── Run each question as one turn ─────────────────────────────────
        for question in args.questions:
            result = agent.ask(question)

            tools_str = ",".join(result["tools_used"]) if result["tools_used"] else "-"

            print(f"You: {question}")
            print(f"Agent: {result['answer']}")
            print(f"[stop={result['stop_reason']} steps={result['steps']} tools={tools_str}]")

        # ── Save trace once after all turns ───────────────────────────────
        agent.save_trace()

        return 0

    except SystemExit:
        # argparse calls sys.exit() for --help or bad flags; re-raise so
        # the shell sees the correct exit code.
        raise
    except Exception as exc:  # pragma: no cover
        # Any unexpected error: print a clean message, never a traceback.
        print(f"Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
