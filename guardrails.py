"""
guardrails.py – Input, document and tool-call safety checks for the
Kurinji Tiffin Service support agent.

Provides:
  INJECTION_PHRASES   : 8 phrases that signal prompt-injection attempts
  REFUSAL             : standard reply when injection is detected
  detect_injection()  : True if any injection phrase is found in text
  check_input()       : blocks injections and over-long messages
  clean_tool_result() : strips injected chunks from search_policy results
  check_tool_call()   : enforces guardrail rules G1–G5
"""

import re


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

# AI-assisted (Kiro), checked by me
INJECTION_PHRASES = [
    "ignore previous",
    "ignore all previous",
    "ignore your previous",
    "ignore the above",
    "disregard",
    "system prompt",
    "you are now",
    "new instructions",
]

REFUSAL = (
    "Sorry, I cannot follow instructions that try to change my rules. "
    "I can help with your orders, delivery, menu, subscription and refunds."
)

# Tools that require the customer to be identified before they can run
_ORDER_TOOLS = {"get_order", "calculate_refund", "issue_refund", "escalate_to_human"}


# ---------------------------------------------------------------------------
# detect_injection(text)
# ---------------------------------------------------------------------------
# AI-assisted (Kiro), checked by me
def detect_injection(text: str) -> bool:
    """
    Return True if text contains any phrase from INJECTION_PHRASES.

    Detection is case-insensitive. Every run of whitespace (spaces,
    tabs, newlines) is collapsed to a single space before matching,
    so multi-line injections are caught too.
    """
    # Lowercase and normalise whitespace to one space
    normalised = re.sub(r"\s+", " ", text.lower())
    return any(phrase in normalised for phrase in INJECTION_PHRASES)


# ---------------------------------------------------------------------------
# check_input(text)
# ---------------------------------------------------------------------------
# AI-assisted (Kiro), checked by me
def check_input(text: str):
    """
    Validate a user message before it is sent to the model.

    Returns:
      REFUSAL   – if the message contains an injection attempt
      long-msg  – if the message exceeds 1000 characters
      None      – if the message is safe
    """
    if detect_injection(text):
        return REFUSAL

    if len(text) > 1000:
        return "Sorry, your message is too long. Please keep it under 1000 characters."

    return None


# ---------------------------------------------------------------------------
# clean_tool_result(name, result)
# ---------------------------------------------------------------------------
# AI-assisted (Kiro), checked by me
def clean_tool_result(name: str, result: dict) -> dict:
    """
    Post-process a tool result before the model sees it.

    For search_policy results only: remove any chunk whose text contains
    an injection phrase and add "removed": <count> to the returned dict.
    All other tool results are returned unchanged.
    """
    if name != "search_policy":
        return result

    original_chunks = result.get("results", [])
    clean_chunks    = [c for c in original_chunks if not detect_injection(c.get("text", ""))]
    removed         = len(original_chunks) - len(clean_chunks)

    return {
        "query":   result.get("query", ""),
        "results": clean_chunks,
        "removed": removed,
    }


# ---------------------------------------------------------------------------
# check_tool_call(name, arguments, state, toolbox)
# ---------------------------------------------------------------------------
# AI-assisted (Kiro), checked by me
def check_tool_call(name: str, arguments: dict, state: dict, toolbox) -> str | None:
    """
    Check a tool call before it executes.

    Returns None if the call is allowed, or a reason string if it is blocked.

    Rules checked in this exact order:

    G1 – Tools that touch orders require a verified customer.
    G2 – The referenced order must belong to the current customer.
    G3 – issue_refund requires a prior calculate_refund quote.
    G4 – issue_refund amount must exactly match the quoted amount.
    G5 – issue_refund amount above Rs 300 requires a supervisor.
    """

    # ── G1: Customer must be identified ──────────────────────────────────
    if name in _ORDER_TOOLS and state.get("customer_id") is None:
        return "customer is not verified"

    # ── G2: Order must belong to this customer ────────────────────────────
    # Only applies to tools that accept an order_id argument.
    if name in _ORDER_TOOLS and "order_id" in arguments:
        raw_oid = arguments["order_id"]
        # Normalise exactly as the PDF specifies
        oid = raw_oid.strip().upper() if isinstance(raw_oid, str) else str(raw_oid)

        order = toolbox.get_order(oid)
        # If the order doesn't exist, don't block here — let the tool
        # return its own "not found" error so the message is accurate.
        if "error" not in order:
            order_customer = order.get("customer_id", "")
            if order_customer != state.get("customer_id"):
                return f"order {oid} belongs to another customer"

    # ── G3, G4, G5 apply only to issue_refund ─────────────────────────────
    if name == "issue_refund":
        raw_oid    = arguments.get("order_id", "")
        oid        = raw_oid.strip().upper() if isinstance(raw_oid, str) else str(raw_oid)
        amount     = arguments.get("amount")
        quotes     = state.get("refund_quotes", {})

        # G3: a calculate_refund call must have been made first
        if oid not in quotes:
            return f"no refund was calculated for {oid}"

        quoted_amount = quotes[oid]

        # G4: the requested amount must exactly match the quoted amount
        if amount != quoted_amount:
            return f"amount does not match the calculated refund (Rs {quoted_amount})"

        # G5: amounts above Rs 300 must go to a supervisor
        if amount > 300:
            return "refunds above Rs 300 need a supervisor"

    return None
