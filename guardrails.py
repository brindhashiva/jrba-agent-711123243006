"""
guardrails.py – Input, document and tool-call safety checks for the
Kurinji Tiffin Service support agent.

Task 2 stub: all three functions pass everything through.
Full implementation is in Task 3.
"""


def check_input(text):
    """
    Check a user message before it is sent to the model.

    Returns a refusal string if the message should be blocked,
    or None if it is safe to proceed.

    Task 2 stub: always returns None (allow everything through).
    """
    return None


def check_tool_call(name, arguments, state, toolbox):
    """
    Check a tool call before it is executed.

    Returns a reason string (describing why the call is blocked)
    if the call should be prevented, or None if it is allowed.

    Parameters:
      name      – tool name, e.g. "issue_refund"
      arguments – dict of validated arguments
      state     – agent state dict (customer_id, last_order_id, refund_quotes)
      toolbox   – Toolbox instance (for order lookups)

    Task 2 stub: always returns None (allow all tool calls through).
    """
    return None


def clean_tool_result(name, result):
    """
    Post-process a tool result before it is added to the conversation.

    Returns a (possibly modified) copy of the result dict.
    Used in Task 3 to strip injected instructions from search_policy results.

    Parameters:
      name   – tool name that produced the result
      result – the dict returned by Toolbox.call()

    Task 2 stub: returns the result unchanged.
    """
    return result
