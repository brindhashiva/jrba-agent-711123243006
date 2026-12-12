"""Helper functions for the Kurinji support agent.
Written by the previous developer - has bugs."""
import json
import math
import re


# AI-assisted (Kiro), checked by me
def parse_tool_call(text):
    """Read a tool call that a model wrote as text, for example:
    Action: {"name": "get_order", "arguments": {"order_id": "KTS1004"}}
    (it may be inside ```json fences).
    Return (name, arguments), or None if the text has no JSON object."""
    start = text.find("{")
    if start == -1:
        return None

    # Walk forward from start, tracking brace depth to find the matching
    # closing brace.  text.find("}") would stop at the FIRST "}", which
    # is wrong for nested objects like {"arguments": {"order_id": "KTS1004"}}.
    depth = 0
    end = -1
    for i in range(start, len(text)):
        if text[i] == "{":
            depth += 1
        elif text[i] == "}":
            depth -= 1
            if depth == 0:
                end = i
                break

    if end == -1:
        return None

    try:
        data = json.loads(text[start:end + 1])
    except (json.JSONDecodeError, ValueError):
        return None

    if "name" not in data:
        return None

    return data["name"], data.get("arguments", {})


# AI-assisted (Kiro), checked by me
def trim_history(messages, max_messages):
    """Keep the system message (always messages[0]) plus the newest
    messages - max_messages in total."""
    if not messages:
        return []
    # Always keep the system message (messages[0]).
    # Fill the remaining slots with the newest messages from messages[1:].
    # messages[-max_messages:] would drop the system message, which is the bug.
    system  = [messages[0]]
    rest    = messages[1:]
    keep    = max(0, max_messages - 1)
    return system + rest[-keep:] if keep > 0 else system


# AI-assisted (Kiro), checked by me
def should_stop(step, max_steps, response):
    """True when the agent must stop: the response has no tool calls
    (key missing or list empty), or step has reached max_steps."""
    if not response.get("tool_calls"):
        return True
    return step >= max_steps


# AI-assisted (Kiro), checked by me
def is_repeated_call(previous, current):
    """True if current calls the same tool with the same arguments
    as previous. previous may be None."""
    if previous is None:
        return False
    return (previous["name"] == current["name"] and
            previous.get("arguments") == current.get("arguments"))


# AI-assisted (Kiro), checked by me
def estimate_tokens(text):
    """Rough token count used for cost limits:
    number of characters / 4, rounded UP. Empty text is 0."""
    return math.ceil(len(text) / 4)


def redact_phone(text):
    """Hide 10-digit Indian mobile numbers (first digit 6-9) except the
    last 4 digits: 9876543210 -> XXXXXX3210."""
    return re.sub(r"\b[6-9]\d{9}\b", lambda m: "XXXXXX" + m.group(0)[-4:], text)
