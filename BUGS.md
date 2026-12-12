# BUGS.md – Agent Helper Bug Fix Log

Six bugs were found in `agent_utils.py`. Each bug was fixed in its own Git commit with a message beginning `Fix:`. The table below lists all six bugs in fix order.

| # | Function | What goes wrong | Cause in the code | Fix | How I found it |
|---|---|---|---|---|---|
| 1 | `parse_tool_call` | Raises `JSONDecodeError` when the tool call has nested arguments, e.g. `{"name": "get_order", "arguments": {"order_id": "KTS1004"}}` | `text.find("}")` returns the position of the **first** `}` in the string. For nested JSON, the first `}` closes the inner dict, so `json.loads` receives a truncated, invalid string. | Walk forward from the opening `{` with a brace-depth counter. When depth returns to zero the matching `}` has been found. Wrap `json.loads` in `try/except` and return `None` for invalid JSON. | Running `parse_tool_call('Action: {"name": "get_order", "arguments": {"order_id": "KTS1004"}}')` raised `JSONDecodeError`; the test `test_parse_tool_call_nested_arguments` caught this. Commit `be9d9f7`. |
| 2 | `trim_history` | The system message (always `messages[0]`) is dropped when the conversation is longer than `max_messages`. | `return messages[-max_messages:]` slices from the tail only, without anchoring the system message at index 0. | Keep `messages[0]` unconditionally, then append the newest `max_messages - 1` items from `messages[1:]`. | The test `test_trim_history_keeps_system_message` confirmed that after trimming, `result[0]["role"]` was `"user"` instead of `"system"`. Commit `cb192d7`. |
| 3 | `should_stop` | Raises `KeyError` when the LLM response dict has no `"tool_calls"` key (e.g. a final-answer response like `{"content": "Done"}`). | `response["tool_calls"]` uses direct key indexing, which raises `KeyError` when the key is absent. | Change to `response.get("tool_calls")`, which returns `None` for a missing key. `not None` is `True`, so the function correctly stops. | The test `test_should_stop_missing_key_no_error` called `should_stop(2, 6, {"content": "Hi"})` and caught the `KeyError`. Commit `96b71b3`. |
| 4 | `should_stop` | Does not stop the agent when `step` equals `max_steps`; it only stops when `step` exceeds `max_steps`. This allows one extra LLM call beyond the safety limit. | `return step > max_steps` uses strict greater-than. When `step == max_steps` the condition is `False` and the loop continues. | Change `>` to `>=` so the agent stops when the step count reaches the limit. | The test `test_should_stop_at_max_steps` asserted `should_stop(6, 6, response_with_calls) is True` and found `False`. Commit `b9074d5`. |
| 5 | `is_repeated_call` | Returns `True` for two calls with the same tool name but **different** arguments, incorrectly triggering loop detection. | `return previous["name"] == current["name"]` only compares tool names. Arguments are ignored. | Add an `and previous.get("arguments") == current.get("arguments")` condition so both name and arguments must match. | The test `test_is_repeated_call_same_name_different_args` called `is_repeated_call({"name":"get_order","arguments":{"order_id":"KTS1004"}}, {"name":"get_order","arguments":{"order_id":"KTS1013"}})` and expected `False` but got `True`. Commit `6d5f44f`. |
| 6 | `estimate_tokens` | Returns the wrong (too low) token count for inputs whose length is not a multiple of 4. For example, 5 characters returns 1 instead of 2. | `return len(text) // 4` uses floor division. The docstring says "rounded UP", which requires ceiling division. | Add `import math` and change the return to `math.ceil(len(text) / 4)`. | The test `test_estimate_tokens_rounds_up` asserted `estimate_tokens("abcde") == 2` and found `1`. Commit `eed3bc2`. |

## Git commit summary

All six fixes are in separate commits, in the order listed above:

| Commit | Message |
|---|---|
| `be9d9f7` | Fix nested JSON parsing in parse\_tool\_call |
| `cb192d7` | Fix system message preservation in trim\_history |
| `96b71b3` | Fix missing tool\_calls handling in should\_stop |
| `b9074d5` | Fix max steps boundary in should\_stop |
| `6d5f44f` | Fix repeated tool call argument comparison |
| `eed3bc2` | Fix token estimation rounding |

The original buggy file was committed first as `f9824d5 Add starter agent_utils.py (with bugs)`.
