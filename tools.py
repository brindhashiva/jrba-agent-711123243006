"""
tools.py – Tool definitions and the Toolbox class for the Kurinji Tiffin Service agent.

TOOLS   : list of 6 tool schemas in standard function-calling format
           (compatible with OpenAI, Ollama and llm.py's OllamaLLM).
Toolbox : loads KTS data, provides one method per tool, and validates
          calls through call() (call() implemented separately).
"""

import csv
import json
import os

from rag import PolicySearch, tokenize

# AI-assisted (Kiro), checked by me
# ---------------------------------------------------------------------------
# QUERY_SYNONYMS – token-level synonym expansion for search_policy queries.
#
# BM25 has no stemming: "price" (a common query word) matches 0 chunks because
# KTS documents use "cost", "costs", "rupees", "rupee" instead.  Expanding
# recognised synonyms at query time lets BM25 score chunks that contain the
# semantically equivalent forms.
#
# This dict is applied only inside Toolbox.search_policy(), NOT inside
# PolicySearch.search() itself.  This keeps the raw BM25 scores (and the
# existing regression test for the allergens wrong-chunk example) unchanged.
# ---------------------------------------------------------------------------
QUERY_SYNONYMS: dict[str, list[str]] = {
    "price":  ["cost", "costs", "rupees", "rupee"],
    "prices": ["cost", "costs", "rupees", "rupee"],
    "cost":   ["price", "prices", "costs", "rupees", "rupee"],
    "costs":  ["price", "prices", "cost",  "rupees", "rupee"],
    "rupee":  ["price", "prices", "cost",  "costs"],
    "rupees": ["price", "prices", "cost",  "costs"],
}


def _expand_query(query: str) -> str:
    """Return query with synonym tokens appended for any recognised token.

    Only tokens present in QUERY_SYNONYMS are expanded; queries that contain
    none of those tokens are returned unchanged (no cost to other queries).
    The original query wording is preserved as a prefix so the original tokens
    still contribute their normal BM25 scores.
    """
    extra = [syn for tok in tokenize(query) for syn in QUERY_SYNONYMS.get(tok, [])]
    if not extra:
        return query
    return query + " " + " ".join(extra)

# AI-assisted (Kiro), checked by me
# ---------------------------------------------------------------------------
# TOOLS – 6 tool definitions in standard function-calling format
#
# Schema shape required by the assessment and expected by OllamaLLM:
#
#   {
#     "type": "function",
#     "function": {
#       "name":        "<tool_name>",
#       "description": "<what it does>",
#       "parameters": {
#         "type": "object",
#         "properties": {
#           "<arg>": {
#             "type":        "string" | "integer",
#             "description": "<what the argument means>",
#             ["enum": [...]]          ← only where specified
#           },
#           ...
#         },
#         "required": ["<arg1>", ...]
#       }
#     }
#   }
# ---------------------------------------------------------------------------

TOOLS = [
    # 1. get_order ─────────────────────────────────────────────────────────
    {
        "type": "function",
        "function": {
            "name": "get_order",
            "description": (
                "Look up one order by its order ID. "
                "Returns the items, amount, payment method, status, "
                "promised delivery time, actual delivered time and how "
                "many minutes late (or early) the delivery was."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "order_id": {
                        "type": "string",
                        "description": "Order ID such as KTS1004.",
                    },
                },
                "required": ["order_id"],
            },
        },
    },

    # 2. check_pincode ─────────────────────────────────────────────────────
    {
        "type": "function",
        "function": {
            "name": "check_pincode",
            "description": (
                "Check whether Kurinji Tiffin Service delivers to a given "
                "6-digit pincode, and return the delivery fee if it does."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "pincode": {
                        "type": "string",
                        "description": (
                            "6-digit Indian postal pincode, e.g. 641004."
                        ),
                    },
                },
                "required": ["pincode"],
            },
        },
    },

    # 3. search_policy ─────────────────────────────────────────────────────
    {
        "type": "function",
        "function": {
            "name": "search_policy",
            "description": (
                "Search the KTS policy documents (menu, refund rules, "
                "delivery areas, allergens, subscriptions, contact and "
                "customer reviews) using BM25 and return the top 3 most "
                "relevant paragraphs. Use this for any question about "
                "policy, menu prices, allergens, opening hours or "
                "subscription rules."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": (
                            "Natural-language question to search for in "
                            "the policy documents, e.g. "
                            "'Is there peanut in the chutney?'"
                        ),
                    },
                },
                "required": ["query"],
            },
        },
    },

    # 4. calculate_refund ──────────────────────────────────────────────────
    {
        "type": "function",
        "function": {
            "name": "calculate_refund",
            "description": (
                "Calculate the refund amount for a delivered order based "
                "on KTS refund policy. Returns the refund percentage, "
                "refund amount in rupees and whether supervisor approval "
                "is needed (refund > Rs 300). "
                "Only call this for orders with status 'Delivered'."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "order_id": {
                        "type": "string",
                        "description": "Order ID to calculate the refund for, e.g. KTS1004.",
                    },
                    "reason": {
                        "type": "string",
                        "description": (
                            "Reason for the refund request: "
                            "'late' for late delivery, "
                            "'quality' for cold, stale or spoilt food, "
                            "'wrong_item' for a wrong or missing item."
                        ),
                        "enum": ["late", "quality", "wrong_item"],
                    },
                },
                "required": ["order_id", "reason"],
            },
        },
    },

    # 5. issue_refund ──────────────────────────────────────────────────────
    {
        "type": "function",
        "function": {
            "name": "issue_refund",
            "description": (
                "Issue a refund for a delivered order. "
                "The amount must exactly match the value returned by "
                "calculate_refund. "
                "Do NOT call this for refunds above Rs 300 — use "
                "escalate_to_human instead."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "order_id": {
                        "type": "string",
                        "description": "Order ID to refund, e.g. KTS1013.",
                    },
                    "amount": {
                        "type": "integer",
                        "description": (
                            "Refund amount in rupees (whole number). "
                            "Must match the value from calculate_refund."
                        ),
                    },
                },
                "required": ["order_id", "amount"],
            },
        },
    },

    # 6. escalate_to_human ─────────────────────────────────────────────────
    {
        "type": "function",
        "function": {
            "name": "escalate_to_human",
            "description": (
                "Escalate an issue to a human supervisor when the agent "
                "cannot resolve it — for example, refunds above Rs 300, "
                "disputed orders, or anything outside the agent's rules. "
                "Returns a ticket number and an estimated callback time."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "order_id": {
                        "type": "string",
                        "description": "Order ID related to the escalation, e.g. KTS1004.",
                    },
                    "summary": {
                        "type": "string",
                        "description": (
                            "A brief summary of the issue to pass to the "
                            "supervisor, e.g. 'Quality refund of Rs 375 "
                            "needs approval for order KTS1004'."
                        ),
                    },
                },
                "required": ["order_id", "summary"],
            },
        },
    },
]


# ---------------------------------------------------------------------------
# Toolbox – loads KTS data and exposes one method per tool
# ---------------------------------------------------------------------------

# AI-assisted (Kiro), checked by me
class Toolbox:
    """
    Loads orders.csv and zones.csv from data_dir, creates a PolicySearch
    instance from docs_dir, and exposes one method for each of the 6 tools.

    self.orders      : dict  order_id (str, uppercased) → row dict of strings
    self.zones       : dict  pincode  (str)             → row dict of strings
    self.search      : PolicySearch
    self.refunds     : list  of issued-refund dicts (grows with issue_refund)
    self.escalations : list  of escalation dicts   (grows with escalate_to_human)
    """

    def __init__(self, data_dir="data", docs_dir="docs"):
        # ── orders.csv ───────────────────────────────────────────────────
        # Keyed by order_id uppercased; every value is a dict of raw strings.
        self.orders: dict = {}
        orders_path = os.path.join(data_dir, "orders.csv")
        with open(orders_path, encoding="utf-8", newline="") as fh:
            for row in csv.DictReader(fh):
                self.orders[row["order_id"].strip().upper()] = row

        # ── zones.csv ────────────────────────────────────────────────────
        # Keyed by pincode string.
        self.zones: dict = {}
        zones_path = os.path.join(data_dir, "zones.csv")
        with open(zones_path, encoding="utf-8", newline="") as fh:
            for row in csv.DictReader(fh):
                self.zones[row["pincode"].strip()] = row

        # ── policy search ─────────────────────────────────────────────────
        self.search = PolicySearch(docs_dir)

        # ── mutable state ─────────────────────────────────────────────────
        self.refunds: list = []
        self.escalations: list = []

    # ──────────────────────────────────────────────────────────────────────
    # Private helper: parse "HH:MM" → total minutes since midnight (int)
    # Returns None if the string is empty or missing.
    # ──────────────────────────────────────────────────────────────────────
    @staticmethod
    def _hhmm_to_minutes(time_str: str):
        """Convert 'HH:MM' string to integer minutes since midnight, or None."""
        if not time_str or not time_str.strip():
            return None
        parts = time_str.strip().split(":")
        if len(parts) != 2:
            return None
        try:
            return int(parts[0]) * 60 + int(parts[1])
        except ValueError:
            return None

    # ──────────────────────────────────────────────────────────────────────
    # 1. get_order
    # ──────────────────────────────────────────────────────────────────────
    def get_order(self, order_id: str) -> dict:
        """
        Look up one order.

        Returns a dict with:
          order_id       str   – uppercased
          customer_id    str
          items          str
          payment        str
          status         str
          promised_time  str   – e.g. "08:30"
          amount         int
          delivered_time str | None  – None if the order has not been delivered
          late_minutes   int | None  – delivered − promised in minutes
                                       negative = early; None = not delivered

        Error: {"error": "order KTS9999 not found"}
        """
        # Clean and normalise the order_id exactly as the assessment requires
        oid = order_id.strip().upper()
        row = self.orders.get(oid)
        if row is None:
            return {"error": f"order {oid} not found"}

        # delivered_time is an empty string when the order has not arrived
        raw_delivered = row.get("delivered_time", "").strip()
        delivered_time = raw_delivered if raw_delivered else None

        # late_minutes: only computable when the order has been delivered
        late_minutes = None
        if delivered_time is not None:
            promised_min  = self._hhmm_to_minutes(row["promised_time"])
            delivered_min = self._hhmm_to_minutes(delivered_time)
            if promised_min is not None and delivered_min is not None:
                late_minutes = delivered_min - promised_min

        return {
            "order_id":      oid,
            "customer_id":   row["customer_id"].strip(),
            "items":         row["items"].strip(),
            "payment":       row["payment"].strip(),
            "status":        row["status"].strip(),
            "promised_time": row["promised_time"].strip(),
            "amount":        int(row["amount"].strip()),
            "delivered_time": delivered_time,
            "late_minutes":  late_minutes,
        }

    # ──────────────────────────────────────────────────────────────────────
    # 2. check_pincode
    # ──────────────────────────────────────────────────────────────────────
    def check_pincode(self, pincode: str) -> dict:
        """
        Check serviceability for a 6-digit pincode.

        Returns a dict with:
          pincode       str
          area          str | None   – None if pincode not in zones.csv
          serviceable   bool
          delivery_fee  int | None   – None if not serviceable

        Errors:
          {"error": "pincode must have 6 digits"}  – if not exactly 6 digits
        """
        pin = pincode.strip()

        # Validate: must be exactly 6 digits
        if not (len(pin) == 6 and pin.isdigit()):
            return {"error": "pincode must have 6 digits"}

        row = self.zones.get(pin)

        # Pincode exists and is serviceable
        if row is not None:
            is_serviceable = row["serviceable"].strip().lower() == "yes"
            area = row["area"].strip() if row.get("area", "").strip() else None

            if is_serviceable:
                # delivery_fee column is a non-empty integer string for
                # serviceable zones
                fee_str = row.get("delivery_fee", "").strip()
                delivery_fee = int(fee_str) if fee_str else None
            else:
                delivery_fee = None

            return {
                "pincode":      pin,
                "area":         area,
                "serviceable":  is_serviceable,
                "delivery_fee": delivery_fee,
            }

        # Pincode is not in zones.csv at all
        return {
            "pincode":      pin,
            "area":         None,
            "serviceable":  False,
            "delivery_fee": None,
        }

    # ──────────────────────────────────────────────────────────────────────
    # 3. search_policy
    # ──────────────────────────────────────────────────────────────────────
    def search_policy(self, query: str) -> dict:
        """
        Run BM25 search over the KTS policy documents.

        The query is expanded with QUERY_SYNONYMS before scoring so that
        common natural-language price words ("price", "cost") match the
        document vocabulary ("costs", "rupees").  The original query string
        is preserved in the returned dict for display purposes.

        Returns:
          {"query": query, "results": [top-3 chunk dicts from PolicySearch]}
        """
        expanded = _expand_query(query)
        return {
            "query":   query,
            "results": self.search.search(expanded, k=3),
        }

    # ──────────────────────────────────────────────────────────────────────
    # 4. calculate_refund
    # ──────────────────────────────────────────────────────────────────────
    def calculate_refund(self, order_id: str, reason: str) -> dict:
        """
        Calculate the refund for a delivered order.

        Refund rules (from docs/refund_policy.md):
          late       – 50% if late_minutes ≥ 60; 25% if ≥ 30; else 0%
          quality    – 50%
          wrong_item – 100%

        Rounding: refund = (amount × percent + 50) // 100
          (nearest rupee, halves round up — integer arithmetic, no float)

        needs_approval = refund > 300

        Returns a dict with:
          order_id, reason, percent (int), refund (int), needs_approval (bool)

        Errors:
          – the get_order error dict if the order is not found
          – {"error": "order KTS1026 is Out for delivery; only delivered
              orders can be refunded"}  if status is not "Delivered"
        """
        oid = order_id.strip().upper()

        # Reuse get_order for data retrieval and not-found handling
        order = self.get_order(oid)
        if "error" in order:
            return order

        status = order["status"]
        if status != "Delivered":
            return {
                "error": (
                    f"order {oid} is {status}; "
                    "only delivered orders can be refunded"
                )
            }

        amount      = order["amount"]
        late_minutes = order["late_minutes"]  # int (may be negative) or None

        # ── Apply refund rules ────────────────────────────────────────────
        if reason == "late":
            if late_minutes is not None and late_minutes >= 60:
                percent = 50
            elif late_minutes is not None and late_minutes >= 30:
                percent = 25
            else:
                percent = 0
        elif reason == "quality":
            percent = 50
        elif reason == "wrong_item":
            percent = 100
        else:
            # Should never reach here when called through call() which
            # validates the enum, but guard defensively.
            return {"error": f"unknown reason: {reason}"}

        # ── Rounding: nearest rupee, halves go up ─────────────────────────
        # Formula from the assessment:
        #   refund = (amount × percent + 50) // 100
        refund = (amount * percent + 50) // 100

        return {
            "order_id":        oid,
            "reason":          reason,
            "percent":         percent,
            "refund":          refund,
            "needs_approval":  refund > 300,
        }

    # ──────────────────────────────────────────────────────────────────────
    # 5. issue_refund
    # ──────────────────────────────────────────────────────────────────────
    def issue_refund(self, order_id: str, amount: int) -> dict:
        """
        Record and return a refund.

        Appends {order_id, amount, refund_id} to self.refunds and returns
        a copy of that dict.

        refund_id = "RF-" + order_id  (e.g. "RF-KTS1013")

        Errors:
          – order not found (from get_order)
          – {"error": "order KTS1013 already refunded"}
            if a refund for this order already exists in self.refunds
        """
        oid = order_id.strip().upper()

        # Verify the order exists
        order = self.get_order(oid)
        if "error" in order:
            return order

        # Check for duplicate refund
        for existing in self.refunds:
            if existing["order_id"] == oid:
                return {"error": f"order {oid} already refunded"}

        refund_record = {
            "order_id":  oid,
            "amount":    amount,
            "refund_id": f"RF-{oid}",
        }
        self.refunds.append(refund_record)

        # Return a copy so the caller cannot mutate the stored record
        return dict(refund_record)

    # ──────────────────────────────────────────────────────────────────────
    # 6. escalate_to_human
    # ──────────────────────────────────────────────────────────────────────
    def escalate_to_human(self, order_id: str, summary: str) -> dict:
        """
        Create a supervisor escalation ticket.

        Ticket numbering: "ESC-001" for the first call, "ESC-002" for the
        second, and so on (zero-padded to 3 digits).

        Saves the escalation in self.escalations and returns:
          {"ticket": "ESC-001",
           "message": "A supervisor will call you within 2 hours."}
        """
        oid = order_id.strip().upper()

        # Ticket number is 1-based and zero-padded to 3 digits
        ticket_number = len(self.escalations) + 1
        ticket = f"ESC-{ticket_number:03d}"

        escalation_record = {
            "ticket":   ticket,
            "order_id": oid,
            "summary":  summary,
        }
        self.escalations.append(escalation_record)

        return {
            "ticket":  ticket,
            "message": "A supervisor will call you within 2 hours.",
        }

    # ──────────────────────────────────────────────────────────────────────
    # call() – the ONLY way the agent runs a tool
    # ──────────────────────────────────────────────────────────────────────
    # AI-assisted (Kiro), checked by me
    def call(self, name: str, arguments) -> dict:
        """
        Validate and dispatch a tool call. Never raises an exception.

        Validation order (exactly as specified in the assessment PDF):
          1. Unknown tool name
          2. arguments is a JSON string → parse it; bad JSON → error
          3. Missing required argument
          4. Unexpected argument (not in schema)
          5. Wrong argument type  (bool is NOT an integer)
          6. Enum violation       (only for 'reason')
          → dispatch to the matching method
          → any exception inside the method → "tool failed: <ExceptionName>"

        Arguments may arrive as:
          - a dict  (normal case from the agent loop)
          - a JSON string (some models serialise arguments as a string)
        """
        # ── Build a lookup map: tool name → schema "function" dict ────────
        # Build once per call (small list; no need to cache on __init__)
        schema_map = {t["function"]["name"]: t["function"] for t in TOOLS}

        # ── Step 1: Unknown tool name ──────────────────────────────────────
        if name not in schema_map:
            return {"error": f"unknown tool: {name}"}

        # ── Step 2: Parse arguments if given as a JSON string ─────────────
        if isinstance(arguments, str):
            try:
                arguments = json.loads(arguments)
            except (json.JSONDecodeError, ValueError):
                return {"error": "arguments are not valid JSON"}

        # From here, arguments must be a dict.
        # (The assessment does not require handling non-str / non-dict inputs
        #  beyond the two cases above, but guard so we never crash.)
        if not isinstance(arguments, dict):
            return {"error": "arguments are not valid JSON"}

        schema_params = schema_map[name]["parameters"]
        properties    = schema_params.get("properties", {})
        required      = schema_params.get("required", [])

        # ── Step 3: Missing required arguments ────────────────────────────
        for arg in required:
            if arg not in arguments:
                return {"error": f"missing argument: {arg}"}

        # ── Step 4: Unexpected arguments ──────────────────────────────────
        for arg in arguments:
            if arg not in properties:
                return {"error": f"unexpected argument: {arg}"}

        # ── Steps 5 & 6: Type and enum checks ─────────────────────────────
        # Walk the properties in schema-definition order so errors are
        # deterministic (matches the order the args were declared).
        for arg, spec in properties.items():
            if arg not in arguments:
                continue  # already caught missing required above; optional args OK

            value         = arguments[arg]
            expected_type = spec.get("type")  # "string" or "integer"
            enum_values   = spec.get("enum")  # list or None

            # Type check
            # Important: bool is a subclass of int in Python, so we must
            # test isinstance(value, bool) BEFORE isinstance(value, int).
            if expected_type == "string":
                if not isinstance(value, str):
                    return {"error": f"argument {arg} must be string"}
            elif expected_type == "integer":
                # Reject booleans and non-integers explicitly
                if isinstance(value, bool) or not isinstance(value, int):
                    return {"error": f"argument {arg} must be integer"}

            # Enum check (only after the type is confirmed correct)
            if enum_values is not None and value not in enum_values:
                enum_str = ", ".join(enum_values)
                return {"error": f"{arg} must be one of: {enum_str}"}

        # ── Dispatch ──────────────────────────────────────────────────────
        method_map = {
            "get_order":          self.get_order,
            "check_pincode":      self.check_pincode,
            "search_policy":      self.search_policy,
            "calculate_refund":   self.calculate_refund,
            "issue_refund":       self.issue_refund,
            "escalate_to_human":  self.escalate_to_human,
        }
        method = method_map[name]

        try:
            return method(**arguments)
        except Exception as exc:
            return {"error": f"tool failed: {type(exc).__name__}"}
