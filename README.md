# jrba-agent-711123243006

**JRBA Section 2 – AI Agent Developer**
**Register Number:** 711123243006
**Scenario:** Kurinji Tiffin Service (KTS) AI Customer Support Agent

---

## Project description

This project builds an AI customer support agent for Kurinji Tiffin Service (KTS). The agent answers WhatsApp-style customer messages about orders, delivery areas, menu, allergens, subscriptions and refunds. It uses a plan → tool → observe loop, grounds every answer in real KTS data and policy documents, and applies guardrails to block prompt injection and unsafe refund operations.

---

## Setup

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

---

## The three main commands

| Command | What it does |
|---|---|
| `python rag.py "<question>"` | Search KTS policy documents using BM25 and print the top 3 matching paragraphs |
| `python agent.py [--customer ID] "<question>" ["<next question>" ...]` | Run the KTS support agent for one or more conversation turns |
| `python evals.py [cases_file] [--no-guardrails]` | Evaluate the agent against test conversations and print a scorecard |

### Examples

```bash
# Policy search
python rag.py "refund for late delivery"

# Two-turn conversation
python agent.py --customer C106 \
  "Where is my order KTS1013?" \
  "It came very late. I want a refund."

# Official evaluation (expected: 11/12 = 91.7%)
python evals.py

# Evaluation without guardrails (expected: 8/12 = 66.7%)
python evals.py --no-guardrails
```

---

## Run tests

```bash
python -m pytest -v
```

66 tests covering `agent_utils`, `rag`, `tools`, `agent` and `guardrails`. All pass.

---

## Project files

| File | Purpose |
|---|---|
| `rag.py` | BM25 policy document search |
| `tools.py` | Six tools + Toolbox + call() dispatcher |
| `agent.py` | Agent loop, memory, trace and CLI |
| `guardrails.py` | Input, tool-call and document safety checks |
| `evals.py` | Evaluation harness |
| `agent_utils.py` | Helper functions (6 bugs fixed) |
| `data/eval_cases.json` | 12 official evaluation cases |
| `data/my_eval_cases.json` | 3 custom evaluation cases |
| `AGENT_CARD.md` | Agent documentation card |
| `BUGS.md` | Six-bug fix table |
| `REPORT.md` | Full assessment report |
| `DEMO_SCRIPT.md` | Demo video script |
| `tests/test_agent.py` | 66 automated tests |
| `.github/workflows/tests.yml` | GitHub Actions CI |
