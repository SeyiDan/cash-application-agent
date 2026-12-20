# Cash Application Agent

A [Pydantic AI](https://ai.pydantic.dev) agent that matches incoming customer payments to open invoices. It posts
the clear ones, and pauses for a person on the rest.

When a customer pays, someone has to work out which invoices the money is for. Many payments are easy. Others are
short, name the wrong invoice, come from a parent company, or are not for an invoice at all. A wrong posting costs
real money to find and undo, so the main design question is when the agent should act and when it should ask.

> All customers, invoices and payments here are made up.

## Results

120 generated payments, 10 of each of 12 kinds, scored with the final code (`runs/final`):

| Setup | Handled right | Posted alone, wrongly | Wrong or missing proposal | Cost per payment* |
|---|---|---|---|---|
| Exact-match rules, no model | 78 / 120 | 20 | 22 | $0 |
| Claude Haiku 5.5 | 115 / 120 | 0 | 5 | $0.0012 |
| **Claude Sonnet 5.5** | **120 / 120** | **0** | **0** | **$0.0188** |

\* API-equivalent cost reported by the Claude Agent SDK.

"Handled right" means a clear payment was posted correctly without a person, or an unclear one went to a person with
the right proposal. In these tests 30 payments were clear and 90 needed a person.

- **The rules' 20 wrong postings** were 10 advances posted to an invoice that happened to have the same amount, and 10
  payments from a third party posted to the right invoice without anyone checking.
- **Haiku's 5 misses** were all mistyped invoice numbers. It found the likely invoice and named it in its note, but
  asked a person instead of proposing it. No money moved.

**What these numbers do not show.** I wrote the test payments, and they come from a small set of memo templates, so
they are cleaner than real bank data. The practice payments came from the same templates. 120 out of 120 means this
test is no longer hard enough for Sonnet, not that the agent is always right.

**An earlier run is kept in `runs/first_run`.** Sonnet scored 120 / 120 and Haiku 104 / 120. Eleven of Haiku's 16 misses
were a bug in my connection to the model, which failed the run when the model called a tool directly. I fixed that,
left the agent's instructions unchanged, and scored both models again on new payments.

## How it works

```
payment ──> agent ──> find_customer, list_open_invoices, get_invoice
              │
              ├── needs_person ──────────────────────────> a person decides
              │
              └── apply_payment ──> ledger check ──> policy (code)
                                                       ├── clear ──> post
                                                       └── not clear ──> save the run and wait
                                                                           approve ──> check again, post
                                                                           reject + note ──> agent continues
```

- **Code decides when to ask, not the model.** [`policy.py`](cash_agent/policy.py) requires approval if the payer's name
  does not match, money would be left over, an invoice would be left short, the memo's invoice numbers differ from the
  proposal, or the amount alone does not settle it. Nothing written in a memo can switch this off.
- **Runs can wait.** A paused run is saved in SQLite with its full conversation, so it can continue after a restart.
- **A payment posts once.** The posting, the balance change and the "posted" mark are one transaction. Repeated calls,
  double clicks and crash recovery all return the first result.
- **An approval covers only what the person saw.** Balances are checked again at that moment, and a new proposal needs a
  new approval.
- **The ledger has the last word.** If the agent says it is done but nothing was posted, the payment goes to a person.
- **Every step is recorded:** who did what and when, plus the transcript of each test run in `runs/`.

## Run it

```
pip install -e ".[dev]"
pytest
python -m cash_agent.web                # review screen at http://127.0.0.1:8765
python -m cash_agent.evaluate --model sonnet --seed 3 --per-kind 10 --out runs/mine
```

With `ANTHROPIC_API_KEY` set, Pydantic AI calls the Anthropic API directly. Without one, each model turn goes through the
Claude Agent SDK and your Claude Code sign-in ([`claude_model.py`](cash_agent/claude_model.py)). All results above used the
second route. I have not yet run the first one.

## Limits

- The review screen has no sign-in and is for one person on one computer.
- Real bank files, currencies, credit notes and an accounting system connection are not included.
- If two payments are waiting on the same invoice, the second approval is refused when the balance no longer covers it,
  and the agent has to propose again.
