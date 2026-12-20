"""Runs the agent for one payment, saves it while it waits for a person, and picks it up again.

Run states: running -> waiting -> resuming -> applied | needs_person | failed
A run that died in `running` or `resuming` can be started again. Posting is once per payment,
so a repeat cannot move money twice.
"""

from __future__ import annotations

import json

from pydantic_ai import DeferredToolRequests, DeferredToolResults, ToolDenied
from pydantic_ai.messages import ModelMessagesTypeAdapter
from pydantic_ai.usage import UsageLimits

from .agent import Deps, NeedsPerson, agent
from .ledger import Ledger, dollars

LIMITS = UsageLimits(request_limit=12)


class NotAllowed(RuntimeError):
    """The run is not in a state where this can happen."""


def prompt(ledger: Ledger, payment_id: str) -> str:
    p = ledger.payment(payment_id)
    return json.dumps({"payment_id": p.id, "amount": dollars(p.amount), "payer": p.payer, "memo": p.memo})


def get_run(ledger: Ledger, payment_id: str):
    return ledger.db.execute("SELECT * FROM runs WHERE payment_id = ?", (payment_id,)).fetchone()


async def process(ledger: Ledger, payment_id: str, model) -> str:
    """Start a payment. Returns the run's new status."""
    ledger.payment(payment_id)
    with ledger.transaction():
        run = get_run(ledger, payment_id)
        if run and run["status"] != "failed":
            raise NotAllowed(f"{payment_id} is already {run['status']}")
        ledger.db.execute("INSERT OR REPLACE INTO runs (payment_id, status) VALUES (?, 'running')", (payment_id,))
        ledger.log(payment_id, "system", "started")
    return await _advance(ledger, payment_id, model, user_prompt=prompt(ledger, payment_id))


async def decide(ledger: Ledger, payment_id: str, approve: bool, note: str, model) -> str:
    """Record a person's decision on a waiting payment, then let the agent finish."""
    with ledger.transaction():
        run = get_run(ledger, payment_id)
        if run is None or run["status"] != "waiting":
            raise NotAllowed(f"{payment_id} is not waiting for a decision")
        decision = {"approve": approve, "note": note}
        ledger.db.execute(
            "UPDATE runs SET status = 'resuming', decision = ? WHERE payment_id = ?", (json.dumps(decision), payment_id)
        )
        ledger.log(payment_id, "person", "approved" if approve else "rejected", note)
    return await _resume(ledger, payment_id, model)


async def recover(ledger: Ledger, model) -> list[str]:
    """Finish runs a crash left behind. Call at startup, before anything else uses the ledger."""
    rows = ledger.db.execute("SELECT payment_id, status FROM runs WHERE status IN ('running', 'resuming')").fetchall()
    for row in rows:
        pid = row["payment_id"]
        ledger.log(pid, "system", "recovered", row["status"])
        if ledger.payment(pid).posted:
            _finish(ledger, pid, "applied", "Applied before the restart.")
        elif row["status"] == "running":
            await _advance(ledger, pid, model, user_prompt=prompt(ledger, pid))
        else:
            await _resume(ledger, pid, model)
    return [r["payment_id"] for r in rows]


async def _resume(ledger: Ledger, payment_id: str, model) -> str:
    run = get_run(ledger, payment_id)
    decision, proposal = json.loads(run["decision"]), json.loads(run["proposal"])
    answer = True if decision["approve"] else ToolDenied(f"A person rejected this. Their note: {decision['note'] or '(none)'}")
    # The decision covers the one proposal the person saw. Any other pending call is refused.
    approvals = {cid: ToolDenied("Propose one posting at a time.") for cid in proposal["other_calls"]}
    approvals[proposal["call_id"]] = answer
    return await _advance(
        ledger, payment_id, model,
        message_history=ModelMessagesTypeAdapter.validate_json(run["messages"]),
        deferred_tool_results=DeferredToolResults(approvals=approvals),
    )


async def _advance(ledger: Ledger, payment_id: str, model, **kwargs) -> str:
    try:
        result = await agent.run(model=model, deps=Deps(ledger, payment_id), usage_limits=LIMITS, **kwargs)
    except Exception as exc:
        # The money may already have moved before the failure, so ask the ledger, not the run.
        if ledger.payment(payment_id).posted:
            return _finish(ledger, payment_id, "applied", "Applied. The agent stopped before writing its summary.")
        return _finish(ledger, payment_id, "failed", f"{type(exc).__name__}: {exc}"[:500])

    ledger.db.execute("UPDATE runs SET messages = ? WHERE payment_id = ?", (result.all_messages_json().decode(), payment_id))
    if ledger.payment(payment_id).posted:
        return _finish(ledger, payment_id, "applied", getattr(result.output, "summary", "Applied."))
    if isinstance(result.output, DeferredToolRequests):
        first, *others = result.output.approvals
        proposal = {**result.output.metadata[first.tool_call_id], "call_id": first.tool_call_id,
                    "other_calls": [c.tool_call_id for c in others]}
        with ledger.transaction():
            ledger.db.execute(
                "UPDATE runs SET status = 'waiting', proposal = ?, decision = NULL WHERE payment_id = ?",
                (json.dumps(proposal), payment_id),
            )
            ledger.log(payment_id, "agent", "asked for approval", " ".join(proposal["review_reasons"]))
        return "waiting"
    if isinstance(result.output, NeedsPerson):
        return _finish(ledger, payment_id, "needs_person", result.output.reason)
    # The agent said it was done, but nothing was posted. Trust the ledger.
    return _finish(ledger, payment_id, "needs_person", "The agent reported success, but no payment was posted.")


def _finish(ledger: Ledger, payment_id: str, status: str, summary: str) -> str:
    with ledger.transaction():
        ledger.db.execute("UPDATE runs SET status = ?, summary = ? WHERE payment_id = ?", (status, summary, payment_id))
        ledger.log(payment_id, "agent", status, summary)
    return status
