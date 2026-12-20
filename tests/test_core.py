import asyncio
import json

import pytest
from fastapi.testclient import TestClient
from pydantic_ai.messages import ModelResponse, ToolCallPart
from pydantic_ai.models.function import FunctionModel

from cash_agent.evaluate import rules_only, summarize
from cash_agent.ledger import Ledger, LedgerError, to_cents
from cash_agent.policy import cited_invoices, review_reasons
from cash_agent.scenarios import KINDS, make_cases
from cash_agent.service import NotAllowed, decide, get_run, process, recover
from cash_agent.web import create_app, load_demo


def books(payer="Acme", memo="INV-10001", amount=10_000, path=":memory:"):
    ledger = Ledger(path)
    ledger.db.executemany("INSERT INTO customers VALUES (?, ?)", [("C1", "Acme"), ("C2", "Birch")])
    ledger.db.executemany(
        "INSERT INTO invoices VALUES (?, ?, ?, ?)",
        [("INV-10001", "C1", 10_000, 10_000), ("INV-10002", "C1", 5_000, 5_000), ("INV-20001", "C2", 10_000, 10_000)],
    )
    ledger.db.execute("INSERT INTO payments (id, payer, memo, amount) VALUES ('P1', ?, ?, ?)", (payer, memo, amount))
    return ledger


def apply(*pairs):
    return "apply_payment", {"allocations": [{"invoice": i, "amount": a} for i, a in pairs], "reason": "test"}


DONE = ("done", {"summary": "Applied it."})
GIVE_UP = ("needs_person", {"reason": "Not clear."})


def script(*turns):
    """A model that makes these tool calls in order. A turn can also be an exception, or a list of calls."""
    left = list(turns)

    def respond(messages, info):
        turn = left.pop(0)
        if isinstance(turn, Exception):
            raise turn
        return ModelResponse(parts=[ToolCallPart(*c) for c in (turn if isinstance(turn, list) else [turn])])

    return FunctionModel(respond)


# --- ledger ---

def test_amounts():
    assert to_cents("$1,234.50") == 123_450
    for bad in ("1.005", "abc", "NaN", "Infinity"):
        with pytest.raises(LedgerError):
            to_cents(bad)


def test_a_payment_posts_once():
    ledger = books()
    assert ledger.post("P1", {"INV-10001": 10_000}, "t") == ({"INV-10001": 10_000}, True)
    assert ledger.post("P1", {"INV-10002": 5_000}, "t") == ({"INV-10001": 10_000}, False)
    assert ledger.invoice("INV-10001")["balance"] == 0
    assert ledger.invoice("INV-10002")["balance"] == 5_000


def test_a_bad_posting_changes_nothing():
    ledger = books(amount=15_000)
    for bad in ({}, {"INV-10001": 10_000, "INV-99999": 1}, {"INV-10001": 10_001}, {"INV-10001": 0},
                {"INV-10001": 10_000, "INV-20001": 10_000}):
        with pytest.raises(LedgerError):
            ledger.post("P1", bad, "t")
    assert ledger.invoice("INV-10001")["balance"] == 10_000
    assert not ledger.payment("P1").posted


# --- policy ---

def test_cited_invoices():
    assert cited_invoices("INV-10001,10002/10003 and 10004.") == {"INV-10001", "INV-10002", "INV-10003", "INV-10004"}
    assert cited_invoices("PO 4471, total $10500.25, ref 1234567") == set()


@pytest.mark.parametrize("payer,memo,amount,allocations,needs_review", [
    ("ACME.", "INV-10001", 10_000, {"INV-10001": 10_000}, False),
    ("Acme", "10001 10002", 15_000, {"INV-10001": 10_000, "INV-10002": 5_000}, False),
    ("Acme", "", 10_000, {"INV-10001": 10_000}, False),
    ("Parent Co", "INV-10001", 10_000, {"INV-10001": 10_000}, True),
    ("Acme", "INV-10001", 9_000, {"INV-10001": 9_000}, True),
    ("Acme", "INV-10001", 11_000, {"INV-10001": 10_000}, True),
    ("Acme", "INV-10002", 10_000, {"INV-10001": 10_000}, True),
    ("Acme", "", 15_000, {"INV-10001": 10_000, "INV-10002": 5_000}, True),
    ("Acme", "10001 20001", 20_000, {"INV-10001": 10_000, "INV-20001": 10_000}, True),
])
def test_policy(payer, memo, amount, allocations, needs_review):
    assert bool(review_reasons(books(payer, memo, amount), "P1", allocations)) is needs_review


# --- agent runs ---

async def test_clear_payment_posts_alone():
    ledger = books()
    assert await process(ledger, "P1", script(apply(("INV-10001", "100.00")), DONE)) == "applied"
    assert ledger.allocations("P1") == {"INV-10001": 10_000}


async def test_agent_can_fix_a_refused_posting():
    ledger = books()
    model = script(apply(("INV-99999", "100.00")), apply(("INV-10001", "100.00")), DONE)
    assert await process(ledger, "P1", model) == "applied"


async def test_waits_then_resumes_after_restart(tmp_path):
    path = str(tmp_path / "books.db")
    ledger = books(amount=9_000, path=path)
    assert await process(ledger, "P1", script(apply(("INV-10001", "90.00")))) == "waiting"
    assert ledger.allocations("P1") == {}
    ledger.close()

    ledger = Ledger(path)  # as a new process would open it
    assert await decide(ledger, "P1", True, "", script(DONE)) == "applied"
    assert ledger.allocations("P1") == {"INV-10001": 9_000}
    with pytest.raises(NotAllowed):
        await decide(ledger, "P1", True, "", script(DONE))
    ledger.close()


async def test_rejected_proposal_can_be_replaced_but_still_needs_approval():
    ledger = books(memo="INV-10002", amount=9_000)
    await process(ledger, "P1", script(apply(("INV-10001", "90.00"))))
    assert await decide(ledger, "P1", False, "use 10002", script(apply(("INV-10002", "50.00")))) == "waiting"
    assert json.loads(get_run(ledger, "P1")["proposal"])["allocations"] == {"INV-10002": 5_000}
    assert ledger.allocations("P1") == {}


async def test_approval_is_checked_against_todays_balance():
    ledger = books(amount=9_000)
    await process(ledger, "P1", script(apply(("INV-10001", "90.00"))))
    ledger.db.execute("UPDATE invoices SET balance = 0 WHERE number = 'INV-10001'")  # paid another way meanwhile
    assert await decide(ledger, "P1", True, "", script(GIVE_UP)) == "needs_person"
    assert ledger.allocations("P1") == {}


async def test_one_approval_covers_one_proposal():
    ledger = books(amount=9_000)
    both = [apply(("INV-10001", "90.00")), apply(("INV-10002", "50.00"))]
    await process(ledger, "P1", script(both))
    shown = json.loads(get_run(ledger, "P1")["proposal"])["allocations"]
    assert await decide(ledger, "P1", True, "", script(DONE)) == "applied"
    assert ledger.allocations("P1") == shown == {"INV-10001": 9_000}


async def test_two_clicks_on_approve():
    ledger = books(amount=9_000)
    await process(ledger, "P1", script(apply(("INV-10001", "90.00"))))
    results = await asyncio.gather(
        *(decide(ledger, "P1", True, "", script(DONE)) for _ in range(2)), return_exceptions=True
    )
    assert sum(r == "applied" for r in results) == 1
    assert sum(isinstance(r, NotAllowed) for r in results) == 1
    assert ledger.invoice("INV-10001")["balance"] == 1_000


async def test_failure_after_posting_is_not_reported_as_failure():
    ledger = books()
    assert await process(ledger, "P1", script(apply(("INV-10001", "100.00")), RuntimeError("model down"))) == "applied"


async def test_failure_before_posting_can_be_retried():
    ledger = books()
    assert await process(ledger, "P1", script(RuntimeError("model down"))) == "failed"
    assert await process(ledger, "P1", script(apply(("INV-10001", "100.00")), DONE)) == "applied"


async def test_claiming_success_is_not_enough():
    assert await process(books(), "P1", script(DONE)) == "needs_person"


async def test_recover_after_a_crash():
    ledger = books(amount=9_000)
    await process(ledger, "P1", script(apply(("INV-10001", "90.00"))))
    ledger.db.execute("UPDATE runs SET status = 'resuming', decision = ?", (json.dumps({"approve": True, "note": ""}),))
    assert await recover(ledger, script(DONE)) == ["P1"]
    assert ledger.invoice("INV-10001")["balance"] == 1_000
    ledger.db.execute("UPDATE runs SET status = 'resuming'")  # crashed again, this time after the money moved
    await recover(ledger, script())
    assert get_run(ledger, "P1")["status"] == "applied"
    assert ledger.invoice("INV-10001")["balance"] == 1_000


# --- test payments and screen ---

def test_cases_are_repeatable_and_answers_are_valid():
    cases = make_cases(3, 5)
    assert cases == make_cases(3, 5)
    assert len(cases) == 5 * len(KINDS)
    for case in cases:
        ledger = Ledger()
        case.load(ledger)
        if case.answer:
            ledger.check(case.id, case.answer)
            assert bool(review_reasons(ledger, case.id, case.answer)) is (case.route == "person"), case.id


def test_rules_only_handles_the_plain_cases():
    rows = [rules_only(c) for c in make_cases(3, 5)]
    assert all(r["outcome"] == "right_auto" for r in rows if r["kind"] in ("cited", "several", "amount_only"))
    assert summarize(rows)["payments"] == 60


def test_demo_books_load():
    ledger = Ledger()
    load_demo(ledger)
    load_demo(ledger)
    assert ledger.db.execute("SELECT COUNT(*) FROM payments").fetchone()[0] == len(KINDS)
    names = [c["name"] for c in ledger.customers()]
    assert len(names) == len(set(names))


def test_review_screen():
    ledger = books(amount=9_000)
    model = script(apply(("INV-10001", "90.00")), DONE)
    with TestClient(create_app(ledger, model)) as client:
        assert "Cash application review" in client.get("/").text
        shown = client.post("/api/payments/P1/process").json()
        assert shown["status"] == "waiting" and shown["proposal"]["allocations"] == {"INV-10001": "90.00"}
        assert client.post("/api/payments/P1/decision", json={"approve": True}).json()["status"] == "applied"
        assert client.post("/api/payments/P1/decision", json={"approve": True}).status_code == 409
        assert client.post("/api/payments/nope/process").status_code == 404


async def test_a_direct_tool_call_counts_as_the_answer(monkeypatch):
    import claude_agent_sdk as sdk

    from cash_agent.claude_model import agent_sdk_model

    async def query(**_):
        yield sdk.AssistantMessage(content=[sdk.ToolUseBlock("t1", "needs_person", {"reason": "unclear"})], model="m")
        yield sdk.ResultMessage(subtype="success", duration_ms=1, duration_api_ms=1, is_error=False, num_turns=2,
                                session_id="s", structured_output={"action": "done", "args": {"summary": "tool broken"}})

    monkeypatch.setattr(sdk, "query", query)
    ledger = books()
    assert await process(ledger, "P1", agent_sdk_model("m")) == "needs_person"
    assert get_run(ledger, "P1")["summary"] == "unclear"
