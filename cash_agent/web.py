"""The review screen. It runs on this machine only and has no sign-in, so do not expose it.

python -m cash_agent.web            then open http://127.0.0.1:8765
"""

from __future__ import annotations

import argparse
import json
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel
from starlette.middleware.trustedhost import TrustedHostMiddleware

from .claude_model import get_model
from .ledger import Ledger, LedgerError, dollars
from .scenarios import KINDS, make_case
from .service import NotAllowed, decide, get_run, process, recover


class Decision(BaseModel):
    approve: bool
    note: str = ""


def load_demo(ledger: Ledger) -> None:
    """One payment of each kind, in one shared set of books with one account per company."""
    if ledger.db.execute("SELECT 1 FROM payments").fetchone():
        return
    accounts: dict[str, str] = {}
    for n, kind in enumerate(KINDS):
        case = make_case(kind, 0, seed=7)
        case.id = f"PAY-{1001 + n}"
        names = dict(case.customers)
        new = [name for name in names.values() if name not in accounts]
        accounts |= {name: f"C{len(accounts) + i + 1}" for i, name in enumerate(new)}
        case.customers = [(accounts[name], name) for name in new]
        case.invoices = [(number, accounts[names[cid]], a, b) for number, cid, a, b in case.invoices]
        case.load(ledger)


def create_app(ledger: Ledger, model) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        await recover(ledger, model)
        yield

    app = FastAPI(title="Cash application review", lifespan=lifespan)
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost", "testserver"])

    def view(payment_id: str) -> dict:
        p, run = ledger.payment(payment_id), get_run(ledger, payment_id)
        proposal = json.loads(run["proposal"]) if run and run["status"] == "waiting" else None
        if proposal:
            proposal = {"reason": proposal["reason"], "review_reasons": proposal["review_reasons"],
                        "allocations": {k: dollars(v) for k, v in proposal["allocations"].items()}}
        audit = ledger.db.execute("SELECT at, actor, event, detail FROM audit WHERE payment_id = ? ORDER BY id", (p.id,))
        return {"id": p.id, "payer": p.payer, "memo": p.memo, "amount": dollars(p.amount),
                "status": run["status"] if run else "new", "summary": run["summary"] if run else None,
                "proposal": proposal, "applied": {k: dollars(v) for k, v in ledger.allocations(p.id).items()},
                "audit": [dict(r) for r in audit]}

    async def guarded(payment_id: str, work) -> dict:
        try:
            await work
        except LedgerError as exc:
            raise HTTPException(404, str(exc)) from None
        except NotAllowed as exc:
            raise HTTPException(409, str(exc)) from None
        return view(payment_id)

    # Async on purpose: every request shares one SQLite connection, so they must run on one thread.
    @app.get("/")
    async def page():
        return FileResponse(Path(__file__).with_name("review.html"))

    @app.get("/api/payments")
    async def payments():
        return [view(r["id"]) for r in ledger.db.execute("SELECT id FROM payments ORDER BY id").fetchall()]

    @app.post("/api/payments/{payment_id}/process")
    async def start(payment_id: str):
        return await guarded(payment_id, process(ledger, payment_id, model))

    @app.post("/api/payments/{payment_id}/decision")
    async def answer(payment_id: str, body: Decision):
        return await guarded(payment_id, decide(ledger, payment_id, body.approve, body.note, model))

    return app


if __name__ == "__main__":
    import uvicorn

    parser = argparse.ArgumentParser()
    parser.add_argument("--db", default="demo.db")
    parser.add_argument("--model", default="sonnet")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    books = Ledger(args.db)
    load_demo(books)
    uvicorn.run(create_app(books, get_model(args.model)), host="127.0.0.1", port=args.port)
