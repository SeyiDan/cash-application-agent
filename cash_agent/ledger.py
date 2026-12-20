"""The books: customers, invoices, payments and agent runs, in SQLite.

Money is stored as whole cents. `post` is the only function that moves money, and a
payment can be posted once: a second call returns the first result and changes nothing.
"""

from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation

SCHEMA = """
CREATE TABLE IF NOT EXISTS customers (id TEXT PRIMARY KEY, name TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS invoices (
  number TEXT PRIMARY KEY, customer_id TEXT NOT NULL REFERENCES customers(id),
  amount INTEGER NOT NULL CHECK (amount > 0),
  balance INTEGER NOT NULL CHECK (balance >= 0 AND balance <= amount));
CREATE TABLE IF NOT EXISTS payments (
  id TEXT PRIMARY KEY, payer TEXT NOT NULL, memo TEXT NOT NULL,
  amount INTEGER NOT NULL CHECK (amount > 0), posted INTEGER NOT NULL DEFAULT 0);
CREATE TABLE IF NOT EXISTS allocations (
  payment_id TEXT NOT NULL REFERENCES payments(id),
  invoice TEXT NOT NULL REFERENCES invoices(number),
  amount INTEGER NOT NULL CHECK (amount > 0), PRIMARY KEY (payment_id, invoice));
CREATE TABLE IF NOT EXISTS runs (
  payment_id TEXT PRIMARY KEY REFERENCES payments(id), status TEXT NOT NULL,
  messages TEXT, proposal TEXT, decision TEXT, summary TEXT);
CREATE TABLE IF NOT EXISTS audit (
  id INTEGER PRIMARY KEY, at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ','now')),
  payment_id TEXT NOT NULL, actor TEXT NOT NULL, event TEXT NOT NULL, detail TEXT NOT NULL);
"""


class LedgerError(ValueError):
    """The requested posting is not allowed. The message is safe to show the agent."""


@dataclass(frozen=True)
class Payment:
    id: str
    payer: str
    memo: str
    amount: int
    posted: bool


def to_cents(text: str) -> int:
    try:
        value = Decimal(str(text).replace("$", "").replace(",", "").strip())
    except InvalidOperation:
        raise LedgerError(f"{text!r} is not an amount") from None
    if not value.is_finite() or value != value.quantize(Decimal("0.01")):
        raise LedgerError(f"{text!r} is not a whole number of cents")
    return int(value * 100)


def dollars(cents: int) -> str:
    return f"{cents // 100}.{cents % 100:02d}"


class Ledger:
    def __init__(self, path: str = ":memory:") -> None:
        self.db = sqlite3.connect(path, isolation_level=None, timeout=10, check_same_thread=False)
        self.db.row_factory = sqlite3.Row
        self.db.execute("PRAGMA foreign_keys = ON")
        self.db.executescript(SCHEMA)

    def close(self) -> None:
        self.db.close()

    @contextmanager
    def transaction(self):
        self.db.execute("BEGIN IMMEDIATE")
        try:
            yield
        except BaseException:
            self.db.execute("ROLLBACK")
            raise
        self.db.execute("COMMIT")

    # --- reads ---

    def payment(self, payment_id: str) -> Payment:
        row = self.db.execute("SELECT * FROM payments WHERE id = ?", (payment_id,)).fetchone()
        if row is None:
            raise LedgerError(f"no payment {payment_id}")
        return Payment(row["id"], row["payer"], row["memo"], row["amount"], bool(row["posted"]))

    def customers(self) -> list[sqlite3.Row]:
        return self.db.execute("SELECT * FROM customers ORDER BY id").fetchall()

    def invoice(self, number: str) -> sqlite3.Row | None:
        return self.db.execute(
            "SELECT i.*, c.name AS customer FROM invoices i JOIN customers c ON c.id = i.customer_id WHERE number = ?",
            (number,),
        ).fetchone()

    def open_invoices(self, customer_id: str) -> list[sqlite3.Row]:
        return self.db.execute(
            "SELECT * FROM invoices WHERE customer_id = ? AND balance > 0 ORDER BY number", (customer_id,)
        ).fetchall()

    def allocations(self, payment_id: str) -> dict[str, int]:
        rows = self.db.execute("SELECT invoice, amount FROM allocations WHERE payment_id = ?", (payment_id,))
        return {r["invoice"]: r["amount"] for r in rows}

    # --- money ---

    def check(self, payment_id: str, allocations: dict[str, int]) -> None:
        """Raise LedgerError if this posting could never be valid, whoever approves it."""
        payment = self.payment(payment_id)
        if not allocations:
            raise LedgerError("allocate at least one invoice")
        for number, amount in allocations.items():
            invoice = self.invoice(number)
            if invoice is None:
                raise LedgerError(f"no invoice {number}")
            if amount <= 0:
                raise LedgerError(f"amount for {number} must be above zero")
            if amount > invoice["balance"]:
                raise LedgerError(f"{number} has an open balance of {dollars(invoice['balance'])}, less than {dollars(amount)}")
        if sum(allocations.values()) > payment.amount:
            raise LedgerError(f"allocations total more than the payment of {dollars(payment.amount)}")

    def post(self, payment_id: str, allocations: dict[str, int], actor: str) -> tuple[dict[str, int], bool]:
        """Apply a payment in one transaction. Returns (allocations, newly_posted)."""
        with self.transaction():
            if self.payment(payment_id).posted:
                return self.allocations(payment_id), False
            self.check(payment_id, allocations)  # inside the lock: balances may have moved since the proposal
            for number, amount in allocations.items():
                self.db.execute("UPDATE invoices SET balance = balance - ? WHERE number = ?", (amount, number))
                self.db.execute("INSERT INTO allocations VALUES (?, ?, ?)", (payment_id, number, amount))
            self.db.execute("UPDATE payments SET posted = 1 WHERE id = ?", (payment_id,))
            self.log(payment_id, actor, "posted", ", ".join(f"{dollars(v)} to {k}" for k, v in allocations.items()))
        return dict(allocations), True

    def log(self, payment_id: str, actor: str, event: str, detail: str = "") -> None:
        self.db.execute(
            "INSERT INTO audit (payment_id, actor, event, detail) VALUES (?, ?, ?, ?)",
            (payment_id, actor, event, detail),
        )
