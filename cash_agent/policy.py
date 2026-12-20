"""When a person must approve. This is code, so nothing in a memo or a model reply can change it."""

from __future__ import annotations

import re

from .ledger import Ledger, dollars

CITED = re.compile(r"(?<![\d$])\d{5}(?!\d)")


def cited_invoices(memo: str) -> set[str]:
    return {f"INV-{n}" for n in CITED.findall(memo)}


def normalize(name: str) -> str:
    return " ".join(re.sub(r"[^a-z0-9 ]", " ", name.lower()).split())


def review_reasons(ledger: Ledger, payment_id: str, allocations: dict[str, int]) -> list[str]:
    """Reasons this posting needs a person. An empty list means it can post by itself."""
    payment = ledger.payment(payment_id)
    invoices = {n: ledger.invoice(n) for n in allocations}
    reasons = []

    owners = {i["customer_id"] for i in invoices.values()}
    if len(owners) > 1:
        reasons.append("The invoices belong to more than one customer.")
    if any(normalize(i["customer"]) != normalize(payment.payer) for i in invoices.values()):
        reasons.append("The payer's name does not match the customer on the invoice.")

    total = sum(allocations.values())
    if total < payment.amount:
        reasons.append(f"{dollars(payment.amount - total)} of the payment would be left over.")
    for number, amount in allocations.items():
        if amount < invoices[number]["balance"]:
            reasons.append(f"{number} would be left {dollars(invoices[number]['balance'] - amount)} short.")

    cited = cited_invoices(payment.memo)
    if cited and cited != set(allocations):
        reasons.append("The invoices do not match the numbers in the memo.")
    if not cited:
        same = [i for o in owners for i in ledger.open_invoices(o) if i["balance"] == payment.amount]
        if len(allocations) != 1 or len(same) != 1:
            reasons.append("The memo names no invoice, and the amount alone does not settle which one it is.")
    return reasons
