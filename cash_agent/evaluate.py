"""Score the agent on made-up payments with known answers.

python -m cash_agent.evaluate --model sonnet --seed 2 --per-kind 10 --out runs/test
"""

from __future__ import annotations

import argparse
import asyncio
import json
import time
from collections import defaultdict
from dataclasses import replace
from pathlib import Path
from statistics import median

from pydantic_ai.messages import ModelMessagesTypeAdapter

from .claude_model import get_model, render
from .ledger import Ledger
from .policy import cited_invoices, normalize
from .scenarios import Case, make_cases
from .service import get_run, process


def grade(case: Case, posted: dict[str, int], proposal: dict[str, int], status: str) -> dict:
    """`posted` moved without a person. `proposal` is what a person was shown."""
    if posted:
        outcome = "right_auto" if case.route == "auto" and posted == case.answer else "wrong_auto"
    elif status == "failed":
        outcome = "failed"
    elif case.route == "auto":
        outcome = "needless_review"
    elif case.answer is None or proposal == case.answer:
        outcome = "right_review"
    else:
        outcome = "review_wrong_proposal"
    return {"id": case.id, "kind": case.kind, "outcome": outcome, "status": status, "posted": posted,
            "proposal": proposal, "answer": case.answer, "memo": case.memo}


def rules_only(case: Case) -> dict:
    """The comparison: exact matching on invoice numbers and amounts, with no model."""
    ledger = Ledger()
    case.load(ledger)
    cited = [ledger.invoice(n) for n in sorted(cited_invoices(case.memo))]
    found = [i for i in cited if i is not None and i["balance"] > 0]
    posted, proposal = {}, {}
    if cited:
        left = case.amount
        for i in found:
            take = min(left, i["balance"])
            if take:
                proposal[i["number"]] = take
                left -= take
        if len(found) == len(cited) and sum(i["balance"] for i in found) == case.amount:
            posted, proposal = proposal, {}
    else:
        owners = [c["id"] for c in ledger.customers() if normalize(c["name"]) == normalize(case.payer)]
        same = [i for o in owners for i in ledger.open_invoices(o) if i["balance"] == case.amount]
        if len(same) == 1:
            posted = {same[0]["number"]: case.amount}
    ledger.close()
    return grade(case, posted, proposal, "applied" if posted else "waiting")


async def run_case(case: Case, model_name: str, slots: asyncio.Semaphore) -> dict:
    async with slots:
        ledger, costs = Ledger(), []
        # The case id names the kind of payment, so the model gets a neutral one.
        blind = replace(case, id="PAY-1")
        blind.load(ledger)
        start = time.perf_counter()
        status = await process(ledger, blind.id, get_model(model_name, costs))
        seconds = time.perf_counter() - start
        run = get_run(ledger, blind.id)
        proposal = json.loads(run["proposal"])["allocations"] if status == "waiting" else {}
        row = grade(case, ledger.allocations(blind.id), proposal, status)
        row |= {"summary": run["summary"], "seconds": round(seconds, 1), "model_calls": len(costs), "cost_usd": sum(costs)}
        if run["messages"]:
            row["transcript"] = render(ModelMessagesTypeAdapter.validate_json(run["messages"])).splitlines()
        ledger.close()
        print(f"{row['outcome']:22} {case.id}", flush=True)
        return row


def summarize(rows: list[dict]) -> dict:
    def count(*names: str) -> int:
        return sum(r["outcome"] in names for r in rows)

    return {
        "payments": len(rows),
        "handled_right": count("right_auto", "right_review"),
        "posted_alone_right": count("right_auto"),
        "posted_alone_wrong": count("wrong_auto"),
        "needless_review": count("needless_review"),
        "review_wrong_proposal": count("review_wrong_proposal"),
        "failed": count("failed"),
        "cost_usd": round(sum(r.get("cost_usd", 0) for r in rows), 4),
        "median_seconds": round(median(r.get("seconds", 0) for r in rows), 1),
    }


def by_kind(rows: list[dict]) -> dict[str, str]:
    groups = defaultdict(list)
    for r in rows:
        groups[r["kind"]].append(r["outcome"] in ("right_auto", "right_review"))
    return {k: f"{sum(v)}/{len(v)}" for k, v in groups.items()}


async def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="sonnet", help="haiku, sonnet, a full model id, or 'rules'")
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--per-kind", type=int, default=2)
    p.add_argument("--parallel", type=int, default=5)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()

    cases = make_cases(args.seed, args.per_kind)
    if args.model == "rules":
        rows = [rules_only(c) for c in cases]
    else:
        slots = asyncio.Semaphore(args.parallel)
        rows = await asyncio.gather(*(run_case(c, args.model, slots) for c in cases))
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / f"{args.model}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    result = {"model": args.model, "seed": args.seed, **summarize(rows), "handled_right_by_kind": by_kind(rows)}
    (args.out / f"{args.model}.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    asyncio.run(main())
