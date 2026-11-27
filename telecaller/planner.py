"""When to call: builds today's outbound call list.

    call due ratio  = days since the retailer's most recent order / Purchase_Frequency_Days
    expected value  = sum over due SKUs of suggested qty x billing price (capped at 1.5x typical order value)
    priority        = call due ratio x expected value
Rules: never call Do-Not-Call retailers; call only inside the preferred window;
call when the retailer's cycle has elapsed (due ratio >= 0.8) or the due items are
worth at least one typical order; otherwise wait. Highest priority first.
"""
from __future__ import annotations

from . import config
from .data import DataStore, load_store
from .inventory import Inventory
from .recommender import sku_insights


def call_plan(store: DataStore | None = None) -> list[dict]:
    store = store or load_store()
    inv = Inventory(store)
    rows = []
    for r in store.retailers.values():
        hist = store.history_for(r.retailer_id)
        last_order_days = min(h.days_since for h in hist) if hist else 999
        call_due = last_order_days / r.purchase_frequency_days
        insights = sku_insights(store, inv, r)
        due = [s for s in insights if s.is_due]
        expected = min(sum(s.suggested_qty * s.billing_price for s in due), 1.5 * r.typical_order_value)
        if r.do_not_call:
            decision, why = "SKIP", "Do-Not-Call flag"
        elif call_due >= config.CALL_DUE_THRESHOLD:
            decision, why = "CALL", f"Cycle elapsed: last order {last_order_days} days ago vs {r.purchase_frequency_days}-day cycle; {len(due)} SKUs due"
        elif expected >= r.typical_order_value:
            decision, why = "CALL", f"{len(due)} SKUs due worth about Rs {expected:,.0f} (>= typical order Rs {r.typical_order_value:,.0f})"
        else:
            decision, why = "WAIT", f"Due items worth Rs {expected:,.0f} < typical order; cycle {r.purchase_frequency_days} days, last order {last_order_days} days ago"
        rows.append({
            "retailer_id": r.retailer_id,
            "retailer_name": r.name,
            "city": r.city,
            "language": r.language,
            "calling_window": r.calling_window,
            "decision": decision,
            "reason": why,
            "call_due_ratio": round(call_due, 2),
            "due_skus": len(due),
            "expected_order_value_inr": round(expected),
            "priority": round(call_due * expected) if decision == "CALL" else 0,
            "top_items": ", ".join(s.product for s in due[:3]),
        })
    rows.sort(key=lambda x: (x["decision"] != "CALL", -x["priority"]))
    return rows
