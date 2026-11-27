"""What to recommend, how much, and when to cross-sell.

Replenishment (per SKU the retailer already buys)
    cycle days      = last order qty / average monthly qty x 30   (how long the last order lasts)
    due ratio       = days since last order / cycle days          (>= 0.75 -> due)
    suggested qty   = average monthly qty x purchase frequency / 30 (one buying cycle),
                      kept within [min(last, previous), max(last, previous)], capped at stock
    priority        = due ratio x suggested qty x billing price   (value at risk of stock-out)

Cross-sell (one per call, only after the main order)
    1. the Cross_Sell_Opportunity hint, if it still points at a SKU the retailer does NOT buy
    2. trade-up 200 ml -> 500 ml for Parachute buyers who don't take 500 ml
    3. a preferred brand with no purchases yet
    4. the SKU most widely bought by peer outlets of the same type that this retailer lacks
    Always in stock; trial quantity = half the peer median, between 2 and 6 units.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from statistics import median

from . import config
from .data import DataStore, Product, Retailer
from .inventory import Inventory

HINT_FAMILIES = {
    "Parachute 200 ml to 500 ml trade-up": ["P001"],
    "Saffola Gold replenishment": ["P006", "P007"],
    "Saffola Oats cross-sell": ["P009", "P010", "P011"],
    "Livon / Set Wet personal care cross-sell": ["P012", "P013", "P014", "P015"],
}


@dataclass
class SkuInsight:
    sku_id: str
    product: str
    billing_price: float
    last_qty: int
    previous_qty: int
    avg_monthly_qty: int
    days_since_last_order: int
    cycle_days: float
    due_ratio: float
    is_due: bool
    suggested_qty: int
    available_units: int
    priority: float
    substitutes: list[dict]

    def to_dict(self) -> dict:
        return asdict(self)


def _clamp(x: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, x))


def sku_insights(store: DataStore, inv: Inventory, r: Retailer) -> list[SkuInsight]:
    out = []
    for h in store.history_for(r.retailer_id):
        p = store.product(h.sku_id)
        cycle = _clamp(h.last_qty / max(h.avg_monthly_qty, 1) * 30, 7, 60)
        due_ratio = h.days_since / cycle
        base = h.avg_monthly_qty * r.purchase_frequency_days / 30
        suggested = round(_clamp(base, min(h.last_qty, h.previous_qty), max(h.last_qty, h.previous_qty)))
        avail = inv.available(r.distributor_id, h.sku_id)
        capped = min(suggested, avail)
        subs = substitutes(store, inv, r.distributor_id, h.sku_id) if avail < suggested else []
        out.append(
            SkuInsight(
                sku_id=h.sku_id,
                product=p.label,
                billing_price=p.price,
                last_qty=h.last_qty,
                previous_qty=h.previous_qty,
                avg_monthly_qty=h.avg_monthly_qty,
                days_since_last_order=h.days_since,
                cycle_days=round(cycle, 1),
                due_ratio=round(due_ratio, 2),
                is_due=due_ratio >= config.DUE_THRESHOLD,
                suggested_qty=capped,
                available_units=avail,
                priority=round(due_ratio * max(capped, 1) * p.price, 1),
                substitutes=subs,
            )
        )
    out.sort(key=lambda s: (s.is_due, s.priority), reverse=True)
    return out


def substitutes(store: DataStore, inv: Inventory, distributor_id: str, sku_id: str, n: int = 2) -> list[dict]:
    """In-stock alternatives: same product other pack -> same brand & category -> same category."""
    base = store.product(sku_id)
    tiers = [
        lambda p: p.name == base.name,
        lambda p: p.brand == base.brand and p.category == base.category,
        lambda p: p.category == base.category,
    ]
    seen, out = {sku_id}, []
    for rule in tiers:
        for p in store.products.values():
            if p.sku_id in seen or not rule(p):
                continue
            avail = inv.available(distributor_id, p.sku_id)
            if avail > 0:
                seen.add(p.sku_id)
                out.append({"sku_id": p.sku_id, "product": p.label, "billing_price": p.price, "available_units": avail})
            if len(out) >= n:
                return out
    return out


_PEER_CACHE: dict[int, dict] = {}


def _peer_stats(store: DataStore) -> dict:
    """penetration[(outlet_type, sku)] = share of outlets buying it; qty[sku] = last order qtys."""
    if id(store) in _PEER_CACHE:
        return _PEER_CACHE[id(store)]
    by_type: dict[str, list[str]] = {}
    for r in store.retailers.values():
        by_type.setdefault(r.outlet_type, []).append(r.retailer_id)
    pen, qty = {}, {}
    for otype, ids in by_type.items():
        for sku in store.products:
            buyers = sum(any(h.sku_id == sku for h in store.history_for(i)) for i in ids)
            pen[(otype, sku)] = buyers / len(ids)
    for lines in store.history.values():
        for h in lines:
            qty.setdefault(h.sku_id, []).append(h.last_qty)
    _PEER_CACHE[id(store)] = {"penetration": pen, "qty": qty}
    return _PEER_CACHE[id(store)]


def cross_sell(store: DataStore, inv: Inventory, r: Retailer, exclude: set[str] | None = None) -> dict | None:
    exclude = set(exclude or ())
    bought = {h.sku_id for h in store.history_for(r.retailer_id)}
    stats = _peer_stats(store)

    def trial_qty(sku: str) -> int:
        q = stats["qty"].get(sku) or [4]
        return int(_clamp(round(median(q) / 2), 2, 6))

    def ok(sku: str) -> bool:
        return sku not in bought and sku not in exclude and inv.available(r.distributor_id, sku) >= trial_qty(sku)

    candidates: list[tuple[str, str, str]] = []  # (sku, type, reason)
    hint_skus = HINT_FAMILIES.get(r.cross_sell_hint, [])
    hint_valid = [s for s in hint_skus if ok(s)]
    if r.cross_sell_hint == "Parachute 200 ml to 500 ml trade-up":
        if "P002" in bought and ok("P001"):
            candidates.append(("P001", "trade_up", "Buys Parachute 200 ml but not 500 ml: better value per ml and margin."))
    elif hint_valid:
        candidates.append((hint_valid[0], "cross_sell", f"Marked opportunity '{r.cross_sell_hint}' and not yet in this outlet's range."))

    if "P002" in bought and ok("P001"):
        candidates.append(("P001", "trade_up", "Buys Parachute 200 ml but not 500 ml."))

    for brand in r.preferred_brands:
        brand_skus = [p.sku_id for p in store.products.values() if p.brand == brand]
        if brand_skus and not set(brand_skus) & bought:
            best = max(brand_skus, key=lambda s: stats["penetration"].get((r.outlet_type, s), 0))
            if ok(best):
                candidates.append((best, "preferred_brand", f"{brand} is a preferred brand but none of its SKUs are bought yet."))

    gaps = sorted((s for s in store.products if ok(s)), key=lambda s: stats["penetration"].get((r.outlet_type, s), 0), reverse=True)
    for s in gaps[:1]:
        share = stats["penetration"].get((r.outlet_type, s), 0)
        candidates.append((s, "peer_gap", f"{share:.0%} of {r.outlet_type} outlets stock it; this outlet doesn't."))

    if not candidates:
        return None
    sku, kind, reason = candidates[0]
    p: Product = store.product(sku)
    return {
        "sku_id": sku,
        "product": p.label,
        "type": kind,
        "reason": reason,
        "trial_qty": min(trial_qty(sku), inv.available(r.distributor_id, sku)),
        "billing_price": p.price,
        "mrp": p.mrp,
        "retailer_margin_per_unit": p.retailer_margin,
        "available_units": inv.available(r.distributor_id, sku),
    }


def recommendations(store: DataStore, inv: Inventory, r: Retailer, exclude_cross_sell: set[str] | None = None) -> dict:
    insights = sku_insights(store, inv, r)
    due = [s for s in insights if s.is_due][: config.MAX_RECOMMENDATIONS]
    return {
        "replenish": [s.to_dict() for s in due],
        "other_regular_items": [{"sku_id": s.sku_id, "product": s.product, "last_qty": s.last_qty} for s in insights if not s.is_due][:5],
        "cross_sell": cross_sell(store, inv, r, exclude_cross_sell),
        "typical_order_value_inr": r.typical_order_value,
        "rules": "Offer the replenish items first (mention last quantity, suggest suggested_qty). "
                 "Offer cross_sell at most once, only after the main items are captured.",
    }
