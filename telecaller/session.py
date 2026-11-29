"""One outbound call: retailer, guard rails, order, outcomes, audit trail.

Every public method here is a TOOL the LLM can call (see tools.py). Tools return
plain dicts; errors come back as {"ok": False, "error": ...} so the model can
recover in conversation instead of crashing.
"""
from __future__ import annotations

import json
import re
import uuid
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

from . import config
from .catalog import match_products
from .data import DataStore, Retailer, load_store
from .inventory import Inventory
from .order import Order, OrderError
from .quantity import normalize
from .recommender import recommendations, substitutes


class CallBlocked(Exception):
    """Raised when policy forbids placing the call at all (e.g. Do-Not-Call)."""


OPT_OUT = re.compile(
    r"(call\s*(mat|na|nahi|nahin)\b|mat\s*(karna|karo|kijiye|lagana)|dobara|dubara|phir se call|do ?not call|don'?t call|stop calling|"
    r"never call|no more calls|remove (my|this) number|number (hata|delete|block)|block|dnd|disturb mat|परेशान मत|कॉल मत|कॉल न|फोन मत|"
    r"दोबारा|नंबर हटा|नंबर डिलीट|कॉल नहीं|call nahi karna)", re.I)

# The person on the line says they are family or staff, or that the owner is away: not the account holder.
# ("haan beta, bolo" from an owner is fine: the pattern needs "I am ... son" or "owner is not here".)
NOT_OWNER = re.compile(
    r"(\b(main|mai|mein|hum|i am|i'm|this is)\b.{0,30}\b(beta|bete|beti|son|daughter|wife|biwi|patni|bhai|brother|bhatija|"
    r"staff|naukar|helper|employee|worker|munim|ladka|assistant)\b)"
    r"|(\b(owner|malik|maalik|papa|pitaji|seth|sethji|bhaiya|uncle)\b\s*(ji\s*)?(is\s*|abhi\s*|yahan\s*|right now\s*|dukaan par\s*|shop par\s*)*"
    r"(nahi|nahin|nhi|bahar|not here|not available|out|away))"
    r"|(मैं.{0,30}(बेटा|बेटी|पत्नी|भाई|स्टाफ|नौकर|मुनीम))|((मालिक|पापा|सेठ).{0,12}(नहीं|बाहर))", re.I)
IS_OWNER = re.compile(r"(\b(main|mai|mein|i am|i'm)\b.{0,30}\b(owner|malik|maalik|proprietor)\b)|मैं.{0,20}मालिक", re.I)

# Pack sizes said with a unit ("500 ml", "1 litre", "2kg", "500 एमएल"): volume vs weight is all the size check needs.
_SIZE = re.compile(r"\d+(?:\.\d+)?\s*(ml|millilitres?|ltrs?|litres?|liters?|l|gms?|grams?|g|kgs?|kilos?|"
                   r"एमएल|मिलीलीटर|मिली|लीटर|ग्राम|किलो)(?![a-z])", re.I)
_VOLUME = {"ml", "millilitre", "millilitres", "ltr", "ltrs", "litre", "litres", "liter", "liters", "l", "एमएल", "मिलीलीटर", "मिली", "लीटर"}
_BRAND_ALIASES = {"parachute": ["पैराशूट", "पेराशूट"], "saffola": ["सफोला", "सफ़ोला"], "livon": ["लिवॉन", "लिवोन"],
                  "set wet": ["सेट वेट", "setwet"], "nihar": ["निहार"], "oats": ["ओट्स"], "gold": ["गोल्ड"]}


def size_kinds(text: str) -> set[str]:
    return {"volume" if u.lower() in _VOLUME else "weight" for u in _SIZE.findall(text or "")}


def _names_product(text: str, product) -> bool:
    """Did the retailer name this product (brand or a distinctive word of its name)?"""
    t = (text or "").lower()
    words = {w for w in re.findall(r"[a-z]{4,}", f"{product.brand} {product.name}".lower())} - {"coconut", "hair"}
    if any(w in t for w in words):
        return True
    label = f"{product.brand} {product.name}".lower()
    return any(key in t or any(a in t for a in aliases) for key, aliases in _BRAND_ALIASES.items() if key in label)


@dataclass
class CallSession:
    retailer: Retailer
    store: DataStore
    inventory: Inventory
    persist: bool = True
    output_dir: Path = config.OUTPUT_DIR
    call_id: str = field(default_factory=lambda: f"CALL-{datetime.now():%Y%m%d%H%M%S}-{uuid.uuid4().hex[:6]}")
    language: str = ""
    identity: str = "unverified"  # unverified | verified | wrong_person
    order: Order | None = None
    events: list[dict] = field(default_factory=list)  # callbacks, complaints, escalations, DNC, insights
    trace: list[dict] = field(default_factory=list)  # every tool call, for the UI and audit
    cross_sell_offered: list[str] = field(default_factory=list)
    outcome: str | None = None
    summary: str = ""
    ended: bool = False
    language_switches: list[str] = field(default_factory=list)
    heard: list[str] = field(default_factory=list)  # what the retailer actually said (used to verify opt-outs)
    _size_warned: set = field(default_factory=set)  # (turn, sku) already flagged once for a size mix-up

    # ------------------------------------------------------------ lifecycle
    @classmethod
    def start(cls, retailer_id: str, store: DataStore | None = None, inventory: Inventory | None = None,
              persist: bool = True, override_language: str | None = None, allow_dnc: bool = False) -> "CallSession":
        store = store or load_store()
        r = store.retailer(retailer_id)
        if r.do_not_call and not allow_dnc:
            raise CallBlocked(f"{r.retailer_id} ({r.name}) has Do_Not_Call_Flag = Yes. The call is not placed.")
        s = cls(retailer=r, store=store, inventory=inventory or Inventory(store), persist=persist)
        s.language = override_language or r.language
        s.order = Order(retailer=r, store=store, inventory=s.inventory, call_id=s.call_id)
        return s

    @property
    def speech_language(self) -> str:
        """Language actually used for TTS (Assamese falls back, see config)."""
        return config.TTS_LANGUAGE_FALLBACK.get(self.language, self.language)

    def _event(self, kind: str, **data) -> dict:
        ev = {
            "event_id": f"EV-{uuid.uuid4().hex[:8]}",
            "type": kind,
            "call_id": self.call_id,
            "retailer_id": self.retailer.retailer_id,
            "distributor_id": self.retailer.distributor_id,
            "created_at": datetime.now().isoformat(timespec="seconds"),
            **data,
        }
        self.events.append(ev)
        if self.persist:
            self.output_dir.mkdir(parents=True, exist_ok=True)
            with open(self.output_dir / "events.jsonl", "a", encoding="utf-8") as f:
                f.write(json.dumps(ev, ensure_ascii=False) + "\n")
        return ev

    def _require_verified(self) -> dict | None:
        if self.identity == "wrong_person":
            return {"ok": False, "error": "Wrong person on the line. Do not share any retailer or order details. Apologise and end the call."}
        if self.identity != "verified":
            return {"ok": False, "error": "Identity not verified yet. First confirm you are speaking with someone from "
                                            f"{self.retailer.name}, {self.retailer.city}, then call verify_identity."}
        return None

    # ------------------------------------------------------------ tools: identity & context
    def verify_identity(self, is_correct_retailer: bool, note: str = "") -> dict:
        # The latest statement about who is speaking wins, so "papa aa gaye, main malik bol raha hoon" unlocks it again.
        said_not_owner = None
        for h in self.heard:
            if NOT_OWNER.search(h):
                said_not_owner = h
            elif IS_OWNER.search(h):
                said_not_owner = None
        if is_correct_retailer and said_not_owner:
            # Privacy in code: the right shop but not the account holder hears no purchase history.
            if not any(e["type"] == "not_owner" for e in self.events):
                self._event("not_owner", heard=said_not_owner[:200])
            return {"ok": False, "error": "SPEAKER_IS_NOT_THE_OWNER", "heard": said_not_owner[:200],
                    "instruction": "The person said they are family/staff or that the owner is not there. Do NOT share purchase "
                                   "history, orders or prices for this account. Ask politely when the owner can be reached, "
                                   "call schedule_callback with that time, then end_call(callback_scheduled)."}
        if is_correct_retailer:
            self.identity = "verified"
            return {"ok": True, "verified": True, "next": "Call get_retailer_context, then ask if it is a good time to talk."}
        self.identity = "wrong_person"
        self._event("wrong_contact", note=note)
        return {"ok": True, "verified": False,
                "instruction": "Do NOT reveal any purchase history, order or business details. Apologise politely and end the call (end_call outcome=wrong_number)."}

    def get_retailer_context(self) -> dict:
        if err := self._require_verified():
            return err
        r = self.retailer
        recs = recommendations(self.store, self.inventory, r, set(self.cross_sell_offered))
        return {
            "ok": True,
            "retailer": {
                "retailer_id": r.retailer_id, "name": r.name, "address_as": r.address_as, "city": r.city,
                "outlet_type": r.outlet_type, "segment": r.segment, "distributor_id": r.distributor_id,
                "preferred_language": r.language, "preferred_brands": list(r.preferred_brands),
                "purchase_frequency_days": r.purchase_frequency_days, "typical_order_value_inr": r.typical_order_value,
                "calling_window": r.calling_window,
            },
            "recommendations": recs,
            "open_issues": [e for e in self.events if e["type"] in {"complaint", "escalation"}],
        }

    def get_recommendations(self) -> dict:
        if err := self._require_verified():
            return err
        return {"ok": True, **recommendations(self.store, self.inventory, self.retailer, set(self.cross_sell_offered))}

    # ------------------------------------------------------------ tools: catalogue & stock
    def find_products(self, query: str) -> dict:
        status, products, parsed = match_products(self.store, query)
        bought = {h.sku_id: h for h in self.store.history_for(self.retailer.retailer_id)} if self.identity == "verified" else {}
        cands = []
        for p in products[:6]:
            avail = self.inventory.available(self.retailer.distributor_id, p.sku_id)
            c = {
                "sku_id": p.sku_id, "product": p.name, "pack_size": p.pack_size, "selling_unit": p.selling_unit,
                "billing_price_inr": p.price, "mrp_inr": p.mrp, "retailer_margin_inr": p.retailer_margin,
                "available_units": avail, "in_stock": avail > 0,
            }
            if p.sku_id in bought:
                c["retailer_usually_buys"] = True
                c["last_qty"] = bought[p.sku_id].last_qty
            cands.append(c)
        cands.sort(key=lambda c: (not c.get("retailer_usually_buys", False), not c["in_stock"]))
        instruction = {
            "exact": "Use this sku_id.",
            "ambiguous": "Several SKUs match. Ask the retailer which one (name the options briefly). Do not pick for them.",
            "size_not_available": "That pack size does not exist. Tell them the available pack sizes and ask.",
            "not_found": "No matching Marico product in the catalogue. Ask them to repeat or describe it; do not invent products.",
        }[status]
        out = {"ok": status in {"exact", "ambiguous", "size_not_available"}, "match": status, "candidates": cands, "instruction": instruction}
        oos = [c for c in cands if not c["in_stock"]]
        if status == "exact" and oos:
            out["substitutes"] = substitutes(self.store, self.inventory, self.retailer.distributor_id, oos[0]["sku_id"])
            out["instruction"] = "This SKU is OUT OF STOCK. Say so honestly and offer at most one substitute from 'substitutes', without pressure."
        return out

    def check_stock(self, sku_id: str) -> dict:
        if sku_id not in self.store.products:
            return {"ok": False, "error": f"Unknown sku_id {sku_id}. Use find_products first."}
        p = self.store.product(sku_id)
        avail = self.inventory.available(self.retailer.distributor_id, sku_id)
        out = {"ok": True, "sku_id": sku_id, "product": p.label, "distributor_id": self.retailer.distributor_id,
               "available_units": avail, "status": self.inventory.status(self.retailer.distributor_id, sku_id),
               "snapshot_date": config.REFERENCE_DATE.isoformat()}
        if avail <= 20:
            out["substitutes"] = substitutes(self.store, self.inventory, self.retailer.distributor_id, sku_id)
        return out

    # ------------------------------------------------------------ tools: order
    def _size_mismatch(self, p) -> dict | None:
        """The retailer gave only volume sizes ("500 ml") but this SKU is sold by weight ("500 g"), or the reverse,
        and did not name it: the agent has most likely picked the wrong product. Flagged once per SKU per turn,
        so a deliberate second attempt (after checking) goes through."""
        last = self.heard[-1] if self.heard else ""
        said = size_kinds(last)
        base = p.pack_quantity[1]
        mine = "volume" if base == "ml" else "weight" if base == "g" else None
        key = (len(self.heard), p.sku_id)
        if not said or mine is None or mine in said or _names_product(last, p) or key in self._size_warned:
            return None
        self._size_warned.add(key)
        return {"ok": False, "error": "SIZE_MISMATCH", "heard": last[:160],
                "instruction": f"The retailer gave {' and '.join(sorted(said))} sizes, but {p.label} is sold by "
                               f"{'weight' if mine == 'weight' else 'volume'}. Re-check with find_products for the size they "
                               f"said, or ask which product they mean. Do not add {p.label} unless they asked for it."}

    def _usual_qty(self, sku_id: str) -> float | None:
        h = next((x for x in self.store.history_for(self.retailer.retailer_id) if x.sku_id == sku_id), None)
        if not h:
            return None
        return max(h.last_qty, h.previous_qty, h.avg_monthly_qty * self.retailer.purchase_frequency_days / 30)

    def set_order_item(self, sku_id: str, quantity: float, unit: str = "piece", mode: str = "set",
                       source: str = "retailer_request", confirm_large: bool = False) -> dict:
        if err := self._require_verified():
            return err
        if sku_id not in self.store.products:
            return {"ok": False, "error": f"Unknown sku_id {sku_id}. Resolve it with find_products first."}
        p = self.store.product(sku_id)
        if source == "retailer_request" and (err := self._size_mismatch(p)):
            return err
        q = normalize(p, quantity, unit)
        if not q.ok:
            return {"ok": False, "needs_clarification": True, "error": q.question}
        units = q.units
        current = self.order.lines.get(sku_id).quantity_units if sku_id in self.order.lines else 0
        if mode == "add":
            units = current + units
        elif mode == "subtract":
            units = current - units
            if units <= 0:
                return self.remove_order_item(sku_id)
        # Mishearing guard: a number far above what this shop usually takes is repeated back once before it is written.
        usual = self._usual_qty(sku_id)
        limit = max(config.UNUSUAL_QTY_MULTIPLE * (usual or config.UNUSUAL_QTY_DEFAULT_USUAL), config.UNUSUAL_QTY_MIN)
        avail = self.inventory.available(self.retailer.distributor_id, sku_id)
        if source == "retailer_request" and not confirm_large and units > limit and units <= avail:
            return {"ok": False, "needs_clarification": True, "error": "UNUSUALLY_LARGE", "requested_units": units,
                    "usual_units": round(usual) if usual else None,
                    "instruction": f"{units} is much more than this shop usually takes"
                                   + (f" (about {round(usual)})" if usual else "") + ". Repeat the number back to check you "
                                   "heard it right. If they confirm, call set_order_item again with confirm_large=true."}
        if source == "cross_sell" and sku_id not in self.cross_sell_offered:
            self.cross_sell_offered.append(sku_id)
        try:
            line = self.order.set_quantity(p, units, source)
        except OrderError as e:
            out = {"ok": False, "error": str(e), "available_units": self.inventory.available(self.retailer.distributor_id, sku_id)}
            if out["available_units"] == 0:
                out["substitutes"] = substitutes(self.store, self.inventory, self.retailer.distributor_id, sku_id)
            return out
        return {"ok": True, "line": line.to_dict(), "conversion": q.note, "order": self.order.summary(),
                "note": "Order changed; it must be read back again before confirmation." if self.order.read_back_count else ""}

    def log_cross_sell_offer(self, sku_id: str, accepted: bool) -> dict:
        if sku_id not in self.cross_sell_offered:
            self.cross_sell_offered.append(sku_id)
        self._event("cross_sell_offer", sku_id=sku_id, accepted=bool(accepted))
        return {"ok": True, "offers_this_call": len(self.cross_sell_offered),
                "instruction": "Do not offer another cross-sell on this call." if len(self.cross_sell_offered) >= config.MAX_CROSS_SELL_PER_CALL else ""}

    def remove_order_item(self, sku_id: str) -> dict:
        try:
            self.order.remove(sku_id)
        except OrderError as e:
            return {"ok": False, "error": str(e)}
        return {"ok": True, "order": self.order.summary()}

    def read_back_order(self) -> dict:
        try:
            return {"ok": True, **self.order.read_back()}
        except OrderError as e:
            return {"ok": False, "error": str(e)}

    def confirm_order(self, retailer_confirmation: str) -> dict:
        if err := self._require_verified():
            return err
        try:
            rec = self.order.confirm(retailer_confirmation)
        except OrderError as e:
            return {"ok": False, "error": str(e)}
        if self.persist:
            d = self.output_dir / "orders"
            d.mkdir(parents=True, exist_ok=True)
            (d / f"{rec['order_id']}.json").write_text(json.dumps(rec, indent=2, ensure_ascii=False), encoding="utf-8")
        if rec["flags"]:
            self._event("order_review", order_id=rec["order_id"], flags=rec["flags"])
        return {"ok": True, "order_id": rec["order_id"], "order_value_inr": rec["order_value_inr"],
                "instruction": "Thank the retailer, mention delivery will come from their distributor, and close the call."}

    # ------------------------------------------------------------ tools: outcomes
    def schedule_callback(self, preferred_time: str, reason: str = "") -> dict:
        ev = self._event("callback", preferred_time=preferred_time, reason=reason,
                         retailer_preferred_window=self.retailer.calling_window)
        return {"ok": True, "callback_id": ev["event_id"], "instruction": "Confirm the callback time, do not push for an order, close politely."}

    def log_complaint(self, category: str, details: str, sku_ids: list[str] | None = None) -> dict:
        ev = self._event("complaint", category=category, details=details, sku_ids=sku_ids or [],
                         routed_to=f"Distributor {self.retailer.distributor_id} + area sales representative", sla_hours=24)
        return {"ok": True, "ticket_id": ev["event_id"], "sla_hours": 24,
                "instruction": "Apologise, give the ticket number, say the sales representative will resolve it within 24 hours. "
                               "Then ask (once) if they still want to place today's order."}

    def escalate_to_human(self, reason: str, details: str = "") -> dict:
        ev = self._event("escalation", reason=reason, details=details, assigned_to="Area sales representative", sla_hours=4)
        return {"ok": True, "ticket_id": ev["event_id"],
                "instruction": "Tell them a sales representative will call back (within 4 working hours). Do not obstruct."}

    def hear(self, text: str) -> None:
        self.heard.append(text)

    def update_do_not_call(self, note: str = "") -> dict:
        # Opting a retailer out is permanent, so it needs evidence: "not interested today" is NOT an opt-out.
        if self.heard and not any(OPT_OUT.search(h) for h in self.heard):
            return {"ok": False, "error": "The retailer has not asked to stop the calls. Do not mark Do-Not-Call. "
                    "If they are just not interested today, respect it, close politely and end_call(not_interested)."}
        ev = self._event("do_not_call", note=note)
        return {"ok": True, "event_id": ev["event_id"], "instruction": "Confirm they will not be called again, apologise for the disturbance, end the call."}

    def log_market_insight(self, insight_type: str, details: str, brand: str = "") -> dict:
        ev = self._event("market_insight", insight_type=insight_type, details=details, brand=brand)
        return {"ok": True, "event_id": ev["event_id"]}

    def set_language(self, language: str) -> dict:
        language = language.strip().title()
        if language not in config.LANGUAGE_CODES:
            return {"ok": False, "error": f"Unsupported language {language}. Supported: {', '.join(config.LANGUAGE_CODES)}"}
        if language != self.language:
            self.language_switches.append(f"{self.language}->{language}")
            self.language = language
        return {"ok": True, "language": language, "instruction": f"Continue the SAME conversation in {language}; keep the order and context."}

    def end_call(self, outcome: str, summary: str = "") -> dict:
        self.outcome, self.summary, self.ended = outcome, summary, True
        if self.order.status not in {"CONFIRMED"} and self.order.lines:
            self.order.cancel()
        if self.persist:
            d = self.output_dir / "calls"
            d.mkdir(parents=True, exist_ok=True)
            (d / f"{self.call_id}.json").write_text(json.dumps(self.call_record(), indent=2, ensure_ascii=False), encoding="utf-8")
        return {"ok": True, "instruction": "Say a short goodbye. Do not ask further questions."}

    # ------------------------------------------------------------ reporting
    def call_record(self) -> dict:
        return {
            "call_id": self.call_id,
            "retailer_id": self.retailer.retailer_id,
            "retailer_name": self.retailer.name,
            "distributor_id": self.retailer.distributor_id,
            "language_final": self.language,
            "language_switches": self.language_switches,
            "identity": self.identity,
            "outcome": self.outcome,
            "summary": self.summary,
            "order": self.order.record() if self.order.status == "CONFIRMED" else self.order.summary(),
            "order_history": self.order.history,
            "events": self.events,
            "tool_calls": len(self.trace),
        }
