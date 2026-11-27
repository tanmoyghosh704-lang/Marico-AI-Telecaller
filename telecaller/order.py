"""Order state machine. The LLM can only change the order through these methods.

    DRAFT --read_back()--> READ_BACK --confirm()--> CONFIRMED
      ^                        |
      +---- any change --------+      (a change after read-back forces a new read-back)

Guarantees enforced in code, not in the prompt:
  * every line is a real SKU with a whole, positive quantity
  * no line exceeds the distributor's available stock
  * confirm() only works on the exact version that was last read back
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime

from . import config
from .data import DataStore, Product, Retailer
from .inventory import Inventory


@dataclass
class OrderLine:
    sku_id: str
    brand: str
    product: str
    pack_size: str
    selling_unit: str
    quantity_units: int
    unit_price_inr: float
    mrp_inr: float
    source: str  # retailer_request | recommendation | cross_sell

    @property
    def line_value_inr(self) -> float:
        return round(self.quantity_units * self.unit_price_inr, 2)

    def to_dict(self) -> dict:
        d = asdict(self)
        d["line_value_inr"] = self.line_value_inr
        return d


class OrderError(Exception):
    pass


@dataclass
class Order:
    retailer: Retailer
    store: DataStore
    inventory: Inventory
    call_id: str
    lines: dict[str, OrderLine] = field(default_factory=dict)
    status: str = "DRAFT"  # DRAFT | READ_BACK | CONFIRMED | CANCELLED
    version: int = 0
    read_back_version: int = -1
    read_back_count: int = 0
    history: list[dict] = field(default_factory=list)  # audit trail of every change
    order_id: str | None = None
    confirmed_at: str | None = None
    confirmation_evidence: str = ""

    # ------------------------------------------------------------ mutations
    def _touch(self, action: str, **details) -> None:
        if self.status == "CONFIRMED":
            raise OrderError("Order is already confirmed. Changes need a new order or a human representative.")
        self.version += 1
        if self.status == "READ_BACK":
            self.status = "DRAFT"  # summary is stale -> must read back again
        self.history.append({"version": self.version, "action": action, **details})

    def set_quantity(self, product: Product, units: int, source: str = "retailer_request") -> OrderLine:
        if self.status == "CONFIRMED":
            raise OrderError("Order is already confirmed. Changes need a new order or a human representative.")
        if units <= 0:
            raise OrderError("Quantity must be positive. Use remove_order_item to delete a line.")
        if units > config.MAX_UNITS_PER_LINE:
            raise OrderError(f"{units} units is unusually large for one line; confirm the number with the retailer.")
        available = self.inventory.available(self.retailer.distributor_id, product.sku_id)
        if units > available:
            raise OrderError(
                f"Only {available} units of {product.label} are available at distributor "
                f"{self.retailer.distributor_id}. Offer {available} now (and a follow-up for the rest) or an alternative."
                if available
                else f"{product.label} is out of stock at distributor {self.retailer.distributor_id}. Offer an in-stock alternative."
            )
        prev = self.lines.get(product.sku_id)
        line = OrderLine(
            sku_id=product.sku_id,
            brand=product.brand,
            product=product.name,
            pack_size=product.pack_size,
            selling_unit=product.selling_unit,
            quantity_units=units,
            unit_price_inr=product.price,
            mrp_inr=product.mrp,
            source=prev.source if prev and source == "retailer_request" else source,
        )
        self._touch("set", sku_id=product.sku_id, quantity=units, previous=prev.quantity_units if prev else None)
        self.lines[product.sku_id] = line
        return line

    def remove(self, sku_id: str) -> None:
        if sku_id not in self.lines:
            raise OrderError(f"{sku_id} is not in the order.")
        self._touch("remove", sku_id=sku_id)
        del self.lines[sku_id]

    # ------------------------------------------------------------ read-back / confirm
    @property
    def total_value(self) -> float:
        return round(sum(l.line_value_inr for l in self.lines.values()), 2)

    @property
    def total_units(self) -> int:
        return sum(l.quantity_units for l in self.lines.values())

    def summary(self) -> dict:
        return {
            "status": self.status,
            "lines": [l.to_dict() for l in self.lines.values()],
            "total_units": self.total_units,
            "order_value_inr": self.total_value,
        }

    def read_back(self) -> dict:
        if not self.lines:
            raise OrderError("The order is empty; nothing to read back.")
        if self.status == "CONFIRMED":
            raise OrderError("Order already confirmed.")
        self.status = "READ_BACK"
        self.read_back_version = self.version
        self.read_back_count += 1
        s = self.summary()
        s["instruction"] = (
            "Read EVERY line (product, pack size, quantity) and the total value back to the retailer in their "
            "language, then ask for an explicit yes. Call confirm_order only after a clear yes. If they change "
            "anything, update the item and read back again."
        )
        return s

    def confirm(self, evidence: str) -> dict:
        if self.status == "CONFIRMED":
            raise OrderError("Order already confirmed.")
        if self.status != "READ_BACK" or self.read_back_version != self.version:
            raise OrderError("The order changed (or was never read back). Call read_back_order and get a fresh yes first.")
        items = {sku: l.quantity_units for sku, l in self.lines.items()}
        try:
            self.inventory.reserve(self.retailer.distributor_id, items)
        except ValueError as e:
            raise OrderError(f"Stock changed before confirmation: {e}. Re-check stock with the retailer.") from e
        self.status = "CONFIRMED"
        self.confirmed_at = datetime.now().isoformat(timespec="seconds")
        self.confirmation_evidence = evidence
        self.order_id = f"ORD-{config.REFERENCE_DATE:%Y%m%d}-{self.retailer.retailer_id}-{self.call_id[-6:]}"
        return self.record()

    def cancel(self) -> None:
        if self.status != "CONFIRMED":
            self.status = "CANCELLED"

    # ------------------------------------------------------------ OMS record
    def record(self) -> dict:
        flags = []
        if self.total_value > config.ORDER_VALUE_REVIEW_MULTIPLE * self.retailer.typical_order_value:
            flags.append(f"value_above_{config.ORDER_VALUE_REVIEW_MULTIPLE}x_typical_order_value")
        return {
            "order_id": self.order_id,
            "call_id": self.call_id,
            "channel": "AI_TELECALLER",
            "order_date": config.REFERENCE_DATE.isoformat(),
            "confirmed_at": self.confirmed_at,
            "retailer_id": self.retailer.retailer_id,
            "retailer_name": self.retailer.name,
            "city": self.retailer.city,
            "distributor_id": self.retailer.distributor_id,
            "lines": [l.to_dict() for l in self.lines.values()],
            "total_units": self.total_units,
            "order_value_inr": self.total_value,
            "currency": "INR",
            "pricing_basis": "Distributor_Billing_Price_INR",
            "confirmation_status": self.status,
            "confirmation_evidence": self.confirmation_evidence,
            "read_back_count": self.read_back_count,
            "flags": flags,
        }
