"""Loads the synthetic Excel workbook into typed, in-memory records.

Master data (retailers, products, history, preferences) is read-only.
Inventory is copied per call session (see inventory.py) so that concurrent
users of the demo app never interfere with each other.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import pandas as pd

from . import config


@dataclass(frozen=True)
class Product:
    sku_id: str
    brand: str
    name: str
    pack_size: str
    category: str
    mrp: float
    price: float  # distributor billing price, used for order value
    selling_unit: str
    moq: int

    @property
    def label(self) -> str:
        return f"{self.name} {self.pack_size}"

    @property
    def pack_quantity(self) -> tuple[float, str]:
        """Pack size as (amount, base unit) with base unit in {'ml', 'g'}."""
        return parse_pack_size(self.pack_size)

    @property
    def retailer_margin(self) -> float:
        return round(self.mrp - self.price, 2)


@dataclass(frozen=True)
class Retailer:
    retailer_id: str
    name: str
    city: str
    state: str
    language: str
    outlet_type: str
    segment: str
    distributor_id: str
    contact_id: str
    monthly_sales: float
    # preferences
    calling_window: str
    preferred_brands: tuple[str, ...]
    purchase_frequency_days: int
    typical_order_value: float
    cross_sell_hint: str
    do_not_call: bool

    @property
    def address_as(self) -> str:
        """How the agent addresses the owner, e.g. 'Sharma ji'."""
        first = self.name.split()[0]
        surnames = {"Sharma", "Gupta", "Patel", "Kumar", "Mohammed", "Jain", "Agarwal", "Shah", "Reddy", "Singh", "Iyer"}
        return f"{first} ji" if first in surnames else "ji"

    @property
    def window(self) -> tuple[int, int]:
        start, end = self.calling_window.split("-")
        return int(start.split(":")[0]), int(end.split(":")[0])


@dataclass(frozen=True)
class HistoryLine:
    retailer_id: str
    sku_id: str
    order_date: str
    last_qty: int
    previous_qty: int
    avg_monthly_qty: int
    days_since: int


@dataclass(frozen=True)
class StockRecord:
    distributor_id: str
    sku_id: str
    units: int
    status: str
    last_updated: str


@dataclass
class DataStore:
    retailers: dict[str, Retailer]
    products: dict[str, Product]
    history: dict[str, list[HistoryLine]]  # retailer_id -> lines
    stock: dict[tuple[str, str], StockRecord]  # (distributor_id, sku_id) -> record
    scenarios: list[dict]
    data_issues: list[str] = field(default_factory=list)

    # ------------------------------------------------------------ lookups
    def retailer(self, retailer_id: str) -> Retailer:
        return self.retailers[retailer_id]

    def product(self, sku_id: str) -> Product:
        return self.products[sku_id]

    def history_for(self, retailer_id: str) -> list[HistoryLine]:
        return self.history.get(retailer_id, [])

    def stock_for(self, distributor_id: str, sku_id: str) -> StockRecord | None:
        return self.stock.get((distributor_id, sku_id))


def parse_pack_size(text: str) -> tuple[float, str]:
    t = text.strip().lower().replace("litres", "litre").replace("liter", "litre")
    num = float("".join(ch for ch in t if ch.isdigit() or ch == ".") or 0)
    if "litre" in t or t.endswith(" l"):
        return num * 1000, "ml"
    if "kg" in t:
        return num * 1000, "g"
    if "ml" in t:
        return num, "ml"
    if "g" in t:
        return num, "g"
    return num, "unit"


def _as_bool(v) -> bool:
    return str(v).strip().lower() in {"yes", "y", "true", "1"}


@lru_cache(maxsize=4)
def load_store(path: str | Path = config.DATA_FILE) -> DataStore:
    x = pd.read_excel(path, sheet_name=None, dtype=object)
    rm = x["Retailer_Master"]
    rp = x["Retailer_Preferences"].set_index("Retailer_ID")
    pm = x["Product_Master"]
    ph = x["Purchase_History"]
    di = x["Distributor_Inventory"]
    cs = x["Call_Scenarios"]

    products = {
        r.SKU_ID: Product(
            sku_id=r.SKU_ID,
            brand=r.Brand,
            name=r.Product_Name,
            pack_size=r.Pack_Size,
            category=r.Category,
            mrp=float(r.MRP_INR),
            price=float(r.Distributor_Billing_Price_INR),
            selling_unit=r.Selling_Unit,
            moq=int(r.MOQ_Units),
        )
        for r in pm.itertuples(index=False)
    }

    retailers = {}
    for r in rm.itertuples(index=False):
        p = rp.loc[r.Retailer_ID]
        retailers[r.Retailer_ID] = Retailer(
            retailer_id=r.Retailer_ID,
            name=r.Retailer_Name,
            city=r.City,
            state=r.State,
            language=r.Preferred_Language,
            outlet_type=r.Outlet_Type,
            segment=r.Retailer_Segment,
            distributor_id=r.Distributor_ID,
            contact_id=r.Synthetic_Contact_ID,
            monthly_sales=float(r.Estimated_Monthly_Sales_INR),
            calling_window=str(p.Preferred_Calling_Window),
            preferred_brands=tuple(b.strip() for b in str(p.Preferred_Brands).split(",")),
            purchase_frequency_days=int(p.Purchase_Frequency_Days),
            typical_order_value=float(p.Typical_Order_Value_INR),
            cross_sell_hint=str(p.Cross_Sell_Opportunity),
            do_not_call=_as_bool(p.Do_Not_Call_Flag),
        )

    history: dict[str, list[HistoryLine]] = {}
    for r in ph.itertuples(index=False):
        history.setdefault(r.Retailer_ID, []).append(
            HistoryLine(
                retailer_id=r.Retailer_ID,
                sku_id=r.SKU_ID,
                order_date=str(r.Order_Date)[:10],
                last_qty=int(r.Last_Order_Quantity_Units),
                previous_qty=int(r.Previous_Order_Quantity_Units),
                avg_monthly_qty=int(r.Average_Monthly_Quantity_Units),
                days_since=int(r.Days_Since_Last_Order),
            )
        )

    stock = {
        (r.Distributor_ID, r.SKU_ID): StockRecord(
            distributor_id=r.Distributor_ID,
            sku_id=r.SKU_ID,
            units=int(r.Available_Stock_Units),
            status=str(r.Stock_Status),
            last_updated=str(r.Last_Updated)[:10],
        )
        for r in di.itertuples(index=False)
    }

    scenarios = cs.to_dict(orient="records")
    store = DataStore(retailers, products, history, stock, scenarios)
    store.data_issues = audit(store)
    return store


def audit(store: DataStore) -> list[str]:
    """Data-quality findings that shaped the design (surfaced in the UI and README)."""
    issues = []
    dnc = [r.retailer_id for r in store.retailers.values() if r.do_not_call]
    issues.append(f"Do-Not-Call retailers {', '.join(dnc)} are excluded from calling (R001 is the brief's 'Sharma ji' example).")
    names = pd.Series([r.name for r in store.retailers.values()])
    dups = int(names.duplicated().sum())
    if dups:
        issues.append(f"{dups} retailer names are duplicates (e.g. 'Mahalaxmi Mart' x3): identify by Retailer_ID and confirm city, never by name.")
    oos = [k for k, v in store.stock.items() if v.units == 0]
    issues.append(f"{len(oos)} distributor-SKU pairs are out of stock; the agent offers in-stock substitutes only.")
    overlap = [v for v in store.stock.values() if v.status == "Available" and v.units <= 20]
    if overlap:
        issues.append("Stock_Status labels overlap (11-20 units appear as both 'Available' and 'Low stock'): decisions use unit counts, not labels.")
    # cross-sell labels that are already being bought
    stale = 0
    family = {
        "Saffola Oats cross-sell": {"P009", "P010", "P011"},
        "Livon / Set Wet personal care cross-sell": {"P012", "P013", "P014", "P015"},
    }
    for r in store.retailers.values():
        bought = {h.sku_id for h in store.history_for(r.retailer_id)}
        skus = family.get(r.cross_sell_hint)
        if skus and bought & skus:
            stale += 1
    issues.append(f"{stale} 'Cross_Sell_Opportunity' labels point at brands the retailer already buys: labels are treated as hints and re-validated against history.")
    issues.append("No box/case-to-piece conversion exists in Product_Master: the agent asks instead of guessing.")
    issues.append(f"Snapshot date inferred as {config.REFERENCE_DATE} (Order_Date + Days_Since_Last_Order, and inventory Last_Updated).")
    return issues
