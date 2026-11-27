"""Turns (quantity, unit) as heard on the call into sellable units, or asks.

Handled without asking: pieces/packets/bottles, dozen (=12), and volume/weight
that divides exactly into the pack size (10 litres of Saffola Gold 1 L = 10 packs).
Always asks: box / carton / case / peti, because Product_Master has no
conversion, and anything that doesn't divide cleanly.
"""
from __future__ import annotations

from dataclasses import dataclass

from .data import Product

PIECE_UNITS = {
    "piece", "pieces", "pc", "pcs", "unit", "units", "packet", "packets", "pack", "packs", "bottle", "bottles",
    "sachet", "sachets", "jar", "jars", "tube", "tubes", "can", "cans", "pouch", "pouches", "nag", "peece",
    "1-litre pack", "5-litre pack", "sellable unit", "",
}
DOZEN_UNITS = {"dozen", "dozens", "darjan", "darjen", "doz", "dz"}
CONTAINER_UNITS = {"box", "boxes", "carton", "cartons", "case", "cases", "peti", "petti", "crate", "crates",
                   "bundle", "bundles", "outer", "outers", "dabba", "dibba", "patta", "strip", "strips"}
VOLUME_UNITS = {"litre": 1000, "litres": 1000, "liter": 1000, "liters": 1000, "l": 1000, "ltr": 1000,
                "lit": 1000, "ml": 1}
WEIGHT_UNITS = {"kg": 1000, "kgs": 1000, "kilo": 1000, "g": 1, "gm": 1, "gms": 1, "gram": 1, "grams": 1}


@dataclass
class QuantityResult:
    ok: bool
    units: int = 0
    note: str = ""
    needs_clarification: bool = False
    question: str = ""


def normalize(product: Product, quantity: float, unit: str | None) -> QuantityResult:
    unit = (unit or "piece").strip().lower()
    try:
        quantity = float(quantity)
    except (TypeError, ValueError):
        return QuantityResult(False, needs_clarification=True, question="Ask the retailer for an exact number.")
    if quantity <= 0:
        return QuantityResult(False, needs_clarification=True, question="Quantity must be a positive number; ask again.")

    if unit in CONTAINER_UNITS:
        return QuantityResult(
            False,
            needs_clarification=True,
            question=(
                f"There is no {unit}-to-piece conversion for {product.label} in the product master. "
                f"Do NOT assume a box size. Ask how many pieces ({product.selling_unit}) they want in total."
            ),
        )

    if unit in PIECE_UNITS or unit == product.selling_unit.lower():
        return _whole(quantity, product, f"{int(quantity)} x {product.selling_unit}")

    if unit in DOZEN_UNITS:
        return _whole(quantity * 12, product, f"{quantity:g} dozen = {quantity * 12:g} pieces")

    pack_amount, pack_base = product.pack_quantity
    factor = VOLUME_UNITS.get(unit) if pack_base == "ml" else WEIGHT_UNITS.get(unit) if pack_base == "g" else None
    if factor is None:
        return QuantityResult(
            False,
            needs_clarification=True,
            question=f"Unit '{unit}' does not apply to {product.label}. Confirm the number of {product.selling_unit}s.",
        )
    total = quantity * factor
    packs = total / pack_amount
    if abs(packs - round(packs)) > 1e-9:
        return QuantityResult(
            False,
            needs_clarification=True,
            question=(
                f"{quantity:g} {unit} is not a whole number of {product.pack_size} packs "
                f"({packs:.2f}). Ask how many packs they want."
            ),
        )
    return _whole(round(packs), product, f"{quantity:g} {unit} = {round(packs)} x {product.pack_size} pack")


def _whole(units: float, product: Product, note: str) -> QuantityResult:
    if abs(units - round(units)) > 1e-9:
        return QuantityResult(False, needs_clarification=True, question="Quantity must be a whole number of units.")
    units = int(round(units))
    if units < product.moq:
        return QuantityResult(False, needs_clarification=True, question=f"Minimum order is {product.moq} units.")
    return QuantityResult(True, units=units, note=note)
