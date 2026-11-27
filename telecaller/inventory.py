"""Distributor stock with reservations.

Each call session gets its own Inventory copy (cheap: 200 integers), so two
people using the demo at once cannot drain each other's stock. In production
this becomes an atomic decrement in Redis / the distributor DMS.
"""
from __future__ import annotations

from .data import DataStore


class Inventory:
    def __init__(self, store: DataStore):
        self._units = {k: v.units for k, v in store.stock.items()}
        self._reserved: dict[tuple[str, str], int] = {}

    def available(self, distributor_id: str, sku_id: str) -> int:
        key = (distributor_id, sku_id)
        return max(0, self._units.get(key, 0) - self._reserved.get(key, 0))

    def status(self, distributor_id: str, sku_id: str) -> str:
        units = self.available(distributor_id, sku_id)
        if units == 0:
            return "Out of stock"
        if units <= 20:
            return "Low stock"
        return "Available"

    def reserve(self, distributor_id: str, items: dict[str, int]) -> None:
        """Reserve all lines atomically or none (raises ValueError)."""
        short = {sku: qty for sku, qty in items.items() if qty > self.available(distributor_id, sku)}
        if short:
            raise ValueError(f"Insufficient stock for {short}")
        for sku, qty in items.items():
            key = (distributor_id, sku)
            self._reserved[key] = self._reserved.get(key, 0) + qty
