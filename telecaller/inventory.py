"""Distributor stock with reservations.

One Inventory is shared by every call placed in the same calling day (in the app: the same browser
session), so stock confirmed for one retailer is no longer offered to the next retailer of that
distributor. Separate reviewers get separate copies, so they cannot drain each other's stock.
In production this becomes an atomic decrement in Redis / the distributor DMS.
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

    def opening(self, distributor_id: str, sku_id: str) -> int:
        return self._units.get((distributor_id, sku_id), 0)

    @property
    def reserved(self) -> dict[tuple[str, str], int]:
        return dict(self._reserved)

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
