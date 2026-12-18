"""Small deterministic synthetic ledger example, with all balances in cents."""

import json
from dataclasses import dataclass


@dataclass(frozen=True)
class Order:
    scanner: str
    remaining_lots: int


class SharedAccount:
    def __init__(self, cash: int, margin_per_lot: int) -> None:
        self.cash = cash
        self.margin_per_lot = margin_per_lot
        self.orders: dict[str, Order] = {}
        self.filled_lots = 0
        self.event_ids: set[str] = set()

    @property
    def order_margin(self) -> int:
        return sum(order.remaining_lots for order in self.orders.values()) * self.margin_per_lot

    @property
    def position_margin(self) -> int:
        return self.filled_lots * self.margin_per_lot

    @property
    def available(self) -> int:
        return self.cash - self.order_margin - self.position_margin

    def submit(self, order_id: str, scanner: str, lots: int) -> None:
        if order_id in self.event_ids or lots < 1:
            raise ValueError("duplicate order or invalid size")
        if lots * self.margin_per_lot > self.available:
            raise ValueError("account collateral exhausted")
        self.orders[order_id] = Order(scanner, lots)
        self.event_ids.add(order_id)

    def fill(self, event_id: str, order_id: str, lots: int, fee: int) -> None:
        order = self.orders.get(order_id)
        if (
            event_id in self.event_ids
            or order is None
            or not 1 <= lots <= order.remaining_lots
            or fee < 0
        ):
            raise ValueError("duplicate or invalid fill")
        if fee > self.available:
            raise ValueError("insufficient collateral for fee")
        self.cash -= fee
        self.filled_lots += lots
        remaining = order.remaining_lots - lots
        if remaining:
            self.orders[order_id] = Order(order.scanner, remaining)
        else:
            del self.orders[order_id]
        self.event_ids.add(event_id)

    def funding(self, event_id: str, signed_cash_movement: int) -> None:
        if event_id in self.event_ids or not self.filled_lots:
            raise ValueError("duplicate funding event or no open position")
        self.cash += signed_cash_movement
        self.event_ids.add(event_id)

    def balances(self) -> dict[str, int]:
        return {
            "cash": self.cash,
            "order_margin": self.order_margin,
            "position_margin": self.position_margin,
            "available": self.available,
        }


if __name__ == "__main__":
    account = SharedAccount(cash=120_000, margin_per_lot=25_000)
    account.submit("o-1", "north", 3)
    account.submit("o-2", "west", 1)
    stages = {"after_reservations": account.balances()}
    account.fill("f-1", "o-1", 1, fee=370)
    stages["after_partial_fill"] = account.balances()
    account.fill("f-2", "o-1", 2, fee=740)
    stages["after_complete_fill"] = account.balances()
    account.funding("funding-1", signed_cash_movement=-220)
    stages["after_funding"] = account.balances()
    print(json.dumps({"synthetic": True, "balances_in_cents": stages}, indent=2))
