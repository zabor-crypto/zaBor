import unittest

from replay import SharedAccount


class SharedAccountTest(unittest.TestCase):
    def setUp(self) -> None:
        self.account = SharedAccount(cash=120_000, margin_per_lot=25_000)
        self.account.submit("o-1", "north", 3)

    def test_collateral_is_shared(self) -> None:
        with self.assertRaisesRegex(ValueError, "collateral exhausted"):
            self.account.submit("o-2", "west", 2)
        self.assertEqual(self.account.available, 45_000)

    def test_fills_transfer_margin_and_charge_fees_once(self) -> None:
        self.account.fill("f-1", "o-1", 1, fee=370)
        self.assertEqual(
            self.account.balances(),
            {
                "cash": 119_630,
                "order_margin": 50_000,
                "position_margin": 25_000,
                "available": 44_630,
            },
        )
        with self.assertRaisesRegex(ValueError, "duplicate"):
            self.account.fill("f-1", "o-1", 1, fee=370)
        self.account.fill("f-2", "o-1", 2, fee=740)
        self.assertEqual(self.account.order_margin, 0)
        self.assertEqual(self.account.position_margin, 75_000)
        self.assertEqual(self.account.cash, 118_890)

    def test_funding_moves_cash_without_changing_margin(self) -> None:
        self.account.fill("f-1", "o-1", 1, fee=370)
        self.account.funding("funding-1", -220)
        with self.assertRaisesRegex(ValueError, "duplicate"):
            self.account.funding("funding-1", -220)
        self.assertEqual(self.account.cash, 119_410)
        self.assertEqual(self.account.position_margin, 25_000)
