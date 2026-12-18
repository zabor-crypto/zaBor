# Shared Account Replay

Two fictional scanners submit orders to one synthetic account. The example uses invented integer amounts in cents and fixed margin per lot. It demonstrates pending-order reservations, the transfer of reserved margin to a position on partial and complete fills, and fees and funding as cash movements.

```sh
cd examples/shared_account_replay
python3 replay.py
python3 -m unittest -v
```

`replay.py` contains the fixture. Its outputs report cash, order margin, position margin and available collateral at each step. A scanner can be blocked even when its own order would fit in isolation, because another scanner is using the same collateral. The fixture is limited to long openings, reserves and charges. Exchange-specific margin, market impact, strategy signals and realized performance are outside its scope.
