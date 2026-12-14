"""Read Alpaca account equity for live position sizing."""

from __future__ import annotations


def read_account_equity(client) -> float:
    account = client.get_account()
    value = float(getattr(account, "equity", 0.0) or 0.0)
    if value <= 0:
        raise RuntimeError("account equity is empty")
    return value