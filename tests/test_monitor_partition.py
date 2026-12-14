from live_trader.monitor_snapshot import partition_monitor_symbols


def test_partition_splits_watchlist_and_carried():
    cards = [
        {"symbol": "BE", "panel": "watchlist"},
        {"symbol": "IBIT", "panel": "carried_position"},
    ]
    out = partition_monitor_symbols(cards, ["BE", "NBIS", "ANT", "CABA"], 4)
    assert [c["symbol"] for c in out["watchlist_cards"]] == ["BE"]
    assert [c["symbol"] for c in out["carried_cards"]] == ["IBIT"]
    assert out["watchlist_max"] == 4