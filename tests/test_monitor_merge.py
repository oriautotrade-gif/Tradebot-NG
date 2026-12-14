from live_trader.monitor_snapshot import merge_monitor_symbol_lists


def test_merge_prefers_engine_fills_gaps_from_fallback():
    engine = [{"symbol": "BE", "entry": {"status": "Engine"}}]
    fallback = [
        {"symbol": "BE", "entry": {"status": "Fallback"}},
        {"symbol": "NBIS", "entry": {"status": "Fallback"}},
    ]
    merged = merge_monitor_symbol_lists(engine, fallback, ["BE", "NBIS"])
    assert [c["symbol"] for c in merged] == ["BE", "NBIS"]
    assert merged[0]["entry"]["status"] == "Engine"
    assert merged[1]["entry"]["status"] == "Fallback"