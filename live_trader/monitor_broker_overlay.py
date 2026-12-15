"""Merge live Alpaca positions/stops into monitor cards (dashboard refresh)."""

from __future__ import annotations


def _stop_line(pos: dict) -> tuple[str | None, str | None]:
    if pos.get("stop_order_active") and pos.get("stop_price"):
        oid = str(pos.get("stop_order_id") or "")
        suffix = oid[-8:] if len(oid) >= 8 else (oid or "—")
        st = pos.get("stop_order_status") or "accepted"
        price = float(pos["stop_price"])
        return f"Stop at broker: ${price:.2f} ({suffix}, {st})", None
    eng = pos.get("engine_stop_level")
    if eng:
        return None, f"NO STOP ORDER at broker (engine ${float(eng):.2f})"
    return None, "NO STOP ORDER at broker"


def sync_monitor_cards_with_broker(payload: dict, open_positions: list[dict]) -> None:
    """Drop stale exit panels and attach broker truth from ``fetch_open_positions``."""
    by_symbol = {str(p["symbol"]).upper(): p for p in open_positions}
    open_set = set(by_symbol.keys())

    def touch(card: dict) -> None:
        sym = str(card.get("symbol", "")).upper()
        pos = by_symbol.get(sym)
        if pos is None:
            card["exit"] = None
            if str(card.get("engine_state", "")).upper() in {"IN_POSITION", "ENTERING", "EXITING"}:
                card["engine_state"] = "IDLE"
            return
        stop_status, stop_warning = _stop_line(pos)
        ex = dict(card.get("exit") or {})
        ex.update(
            {
                "side": pos.get("side"),
                "qty": pos.get("qty"),
                "entry_price": pos.get("entry_price"),
                "stop_price": pos.get("stop_price") or ex.get("stop_price"),
                "stop_order_active": pos.get("stop_order_active"),
                "stop_order_id": pos.get("stop_order_id"),
                "stop_order_status": pos.get("stop_order_status"),
                "unrealized_pl_usd": pos.get("unrealized_pl_usd"),
                "unrealized_pl_pct": pos.get("unrealized_pl_pct"),
            }
        )
        ex.pop("stop_status", None)
        ex.pop("stop_warning", None)
        if stop_status:
            ex["stop_status"] = stop_status
        elif stop_warning:
            ex["stop_warning"] = stop_warning
        card["exit"] = ex

    for card in payload.get("symbols") or []:
        touch(card)
    for card in payload.get("watchlist_cards") or []:
        touch(card)

    payload["_broker_open_symbols"] = sorted(open_set)