"""Dashboard watchlist alert when manual symbols exist but active mode is automatic."""

from __future__ import annotations

from config.config_manager import ModeProfile, Settings
from web_dashboard.app import _watchlist_alert


def test_empty_db_watchlist_with_saved_manual_symbols_warns_active_mode():
    settings = Settings(
        trading_mode="automatic",
        manual_profile=ModeProfile(watchlist_symbols=["BE", "NBIS", "AAOI", "CRCL"]),
    )
    alert = _watchlist_alert([], settings)
    assert alert is not None
    assert "Automatic" in alert["message"]
    assert "BE" in alert["message"]
    assert "Manual" in alert["message"]


def test_manual_mode_empty_list_uses_generic_message():
    settings = Settings(trading_mode="manual", manual_profile=ModeProfile(watchlist_symbols=[]))
    alert = _watchlist_alert([], settings)
    assert alert is not None
    assert "No stocks on today's watchlist" in alert["message"]