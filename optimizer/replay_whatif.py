"""Replay-only knobs (not saved to settings). Attached to Settings for one simulate run."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from config.config_manager import Settings


@dataclass(frozen=True)
class ReplayWhatIf:
    stop_cooldown_min: int = 0
    max_trades_per_symbol_per_day: int | None = None
    sides: Literal["both", "long", "short"] = "both"
    entry_start_et: str | None = None
    entry_end_et: str | None = None

    def entry_minute_bounds(self) -> tuple[int | None, int | None]:
        """Minutes from midnight America/New_York for optional entry window."""
        start = _hhmm_to_minute(self.entry_start_et)
        end = _hhmm_to_minute(self.entry_end_et)
        return start, end


def _hhmm_to_minute(value: str | None) -> int | None:
    if not value:
        return None
    hour, minute = (int(part) for part in str(value).split(":", 1))
    return hour * 60 + minute


def attach_replay_whatif(settings: Settings, whatif: ReplayWhatIf | None) -> Settings:
    """Copy settings and stash replay-only options (ignored by live engine)."""
    copy = settings.model_copy(deep=True)
    object.__setattr__(copy, "_replay_whatif", whatif)
    return copy


def replay_whatif(settings: Settings) -> ReplayWhatIf | None:
    return getattr(settings, "_replay_whatif", None)