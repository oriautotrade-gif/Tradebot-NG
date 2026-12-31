"""Load, validate, and atomically save config/settings.yaml."""

from __future__ import annotations

import os
import re
import shutil
import tempfile
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

DEFAULT_SETTINGS_PATH = Path(__file__).resolve().parent / "settings.yaml"
SETTINGS_CHANGELOG_NAME = "settings-changes.log"
SETTINGS_BACKUP_DIRNAME = "backups"
MAX_SETTINGS_BACKUPS = 200
_TIME = re.compile(r"^([01]\d|2[0-3]):[0-5]\d$")
_SYMBOL = re.compile(r"^[A-Z][A-Z0-9.\-]{0,9}$")
ALLOWED_TIMEFRAMES = ("3m", "4m", "5m", "10m", "rolling_5m")

# Only the dashboard may change these. Trainers read them in memory and never persist overrides.
USER_OWNED_SETTING_KEYS = (
    "reference_symbols",
    "simulation_days_per_stock",
    "optimizer_trials",
    "optimizer_bounds",
)

# Top-level keys each non-dashboard writer may update; None means no restriction (dashboard only).
SETTINGS_WRITE_SCOPE: dict[str, frozenset[str] | None] = {
    "dashboard": None,
    "dna_calibrator": frozenset({"automatic_profile"}),
    "learning_calibrator": frozenset({"simulator_physics"}),
    "learning_post_mortem": frozenset(),
    "test": None,
    "unknown": frozenset(),
}


def user_owned_setting_keys() -> tuple[str, ...]:
    return USER_OWNED_SETTING_KEYS


def settings_write_scope(source: str) -> frozenset[str] | None:
    return SETTINGS_WRITE_SCOPE.get(source, SETTINGS_WRITE_SCOPE["unknown"])


class SettingsDumper(yaml.SafeDumper):
    def ignore_aliases(self, data: object) -> bool:
        return True


def _represent_str(dumper: yaml.SafeDumper, data: str) -> yaml.nodes.ScalarNode:
    return dumper.represent_scalar("tag:yaml.org,2002:str", data, style='"')


SettingsDumper.add_representer(str, _represent_str)


class IntRange(BaseModel):
    model_config = ConfigDict(extra="forbid")
    min: int
    max: int

    @model_validator(mode="after")
    def _ordered(self) -> IntRange:
        if self.min > self.max:
            raise ValueError("min must be <= max")
        return self


class FloatRange(BaseModel):
    model_config = ConfigDict(extra="forbid")
    min: float = Field(ge=0)
    max: float = Field(ge=0)

    @model_validator(mode="after")
    def _ordered(self) -> FloatRange:
        if self.min > self.max:
            raise ValueError("min must be <= max")
        return self


class TradingHours(BaseModel):
    model_config = ConfigDict(extra="forbid")
    start: str = "09:30"
    end: str = "16:00"
    timezone: str = "America/New_York"

    @field_validator("start", "end")
    @classmethod
    def _clock(cls, value: str) -> str:
        if not _TIME.match(value):
            raise ValueError("time must be HH:MM")
        return value

    @model_validator(mode="after")
    def _window(self) -> TradingHours:
        try:
            ZoneInfo(self.timezone)
        except ZoneInfoNotFoundError as exc:
            raise ValueError(f"unknown timezone: {self.timezone}") from exc
        start_m = _minutes(self.start)
        end_m = _minutes(self.end)
        if start_m >= end_m:
            raise ValueError("trading start must be before end")
        return self


class TargetDnaProfile(BaseModel):
    model_config = ConfigDict(extra="forbid")
    calibrated_at: str | None = None
    calibrated_from_symbols: list[str] = Field(default_factory=list)
    target_adr_pct: float = Field(default=4.0, ge=0)
    target_intraday_5m_atr_pct: float = Field(default=0.45, ge=0)
    min_dollar_volume: int = Field(default=500_000_000, ge=0)
    max_spread_pct: float = Field(default=0.08, ge=0)
    min_stock_price: float = Field(default=15.0, gt=0)
    max_stock_price: float = Field(default=1000.0, gt=0)

    @field_validator("calibrated_at")
    @classmethod
    def _calibrated_at(cls, value: str | None) -> str | None:
        if value is not None and not value.strip():
            raise ValueError("calibrated_at must be null or a non-empty timestamp")
        return value

    @field_validator("calibrated_from_symbols")
    @classmethod
    def _symbols(cls, value: list[str]) -> list[str]:
        return _clean_symbols(value)

    @model_validator(mode="after")
    def _prices(self) -> TargetDnaProfile:
        if self.min_stock_price >= self.max_stock_price:
            raise ValueError("min_stock_price must be < max_stock_price")
        return self


class OptimizerBounds(BaseModel):
    model_config = ConfigDict(extra="forbid")
    timeframe_options: list[str] = Field(
        default_factory=lambda: ["3m", "4m", "5m", "10m", "rolling_5m"]
    )
    overextension_pct: FloatRange = Field(
        default_factory=lambda: FloatRange(min=1.5, max=5.0)
    )
    min_rvol: FloatRange = Field(default_factory=lambda: FloatRange(min=0.8, max=2.5))
    initial_stop_offset_pct: FloatRange = Field(
        default_factory=lambda: FloatRange(min=0.15, max=0.60)
    )
    trailing_step_pct: FloatRange = Field(
        default_factory=lambda: FloatRange(min=0.10, max=0.40)
    )
    stop_update_delay_sec: IntRange = Field(default_factory=lambda: IntRange(min=2, max=12))

    @field_validator("timeframe_options")
    @classmethod
    def _frames(cls, value: list[str]) -> list[str]:
        if not value:
            raise ValueError("timeframe_options must not be empty")
        unknown = [item for item in value if item not in ALLOWED_TIMEFRAMES]
        if unknown:
            raise ValueError(f"unsupported timeframes: {unknown}")
        if len(set(value)) != len(value):
            raise ValueError("duplicate timeframes")
        return value


class SimulatorPhysics(BaseModel):
    model_config = ConfigDict(extra="forbid")
    measured_latency_ms: int = Field(default=200, ge=0)
    measured_slippage_pct: float = Field(default=0.02, ge=0)
    stop_slippage_multiplier: float = Field(default=1.2, gt=0)
    auto_calibrate_physics: bool = True


class LearningSettings(BaseModel):
    model_config = ConfigDict(extra="forbid")
    auto_tighten_bounds: bool = False
    blacklist_poor_fill_symbols: bool = True
    max_allowed_sim_vs_live_drift_pct: float = Field(default=0.15, ge=0)


class TradeParamValues(BaseModel):
    """Live trade parameters (SimParams) — manual defaults or per-symbol overrides."""

    model_config = ConfigDict(extra="forbid")
    timeframe: str = "5m"
    open_buffer_mins: int = Field(default=5, ge=0, le=120)
    overextension_pct: float = Field(default=3.0, ge=0)
    min_rvol: float = Field(default=1.0, ge=0)
    initial_stop_offset_pct: float = Field(default=0.30, ge=0)
    trailing_step_pct: float = Field(default=0.20, ge=0)
    stop_update_delay_sec: int = Field(default=2, ge=0)
    dynamic_stop_mode: Literal["off", "tiered", "profit_lock"] = "off"
    tier_full_profit_pct: float = Field(default=0.45, gt=0)
    min_stop_offset_pct: float = Field(default=0.08, ge=0)
    profit_lock_arm_pct: float = Field(default=0.7, ge=0)
    profit_lock_pct: float = Field(default=0.7, ge=0)

    @field_validator("timeframe")
    @classmethod
    def _frame(cls, value: str) -> str:
        if value not in ALLOWED_TIMEFRAMES:
            raise ValueError(f"unsupported timeframe: {value}")
        return value


class ModeProfile(BaseModel):
    """DNA, risk, sizing, and trade rules for one trading mode."""

    model_config = ConfigDict(extra="forbid")
    daily_profit_target_pct: float = Field(default=2.0, ge=0)
    max_daily_loss_pct: float = Field(default=1.5, ge=0)
    max_trade_loss_pct: float = Field(default=0.6, ge=0)
    max_trades_per_day: int = Field(default=12, ge=1)
    min_position_value_usd: int = Field(default=2500, gt=0)
    max_daily_stocks: int = Field(default=4, ge=1)
    max_concurrent_positions: int = Field(default=1, ge=1)
    capital_allocation_mode: Literal["dynamic_concurrent", "fixed_per_stock"] = (
        "dynamic_concurrent"
    )
    reference_symbols: list[str] = Field(
        default_factory=lambda: ["NVDA", "TSLA", "AMD", "META"]
    )
    target_dna_profile: TargetDnaProfile = Field(default_factory=TargetDnaProfile)
    optimizer_bounds: OptimizerBounds = Field(default_factory=OptimizerBounds)
    open_buffer_mins: int = Field(default=5, ge=0, le=120)
    simulation_days_per_stock: int = Field(default=10, ge=1)
    optimizer_trials: int = Field(default=12, ge=1, le=500)
    min_traded_pnl_pct: float = Field(default=0.5, ge=0)
    fallback_fill_watchlist: bool = False
    watchlist_symbols: list[str] = Field(default_factory=list)
    trade_params: TradeParamValues = Field(default_factory=TradeParamValues)
    symbol_trade_params: dict[str, TradeParamValues] = Field(default_factory=dict)

    @field_validator("symbol_trade_params")
    @classmethod
    def _symbol_param_keys(cls, value: dict[str, TradeParamValues]) -> dict[str, TradeParamValues]:
        return {str(key).strip().upper(): item for key, item in value.items() if str(key).strip()}

    @field_validator("reference_symbols", "watchlist_symbols")
    @classmethod
    def _symbols(cls, value: list[str]) -> list[str]:
        return _clean_symbols(value)

    @model_validator(mode="after")
    def _watchlist_size(self) -> ModeProfile:
        if len(self.watchlist_symbols) > self.max_daily_stocks:
            raise ValueError("watchlist_symbols exceeds max_daily_stocks")
        return self


MODE_PROFILE_FIELDS = frozenset(ModeProfile.model_fields.keys())


def _snapshot_profile_from_flat(data: dict) -> dict:
    out = {key: data[key] for key in MODE_PROFILE_FIELDS if key in data}
    if "watchlist_symbols" not in out:
        out["watchlist_symbols"] = []
    if "trade_params" not in out:
        out["trade_params"] = TradeParamValues().model_dump()
    if "symbol_trade_params" not in out:
        out["symbol_trade_params"] = {}
    return out


# ModeProfile fields used only by picker / optimizer / DNA (automatic tab).
AUTOMATIC_ONLY_PROFILE_FIELDS = frozenset(
    {
        "reference_symbols",
        "target_dna_profile",
        "optimizer_bounds",
        "open_buffer_mins",
        "simulation_days_per_stock",
        "optimizer_trials",
        "min_traded_pnl_pct",
        "fallback_fill_watchlist",
    }
)

# Fields the live engine reads in manual mode (plus watchlist).
MANUAL_LIVE_PROFILE_FIELDS = frozenset(
    {
        "daily_profit_target_pct",
        "max_daily_loss_pct",
        "max_trade_loss_pct",
        "max_trades_per_day",
        "min_position_value_usd",
        "max_daily_stocks",
        "max_concurrent_positions",
        "capital_allocation_mode",
        "watchlist_symbols",
        "trade_params",
        "symbol_trade_params",
    }
)


class Settings(BaseModel):
    model_config = ConfigDict(extra="forbid")
    trading_mode: Literal["automatic", "manual"] = "automatic"
    automatic_profile: ModeProfile = Field(default_factory=ModeProfile)
    manual_profile: ModeProfile = Field(default_factory=ModeProfile)
    trading_environment: Literal["paper", "live"] = "paper"
    llm_provider: str = "openrouter"
    llm_model: str = "deepseek/deepseek-v4.1-flash"
    llm_enabled: bool = True
    daily_profit_target_pct: float = Field(default=2.0, ge=0)
    max_daily_loss_pct: float = Field(default=1.5, ge=0)
    max_trade_loss_pct: float = Field(default=0.6, ge=0)
    max_trades_per_day: int = Field(default=12, ge=1)
    min_position_value_usd: int = Field(default=2500, gt=0)
    max_daily_stocks: int = Field(default=4, ge=1)
    max_concurrent_positions: int = Field(default=1, ge=1)
    capital_allocation_mode: Literal["dynamic_concurrent", "fixed_per_stock"] = (
        "dynamic_concurrent"
    )
    trading_hours: TradingHours = Field(default_factory=TradingHours)
    reference_symbols: list[str] = Field(
        default_factory=lambda: ["NVDA", "TSLA", "AMD", "META"]
    )
    target_dna_profile: TargetDnaProfile = Field(default_factory=TargetDnaProfile)
    optimizer_bounds: OptimizerBounds = Field(default_factory=OptimizerBounds)
    simulator_physics: SimulatorPhysics = Field(default_factory=SimulatorPhysics)
    simulation_days_per_stock: int = Field(default=10, ge=1)
    learning_settings: LearningSettings = Field(default_factory=LearningSettings)
    open_buffer_mins: int = Field(
        default=5,
        ge=0,
        le=120,
        description="Minutes after the NY open before entries; not optimized.",
    )
    optimizer_trials: int = Field(default=12, ge=1, le=500)
    min_traded_pnl_pct: float = Field(
        default=0.5,
        ge=0,
        description="Walk keeps a name when its best replay day clears this % of entry notional.",
    )
    fallback_fill_watchlist: bool = Field(
        default=False,
        description="When on, fills empty watchlist slots with best replay scores below the keep floor.",
    )

    @model_validator(mode="before")
    @classmethod
    def _migrate_mode_profiles(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data
        if "automatic_profile" not in data:
            snap = _snapshot_profile_from_flat(data)
            data.setdefault("trading_mode", "automatic")
            data["automatic_profile"] = dict(snap)
            if "manual_profile" not in data:
                manual = dict(snap)
                manual["watchlist_symbols"] = []
                data["manual_profile"] = manual
        return data

    @model_validator(mode="before")
    @classmethod
    def _migrate_open_buffer(cls, data: Any) -> Any:
        """Move legacy optimizer open-buffer range to the single DNA+risk field."""
        if not isinstance(data, dict):
            return data
        bounds = data.get("optimizer_bounds")
        if isinstance(bounds, dict) and "open_buffer_mins" in bounds:
            legacy = bounds.pop("open_buffer_mins")
            if "open_buffer_mins" not in data:
                if isinstance(legacy, dict):
                    data["open_buffer_mins"] = int(legacy.get("min", 5))
                elif isinstance(legacy, int):
                    data["open_buffer_mins"] = legacy
        return data

    @field_validator("llm_provider", "llm_model")
    @classmethod
    def _non_empty(cls, value: str) -> str:
        text = value.strip()
        if not text:
            raise ValueError("must not be empty")
        return text

    @field_validator("reference_symbols")
    @classmethod
    def _reference_symbols(cls, value: list[str]) -> list[str]:
        return _clean_symbols(value)

TIMEFRAME_HELP = {
    "3m": "Breakout levels are the high and low of the previous completed 3-minute bar.",
    "4m": "Breakout levels are the high and low of the previous completed 4-minute bar.",
    "5m": "Breakout levels are the high and low of the previous completed 5-minute bar.",
    "10m": "Breakout levels are the high and low of the previous completed 10-minute bar.",
    "rolling_5m": "Breakout levels are the high and low of the last five 1-minute bars, updated every minute.",
}

# Every enumerated setting the dashboard edits: dotted path -> allowed value -> what it does.
# Keys must match the Literal types and ALLOWED_TIMEFRAMES exactly.
SETTING_CHOICES: dict[str, dict[str, str]] = {
    "trading_mode": {
        "automatic": "The picker, premarket trainer, and optimizer choose names and parameters.",
        "manual": "You choose symbols and parameters by hand; nightly jobs do not change them.",
    },
    "trading_environment": {
        "paper": "Orders go to the Alpaca paper account; no real money moves.",
        "live": "Orders go to the Alpaca live account with real money. Saving asks twice and restarts the engine.",
    },
    "capital_allocation_mode": {
        "dynamic_concurrent": "Each entry gets the cash divided by max_concurrent_positions "
        "(1 slot uses all of it), then the margin cap.",
        "fixed_per_stock": "Each entry gets the cash divided by max_daily_stocks, "
        "whether or not other positions are open, then the margin cap.",
    },
    "optimizer_bounds.timeframe_options": TIMEFRAME_HELP,
}
MULTI_CHOICE_SETTINGS = frozenset({"optimizer_bounds.timeframe_options"})


def setting_choices() -> dict[str, dict]:
    return {
        path: {
            "multiple": path in MULTI_CHOICE_SETTINGS,
            "values": [{"value": value, "help": text} for value, text in meanings.items()],
        }
        for path, meanings in SETTING_CHOICES.items()
    }


def _minutes(value: str) -> int:
    hour, minute = value.split(":")
    return int(hour) * 60 + int(minute)


def _clean_symbols(value: list[str]) -> list[str]:
    cleaned: list[str] = []
    for item in value:
        if not isinstance(item, str):
            raise ValueError("symbol must be a string")
        symbol = item.strip().upper()
        if not _SYMBOL.match(symbol):
            raise ValueError(f"invalid symbol: {item}")
        cleaned.append(symbol)
    if len(set(cleaned)) != len(cleaned):
        raise ValueError("duplicate symbols")
    return cleaned


def settings_backup_dir(settings_path: Path) -> Path:
    return settings_path.parent / SETTINGS_BACKUP_DIRNAME


def backup_settings_file(settings_path: Path) -> Path | None:
    """Copy the live settings file to config/backups/settings-<UTC timestamp>.yaml."""
    if not settings_path.exists():
        return None
    folder = settings_backup_dir(settings_path)
    folder.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    dest = folder / f"settings-{stamp}.yaml"
    shutil.copy2(settings_path, dest)
    backups = sorted(folder.glob("settings-*.yaml"), key=lambda item: item.stat().st_mtime)
    while len(backups) > MAX_SETTINGS_BACKUPS:
        backups.pop(0).unlink(missing_ok=True)
    return dest


def restore_settings_from_latest_backup(settings_path: Path) -> str | None:
    """If settings.yaml is missing, restore the newest timestamped backup. Returns backup name."""
    if settings_path.exists():
        return None
    folder = settings_backup_dir(settings_path)
    if not folder.is_dir():
        return None
    candidates = sorted(folder.glob("settings-*.yaml"), key=lambda item: item.stat().st_mtime, reverse=True)
    if not candidates:
        return None
    source = candidates[0]
    shutil.copy2(source, settings_path)
    os.chmod(settings_path, 0o600)
    append_settings_changelog(
        settings_path,
        source="settings_backup",
        actor="auto_restore",
        summary=f"restored missing file from {source.name}",
    )
    return source.name


def ensure_settings_file(settings_path: Path | None = None) -> Path:
    path = Path(settings_path) if settings_path is not None else DEFAULT_SETTINGS_PATH
    if not path.exists():
        restore_settings_from_latest_backup(path)
    if not path.exists():
        raise FileNotFoundError(
            f"{path} is missing and no backup exists under {settings_backup_dir(path)}"
        )
    return path


def _active_profile_key(data: dict) -> str:
    return "manual_profile" if data.get("trading_mode") == "manual" else "automatic_profile"


def _settings_top_profile_keys() -> frozenset[str]:
    return frozenset(MODE_PROFILE_FIELDS) & frozenset(Settings.model_fields.keys())


def _changed_profile_fields(changes: dict) -> set[str]:
    touched: set[str] = set()
    for key in ("automatic_profile", "manual_profile"):
        block = changes.get(key)
        if isinstance(block, dict):
            touched |= set(block.keys())
    touched |= set(changes.keys())
    return touched & set(MODE_PROFILE_FIELDS)


def _nested_profile_patch_keys(changes: dict | None, active_key: str) -> set[str]:
    if not changes:
        return set()
    block = changes.get(active_key)
    if isinstance(block, dict):
        return set(block.keys())
    return set()


def _coalesce_settings_dict(
    data: dict,
    *,
    profile_overrides: set[str] | None = None,
    changes: dict | None = None,
) -> dict:
    """Keep top-level fields and the active profile bucket aligned (profile is the source of truth)."""
    merged = dict(data)
    key = _active_profile_key(merged)
    profile = dict(merged.get(key) or {})
    top_keys = _settings_top_profile_keys()
    overrides = profile_overrides or set()
    nested = _nested_profile_patch_keys(changes, key)
    for name in MODE_PROFILE_FIELDS:
        if name in top_keys:
            if name in overrides and name in merged and name not in nested:
                profile[name] = merged[name]
            if name in profile:
                merged[name] = profile[name]
            elif name in merged:
                profile[name] = merged[name]
        elif name in profile:
            continue
        elif name in merged:
            profile.setdefault(name, merged[name])
    merged[key] = profile
    return merged


def finalize_settings(settings: Settings) -> Settings:
    """Expose the active mode's parameters on the top-level Settings fields."""
    active = settings.manual_profile if settings.trading_mode == "manual" else settings.automatic_profile
    updates = {name: getattr(active, name) for name in _settings_top_profile_keys()}
    return settings.model_copy(update=updates)


def load_settings(path: Path | None = None) -> Settings:
    settings_path = ensure_settings_file(path)
    raw = yaml.safe_load(settings_path.read_text(encoding="utf-8"))
    if raw is None:
        raw = {}
    if not isinstance(raw, dict):
        raise ValueError("settings root must be a mapping")
    return finalize_settings(Settings.model_validate(_coalesce_settings_dict(raw, profile_overrides=set())))


def settings_changelog_path(settings_path: Path) -> Path:
    return settings_path.parent / SETTINGS_CHANGELOG_NAME


def _settings_diff(before: Settings | None, after: Settings) -> str:
    if before is None:
        return "initial write"
    left = before.model_dump()
    right = after.model_dump()
    changed: list[str] = []

    def walk(prefix: str, a: Any, b: Any) -> None:
        if a == b:
            return
        if isinstance(a, dict) and isinstance(b, dict):
            keys = sorted(set(a) | set(b))
            for key in keys:
                walk(f"{prefix}.{key}" if prefix else key, a.get(key), b.get(key))
            return
        changed.append(f"{prefix}={b!r}")

    walk("", left, right)
    return "; ".join(changed) if changed else "no changes"


def append_settings_changelog(
    settings_path: Path,
    *,
    source: str,
    actor: str,
    summary: str,
) -> None:
    line = (
        f"{datetime.now(timezone.utc).isoformat()}\t{source}\t{actor}\t{summary}\n"
    )
    changelog = settings_changelog_path(settings_path)
    changelog.parent.mkdir(parents=True, exist_ok=True)
    with changelog.open("a", encoding="utf-8") as handle:
        handle.write(line)
        handle.flush()
        os.fsync(handle.fileno())


def _enforce_write_scope(before: Settings, after: Settings, source: str) -> Settings:
    allowed = settings_write_scope(source)
    if allowed is None:
        return after
    merged = after.model_dump()
    previous = before.model_dump()
    for key in previous:
        if key not in allowed:
            merged[key] = previous[key]
    return Settings.model_validate(merged)


def _deferred_settings_post_save(
    before: Settings | None,
    validated: Settings,
    settings_path: Path,
    *,
    source: str,
    actor: str,
) -> None:
    try:
        _append_settings_changelog(before, validated, settings_path, source=source, actor=actor)
    except Exception:
        pass


def save_settings(
    settings: Settings,
    path: Path | None = None,
    *,
    source: str = "unknown",
    actor: str = "system",
    before: Settings | None = None,
    defer_post_save: bool = False,
    collect_timings: bool = False,
) -> dict[str, float] | None:
    """Validate, then replace the YAML file in one atomic rename."""
    timings: dict[str, float] = {}
    wall = time.perf_counter()

    def mark(label: str, start: float) -> None:
        if collect_timings:
            timings[label] = round((time.perf_counter() - start) * 1000.0, 2)

    settings_path = Path(path) if path is not None else DEFAULT_SETTINGS_PATH
    t0 = time.perf_counter()
    if before is None and settings_path.exists():
        before = load_settings(settings_path)
    mark("load_before_ms", t0)

    t0 = time.perf_counter()
    payload = _coalesce_settings_dict(
        settings.model_dump(),
        profile_overrides=_settings_top_profile_keys(),
    )
    validated = finalize_settings(Settings.model_validate(payload))
    if before is not None:
        validated = _enforce_write_scope(before, validated, source)
        validated = finalize_settings(validated)
    mark("validate_ms", t0)

    t0 = time.perf_counter()
    if source == "dashboard" and settings_path.exists():
        backup_settings_file(settings_path)
    mark("backup_ms", t0)

    t0 = time.perf_counter()
    payload = validated.model_dump(mode="python")
    text = yaml.dump(
        payload,
        Dumper=SettingsDumper,
        sort_keys=False,
        allow_unicode=True,
        default_flow_style=False,
    )
    settings_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        dir=settings_path.parent,
        prefix=f".{settings_path.name}.",
        suffix=".tmp",
    )
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_name, settings_path)
        dir_fd = os.open(settings_path.parent, os.O_RDONLY)
        try:
            os.fsync(dir_fd)
        finally:
            os.close(dir_fd)
    except Exception:
        try:
            os.unlink(tmp_name)
        except FileNotFoundError:
            pass
        raise
    mark("atomic_write_ms", t0)

    t0 = time.perf_counter()
    if defer_post_save:
        snapshot_before = before
        snapshot_validated = validated
        threading.Thread(
            target=_deferred_settings_post_save,
            args=(snapshot_before, snapshot_validated, settings_path),
            kwargs={"source": source, "actor": actor},
            name="settings-post-save",
            daemon=True,
        ).start()
        mark("defer_post_save_ms", t0)
    else:
        _append_settings_changelog(before, validated, settings_path, source=source, actor=actor)
        mark("changelog_ms", t0)

    if collect_timings:
        timings["total_ms"] = round((time.perf_counter() - wall) * 1000.0, 2)
        return timings
    return None


def _append_settings_changelog(
    before: Settings | None,
    validated: Settings,
    settings_path: Path,
    *,
    source: str,
    actor: str,
) -> None:
    summary = _settings_diff(before, validated)
    append_settings_changelog(settings_path, source=source, actor=actor, summary=summary)


def _deep_merge_settings(base: dict[str, Any], patch: dict[str, Any]) -> dict[str, Any]:
    merged = dict(base)
    for key, value in patch.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge_settings(merged[key], value)
        else:
            merged[key] = value
    return merged


def update_settings(
    path: Path,
    changes: dict[str, Any],
    *,
    source: str = "unknown",
    actor: str = "system",
) -> Settings:
    """Validate a top-level patch and save it. Invalid patches leave the file untouched."""
    current = load_settings(path).model_dump()
    merged = _deep_merge_settings(current, changes)
    coalesced = _coalesce_settings_dict(
        merged,
        profile_overrides=_changed_profile_fields(changes),
        changes=changes,
    )
    validated = finalize_settings(Settings.model_validate(coalesced))
    save_settings(validated, path, source=source, actor=actor)
    return validated
