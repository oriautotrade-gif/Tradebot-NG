"""Load, validate, and atomically save config/settings.yaml."""

from __future__ import annotations

import os
import re
import shutil
import tempfile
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
    "dna_calibrator": frozenset({"target_dna_profile"}),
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


class Settings(BaseModel):
    model_config = ConfigDict(extra="forbid")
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


def load_settings(path: Path | None = None) -> Settings:
    settings_path = ensure_settings_file(path)
    raw = yaml.safe_load(settings_path.read_text(encoding="utf-8"))
    if raw is None:
        raw = {}
    if not isinstance(raw, dict):
        raise ValueError("settings root must be a mapping")
    return Settings.model_validate(raw)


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


def save_settings(
    settings: Settings,
    path: Path | None = None,
    *,
    source: str = "unknown",
    actor: str = "system",
) -> None:
    """Validate, then replace the YAML file in one atomic rename."""
    settings_path = Path(path) if path is not None else DEFAULT_SETTINGS_PATH
    before: Settings | None = None
    if settings_path.exists():
        before = load_settings(settings_path)
    validated = Settings.model_validate(settings.model_dump())
    if before is not None:
        validated = _enforce_write_scope(before, validated, source)
    if source == "dashboard" and settings_path.exists():
        backup_settings_file(settings_path)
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
    _append_settings_changelog(before, validated, settings_path, source=source, actor=actor)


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
    validated = Settings.model_validate(merged)
    save_settings(validated, path, source=source, actor=actor)
    return validated
