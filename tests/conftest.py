"""Shared fixtures: never depend on VPS config/settings.yaml (often manual mode)."""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest

from config.config_manager import Settings, load_settings

ROOT = Path(__file__).resolve().parent.parent
EXAMPLE_SETTINGS_PATH = ROOT / "config" / "settings.yaml.example"


def copy_example_settings(dest: Path) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy(EXAMPLE_SETTINGS_PATH, dest)
    return dest


def load_example_settings() -> Settings:
    return load_settings(EXAMPLE_SETTINGS_PATH)


@pytest.fixture
def example_settings_path(tmp_path: Path) -> Path:
    return copy_example_settings(tmp_path / "settings.yaml")