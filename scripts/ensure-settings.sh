#!/usr/bin/env bash
# Restore config/settings.yaml from the newest timestamped backup if git or deploy removed it.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
exec "$ROOT/.venv/bin/python" -c "
from config.config_manager import DEFAULT_SETTINGS_PATH, ensure_settings_file, restore_settings_from_latest_backup
path = DEFAULT_SETTINGS_PATH
if not path.exists():
    name = restore_settings_from_latest_backup(path)
    if name:
        print(f'restored settings.yaml from backup {name}')
ensure_settings_file(path)
print('settings.yaml present')
"