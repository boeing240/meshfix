from __future__ import annotations

SETTINGS_VERSION = 2
SCHEMA_KEY = "schema/version"

INSPECTOR_MIN_WIDTH = 280
INSPECTOR_MAX_WIDTH = 460
INSPECTOR_DEFAULT_WIDTH = 360

REPAIR_LIMITS = {
    "fragment_fraction": (0.0, 100.0, False),
    "hole_size": (0.0, 1_000_000.0, False),
    "smooth_steps": (1, 100, True),
    "decimate_threshold": (1000, 10_000_000, True),
    "decimate_target": (1000, 10_000_000, True),
}
RECENT_LIMIT = 5
RECENT_KEY = "files/recent"


def recent_files(settings) -> list[str]:
    raw = settings.value(RECENT_KEY, [])
    if isinstance(raw, str):
        raw = [raw] if raw else []
    result: list[str] = []
    for item in raw or []:
        text = str(item)
        if text and text not in result:
            result.append(text)
    return result[:RECENT_LIMIT]


def add_recent_file(settings, path: str) -> list[str]:
    text = str(path)
    if not text:
        return recent_files(settings)
    items = [text] + [p for p in recent_files(settings) if p != text]
    items = items[:RECENT_LIMIT]
    settings.setValue(RECENT_KEY, items)
    settings.sync()
    return items


def clear_recent_files(settings) -> None:
    settings.remove(RECENT_KEY)
    settings.sync()


def _clamp_repair(settings, key: str) -> None:
    limits = REPAIR_LIMITS.get(key)
    if limits is None:
        return
    lo, hi, integer = limits
    raw = settings.value(f"repair/{key}")
    if raw is None:
        return
    try:
        value = int(raw) if integer else float(raw)
    except (TypeError, ValueError):
        settings.remove(f"repair/{key}")
        return
    value = max(lo, min(hi, value))
    settings.setValue(f"repair/{key}", value)


def _migrate_v0_to_v1(settings) -> None:
    for key in REPAIR_LIMITS:
        _clamp_repair(settings, key)
    for key in ("window/inspector_width", "ui/inspector_width"):
        raw = settings.value(key)
        if raw is None:
            continue
        try:
            width = int(raw)
        except (TypeError, ValueError):
            settings.remove(key)
            continue
        settings.setValue(
            key, max(INSPECTOR_MIN_WIDTH, min(INSPECTOR_MAX_WIDTH, width))
        )


def _migrate_v1_to_v2(settings) -> None:
    settings.setValue("ui/sections/ai_assistant", False)


def migrate(settings) -> int:
    try:
        version = int(settings.value(SCHEMA_KEY, 0) or 0)
    except (TypeError, ValueError):
        version = 0
    if version < 1:
        _migrate_v0_to_v1(settings)
        version = 1
    if version < 2:
        _migrate_v1_to_v2(settings)
        version = 2
    if version != SETTINGS_VERSION:
        version = SETTINGS_VERSION
    settings.setValue(SCHEMA_KEY, version)
    return version


def inspector_width(settings, default: int = INSPECTOR_DEFAULT_WIDTH) -> int:
    try:
        width = int(settings.value("window/inspector_width", default))
    except (TypeError, ValueError):
        width = default
    return max(INSPECTOR_MIN_WIDTH, min(INSPECTOR_MAX_WIDTH, width))


def repair_values(settings, defaults: dict) -> dict:
    values = dict(defaults)
    for key, default in defaults.items():
        limits = REPAIR_LIMITS.get(key)
        if limits is None:
            values[key] = settings.value(f"repair/{key}", default, type=bool)
            continue
        lo, hi, integer = limits
        try:
            raw = settings.value(f"repair/{key}", default)
            value = int(raw) if integer else float(raw)
        except (TypeError, ValueError):
            value = default
        values[key] = max(lo, min(hi, value))
    return values


def save_repair_values(settings, values: dict) -> None:
    for key, value in values.items():
        if key not in REPAIR_LIMITS and not isinstance(value, bool):
            continue
        settings.setValue(f"repair/{key}", value)
