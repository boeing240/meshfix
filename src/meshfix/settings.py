from __future__ import annotations

SETTINGS_VERSION = 1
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


def migrate(settings) -> int:
    try:
        version = int(settings.value(SCHEMA_KEY, 0) or 0)
    except (TypeError, ValueError):
        version = 0
    if version < 1:
        _migrate_v0_to_v1(settings)
        version = 1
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
