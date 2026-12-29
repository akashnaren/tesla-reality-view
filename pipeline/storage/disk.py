"""Disk-pressure check before each render. Tests inject usage; no real Drive."""

import shutil
from pathlib import Path

from pipeline.storage.config import load_config
from pipeline.storage.paths import iter_files_nofollow

GB = 1024 ** 3


class DiskPressureStop(RuntimeError):
    """Hard stop: refuse to render."""


def volume_usage(path):
    usage = shutil.disk_usage(path)
    used_pct = (usage.used / usage.total) * 100 if usage.total else 100.0
    return {
        "total": usage.total,
        "used": usage.used,
        "free": usage.free,
        "used_pct": used_pct,
        "free_gb": usage.free / GB,
    }


def source_bytes(footage):
    footage = Path(footage)
    if not footage.exists():
        return 0
    if footage.is_file() and not footage.is_symlink():
        return footage.stat().st_size
    total = 0
    for path in iter_files_nofollow(footage, suffix=".mp4"):
        total += path.stat().st_size
    return total


def estimate_working_space(footage, config=None, override=None):
    if override is not None:
        return int(override)
    cfg = config or load_config()
    return int(source_bytes(footage) * cfg["working_space_source_multiplier"])


def check_disk_pressure(
    path,
    footage=None,
    config=None,
    usage=None,
    estimated_working_space=None,
):
    """Return a report. Raise DiskPressureStop on a hard stop.

    Warn: 80% used or <40 GB free.
    Stop: 85% used or <20 GB free, or estimated working space > 50% of free.
    """
    cfg = config or load_config()
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    stats = usage if usage is not None else volume_usage(path)
    estimate = estimate_working_space(
        footage or path, config=cfg, override=estimated_working_space
    )
    report = {
        "path": str(path),
        "used_pct": stats["used_pct"],
        "free_gb": stats["free_gb"],
        "free": stats["free"],
        "estimated_working_space": estimate,
        "level": "ok",
        "reasons": [],
    }
    stop_reasons = []
    warn_reasons = []
    if stats["used_pct"] >= cfg["disk_stop_used_pct"]:
        stop_reasons.append(
            f"disk {stats['used_pct']:.1f}% used (>= {cfg['disk_stop_used_pct']}%)"
        )
    elif stats["used_pct"] >= cfg["disk_warn_used_pct"]:
        warn_reasons.append(
            f"disk {stats['used_pct']:.1f}% used (>= {cfg['disk_warn_used_pct']}%)"
        )
    if stats["free_gb"] < cfg["disk_stop_free_gb"]:
        stop_reasons.append(
            f"{stats['free_gb']:.1f} GB free (< {cfg['disk_stop_free_gb']} GB)"
        )
    elif stats["free_gb"] < cfg["disk_warn_free_gb"]:
        warn_reasons.append(
            f"{stats['free_gb']:.1f} GB free (< {cfg['disk_warn_free_gb']} GB)"
        )
    if stats["free"] > 0 and estimate > stats["free"] * cfg["disk_stop_working_space_fraction"]:
        stop_reasons.append(
            "estimated working space exceeds "
            f"{int(cfg['disk_stop_working_space_fraction'] * 100)}% of free space"
        )
    if stop_reasons:
        report["level"] = "stop"
        report["reasons"] = stop_reasons
        raise DiskPressureStop("; ".join(stop_reasons))
    if warn_reasons:
        report["level"] = "warn"
        report["reasons"] = warn_reasons
    return report
