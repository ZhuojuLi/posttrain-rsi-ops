"""CLI adapters for agy, claude, codex, and pi."""

from __future__ import annotations

import os
from datetime import datetime, timezone

DATA_LOG_EXTS = {".log", ".jsonl", ".ndjson", ".txt", ".csv", ".tsv", ".out", ".err", ".json"}


def is_data_or_log_path(path: str) -> bool:
    if not path:
        return False
    low = path.lower()
    if "/.system_generated/steps/" in low:
        return True
    _, ext = os.path.splitext(low)
    return ext in DATA_LOG_EXTS


def iso_to_utc_str(ts: str) -> str:
    if not ts:
        return ""
    try:
        dt = datetime.fromisoformat(ts.replace("Z", "+00:00")).astimezone(timezone.utc)
        return dt.strftime("%Y-%m-%dT%H:%M:%S")
    except Exception:
        return ts[:19]
