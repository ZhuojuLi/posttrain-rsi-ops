#!/usr/bin/env python3
"""0-token periodic refresh daemon for train-ops + rsi-lead + unified master dashboard.

- Every 180s: sync train-ops telemetry (D/train/) and rebuild D/board/{private,public}/
- Every 1200s: run rsi/watch_trigger.py scan (D/rsi/state.json heartbeat & trigger check)
Never invokes any LLM, never modifies training containers, respects rsi/config.json forbidden_hosts.
"""
from __future__ import annotations

from datetime import datetime
import json
from pathlib import Path
import subprocess
import sys
import time

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "rsi") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "rsi"))
from contract import load_rsi_config  # noqa: E402


def run_step(label: str, cmd: list[str]) -> bool:
    res = subprocess.run(cmd, capture_output=True, text=True)
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    if res.returncode != 0:
        print(f"[{ts}] WARN {label} rc={res.returncode}: {(res.stderr or res.stdout).strip()[:300]}", flush=True)
        return False
    first = (res.stdout.strip().splitlines() or [""])[-1][:180]
    print(f"[{ts}] OK {label}: {first}", flush=True)
    return True


def main() -> int:
    cfg = load_rsi_config()
    train_iv = max(60, int(cfg["cadence_seconds"].get("train_ops_poll", 180)))
    rsi_iv = max(300, int(cfg["cadence_seconds"].get("rsi_lead_poll", 1200)))
    last_rsi = 0.0

    while True:
        now = time.monotonic()
        run_step("train-ops-sync", [sys.executable, str(REPO_ROOT / "train-ops/scripts/sync_train_status.py"), "sync"])
        if now - last_rsi >= rsi_iv:
            run_step("rsi-watch-scan", [sys.executable, str(REPO_ROOT / "rsi/watch_trigger.py"), "scan"])
            last_rsi = now
        run_step("master-board-build", [sys.executable, str(REPO_ROOT / "dashboard/build_master_board.py")])
        time.sleep(train_iv)


if __name__ == "__main__":
    raise SystemExit(main())
