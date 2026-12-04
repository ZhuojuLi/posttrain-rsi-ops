#!/usr/bin/env python3
"""0-token RSI Lead 20-minute trigger watcher (sole writer to D/rsi/state.json & D/rsi/board.jsonl).

Serialized with local flock (~/.cache/posttrain-rsi-ops/rsi_state.lock) so concurrent
scan and bind-event operations never race or overwrite each other. Strictly read-only on
D/train/ and D/inbox/. Never invokes build_master_board.py or touches D/board/.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import sys
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
RSI_DIR = Path(__file__).resolve().parent
if str(RSI_DIR) not in sys.path:
    sys.path.insert(0, str(RSI_DIR))

from contract import load_rsi_config  # noqa: E402


def load_config() -> dict[str, Any]:
    return load_rsi_config()


def _lock_path() -> Path:
    lock_dir = os.environ.get("POSTTRAIN_OPS_LOCK_DIR", "").strip()
    p = (Path(lock_dir).expanduser() if lock_dir else (Path.home() / ".cache" / "posttrain-rsi-ops")) / "rsi_state.lock"
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


def atomic_write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f".{path.name}.{os.getpid()}.tmp"
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.chmod(tmp, 0o644)
    os.replace(tmp, path)


TERMINAL_PHASES = {"finished", "completed", "aborted", "stopped", "archived"}


def _live_run_summaries(train_runs: Path) -> dict[str, dict[str, Any]]:
    live: dict[str, dict[str, Any]] = {}
    if not train_runs.is_dir():
        return live
    for rdir in sorted(train_runs.iterdir()):
        sp = rdir / "status.json"
        if not sp.is_file():
            continue
        try:
            st = json.loads(sp.read_text(encoding="utf-8"))
        except Exception:
            continue
        ready_steps = {int(c["step"]) for c in (st.get("checkpoints") or []) if c.get("ready")}
        phase = str(st.get("phase") or "unknown").lower()
        reserved = list((st.get("resources") or {}).get("reserved_gpus") or [])
        best_ev = (st.get("metrics") or {}).get("best_eval_loss") or {}
        live[rdir.name] = {
            "run_id": rdir.name,
            "public_alias": st.get("public_alias") or rdir.name,
            "title": st.get("title") or rdir.name,
            "phase": phase,
            "terminal": phase in TERMINAL_PHASES and len(reserved) == 0,
            "reserved_gpus": reserved,
            "ready_steps": ready_steps,
            "best_eval_step": best_ev.get("step"),
            "best_eval_loss": best_ev.get("value"),
            "manifest_path": str(rdir / "run_manifest.json") if (rdir / "run_manifest.json").is_file() else None,
            "status_path": str(sp),
        }
    return live


def _scan_locked(cfg: dict[str, Any]) -> dict[str, Any]:
    state_path = Path(cfg["paths"]["rsi_state"])
    state: dict[str, Any] = (
        json.loads(state_path.read_text(encoding="utf-8"))
        if state_path.is_file()
        else {
            "v": 1,
            "processed_event_ids": [],
            "processed_run_ids": [],
            "processed_inbox_ids": [],
            "event_to_round": {},
            "run_to_round": {},
            "active_round": None,
        }
    )

    processed_events = set(state.get("processed_event_ids") or [])
    processed_runs = set(state.get("processed_run_ids") or [])
    processed_inbox = set(state.get("processed_inbox_ids") or [])
    event_to_round = dict(state.get("event_to_round") or {})
    run_to_round = dict(state.get("run_to_round") or {})

    # 1. Scan D/train/runs/*/status.json & ckpt_ready/*.json:
    #    Intermediate checkpoints are OOM-resume saves ONLY; emit ONE pending_run_selections item
    #    per terminal run whose training GPUs are released so we never evaluate 15 intermediate ckpts!
    train_runs = Path(cfg["paths"]["train_runs"])
    live_runs = _live_run_summaries(train_runs)
    unprocessed_by_run: dict[str, list[dict[str, Any]]] = {}
    if train_runs.is_dir():
        for ready_file in sorted(train_runs.glob("*/ckpt_ready/*.json")):
            try:
                doc = json.loads(ready_file.read_text(encoding="utf-8"))
            except (json.JSONDecodeError, OSError):
                continue
            eid = str(doc.get("event_id") or "")
            run_id = str(doc.get("run_id") or "")
            step = doc.get("step")
            shards_ok = bool((doc.get("integrity") or {}).get("shards_ok"))
            if not eid or not shards_ok or not isinstance(step, int):
                continue
            rinfo = live_runs.get(run_id)
            if not rinfo or step not in rinfo["ready_steps"]:
                continue
            if eid not in processed_events and eid not in event_to_round:
                unprocessed_by_run.setdefault(run_id, []).append({
                    "event_id": eid,
                    "run_id": run_id,
                    "step": step,
                    "ready_at": doc.get("ready_at"),
                    "eval_loss": doc.get("eval_loss"),
                    "ready_file": str(ready_file),
                })

    pending_run_selections: list[dict[str, Any]] = []
    running_oom_ckpts_by_run: dict[str, int] = {}
    for run_id, rinfo in sorted(live_runs.items()):
        if run_id in processed_runs or run_id in run_to_round:
            continue
        ev_list = unprocessed_by_run.get(run_id) or []
        if not ev_list:
            continue
        if not rinfo["terminal"]:
            running_oom_ckpts_by_run[run_id] = len(ev_list)
            continue
        pending_run_selections.append({
            "run_id": run_id,
            "public_alias": rinfo["public_alias"],
            "title": rinfo["title"],
            "phase": rinfo["phase"],
            "complete_ckpts_count": len(rinfo["ready_steps"]),
            "unprocessed_ckpts_count": len(ev_list),
            "best_eval_step": rinfo["best_eval_step"],
            "best_eval_loss": rinfo["best_eval_loss"],
            "manifest_path": rinfo["manifest_path"],
            "recommended_action": f"python3 rsi/ckpt_selector.py --run-id {run_id}",
        })

    # 2. Scan D/inbox/* (strictly RO)
    inbox_root = Path(cfg["paths"]["inbox_root"])
    pending_inbox: list[dict[str, Any]] = []
    if inbox_root.is_dir():
        for item in sorted(inbox_root.iterdir()):
            if item.name.startswith("."):
                continue
            tid = item.name
            if tid not in processed_inbox:
                pending_inbox.append({
                    "ticket_id": tid,
                    "kind": "dir" if item.is_dir() else "file",
                    "mtime": datetime.fromtimestamp(item.stat().st_mtime, tz=timezone.utc).isoformat(),
                })

    now_iso = datetime.now(timezone.utc).isoformat()
    state.update({
        "v": 1,
        "last_heartbeat_at": now_iso,
        "cadence_s": int(cfg["cadence_seconds"]["rsi_lead_poll"]),
        "intermediate_ckpt_policy": "oom_resume_only_select_on_run_terminal",
        "processed_event_ids": sorted(processed_events),
        "processed_run_ids": sorted(processed_runs),
        "processed_inbox_ids": sorted(processed_inbox),
        "event_to_round": event_to_round,
        "run_to_round": run_to_round,
        "pending_run_selections": pending_run_selections,
        "running_oom_ckpts_by_run": running_oom_ckpts_by_run,
        # Keep empty for OOM intermediate saves so per-step spam never triggers redundant GPU evals
        "pending_ckpt_events": [],
        "pending_inbox_tickets": pending_inbox,
        "actionable_count": len(pending_run_selections) + len(pending_inbox),
    })
    atomic_write_json(state_path, state)
    return state


def scan_triggers(cfg: dict[str, Any]) -> dict[str, Any]:
    with _lock_path().open("a+") as lf:
        fcntl.flock(lf.fileno(), fcntl.LOCK_EX)
        try:
            return _scan_locked(cfg)
        finally:
            fcntl.flock(lf.fileno(), fcntl.LOCK_UN)


def bind_event(cfg: dict[str, Any], event_id: str, round_id: str, mark_processed: bool = True) -> dict[str, Any]:
    with _lock_path().open("a+") as lf:
        fcntl.flock(lf.fileno(), fcntl.LOCK_EX)
        try:
            state = _scan_locked(cfg)
            ev_map = dict(state.get("event_to_round") or {})
            ev_map[event_id] = round_id
            proc = set(state.get("processed_event_ids") or [])
            if mark_processed:
                proc.add(event_id)
            state["event_to_round"] = ev_map
            state["processed_event_ids"] = sorted(proc)
            atomic_write_json(Path(cfg["paths"]["rsi_state"]), state)
            return _scan_locked(cfg)
        finally:
            fcntl.flock(lf.fileno(), fcntl.LOCK_UN)


def bind_run(cfg: dict[str, Any], run_id: str, round_id: str, mark_processed: bool = True) -> dict[str, Any]:
    """Bind a completed training run to an RSI round and mark all its OOM intermediate events handled."""
    with _lock_path().open("a+") as lf:
        fcntl.flock(lf.fileno(), fcntl.LOCK_EX)
        try:
            state = _scan_locked(cfg)
            rmap = dict(state.get("run_to_round") or {})
            rmap[run_id] = round_id
            pruns = set(state.get("processed_run_ids") or [])
            if mark_processed:
                pruns.add(run_id)
            state["run_to_round"] = rmap
            state["processed_run_ids"] = sorted(pruns)
            atomic_write_json(Path(cfg["paths"]["rsi_state"]), state)
            return _scan_locked(cfg)
        finally:
            fcntl.flock(lf.fileno(), fcntl.LOCK_UN)


def append_board_event(cfg: dict[str, Any], event: dict[str, Any]) -> None:
    board_path = Path(cfg["paths"]["rsi_board_jsonl"])
    board_path.parent.mkdir(parents=True, exist_ok=True)
    rec = {"ts": datetime.now(timezone.utc).isoformat(), **event}
    with _lock_path().open("a+") as lf:
        fcntl.flock(lf.fileno(), fcntl.LOCK_EX)
        try:
            with board_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                f.flush()
                os.fsync(f.fileno())
        finally:
            fcntl.flock(lf.fileno(), fcntl.LOCK_UN)


def main() -> int:
    ap = argparse.ArgumentParser(description="0-token RSI Lead trigger scanner (sole writer to D/rsi/state.json).")
    sub = ap.add_subparsers(dest="cmd", required=True)

    sub.add_parser("scan", help="Scan terminal training runs (for TensorBoard ckpt selection) and inbox/.")

    p_bind = sub.add_parser("bind-event", help="Bind a ckpt_ready event_id to an rsi round_id.")
    p_bind.add_argument("--event-id", required=True)
    p_bind.add_argument("--round-id", required=True)

    p_brun = sub.add_parser("bind-run", help="Bind a completed training run_id to an rsi round_id.")
    p_brun.add_argument("--run-id", required=True)
    p_brun.add_argument("--round-id", required=True)

    p_log = sub.add_parser("log-event", help="Append one structured event line to D/rsi/board.jsonl.")
    p_log.add_argument("--round-id", required=True)
    p_log.add_argument("--event", required=True)
    p_log.add_argument("--summary", default="")

    args = ap.parse_args()
    cfg = load_config()
    if args.cmd == "scan":
        st = scan_triggers(cfg)
        print(json.dumps({
            "status": "RSI_SCAN_OK",
            "actionable_count": st["actionable_count"],
            "pending_run_selections": [r["run_id"] for r in st["pending_run_selections"]],
            "running_oom_ckpts_by_run": st["running_oom_ckpts_by_run"],
            "pending_inbox": [t["ticket_id"] for t in st["pending_inbox_tickets"]],
            "heartbeat_at": st["last_heartbeat_at"],
        }, ensure_ascii=False))
        return 0
    if args.cmd == "bind-event":
        bind_event(cfg, args.event_id, args.round_id)
        print(json.dumps({"status": "RSI_BIND_OK", "event_id": args.event_id, "round_id": args.round_id}, ensure_ascii=False))
        return 0
    if args.cmd == "bind-run":
        bind_run(cfg, args.run_id, args.round_id)
        print(json.dumps({"status": "RSI_BIND_RUN_OK", "run_id": args.run_id, "round_id": args.round_id}, ensure_ascii=False))
        return 0
    if args.cmd == "log-event":
        append_board_event(cfg, {"round_id": args.round_id, "event": args.event, "summary": args.summary})
        print(json.dumps({"status": "RSI_BOARD_EVENT_OK", "round_id": args.round_id, "event": args.event}, ensure_ascii=False))
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
