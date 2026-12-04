#!/usr/bin/env python3
"""Register one checkpoint through the existing train-ops state owner.

Input request:
  {"run_id": "run-id", "checkpoint": "/path/to/workspaces/.../checkpoint-640"}
Optional request fields mirror a train registry entry, such as public_alias,
title, tb_dir, nodes, gpu_count, log_files, tags, notes, and phase_override.

Outputs:
  inspect: only the caller-selected JSON receipt.
  register: train/registry.json, train/runs/<run_id>/status.json,
            train/runs/<run_id>/ckpt_ready/<step>.json, and the JSON receipt.
Stdout is one machine-readable JSON object. Success returns 0; invalid input,
incomplete weights/tokenizer, or failed registration returns 2.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import sys
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "rsi"))
sys.path.insert(0, str(REPO_ROOT / "train-ops" / "scripts"))

from blue import inspect_checkpoint_integrity  # noqa: E402
from contract import dump_canonical_json, resolve_rsi_config_path  # noqa: E402
from sync_train_status import (  # noqa: E402
    sync_single_run,
    upsert_registry_entry,
    validate_run_id,
)


def _load_object(path: Path) -> dict[str, Any]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"Expected a JSON object: {path}")
    return data


def _reject_symlink_chain(path: Path) -> None:
    if path.is_symlink():
        raise ValueError(f"Refusing symlink path: {path}")
    for ancestor in (path.parent, *path.parent.parents):
        if ancestor.is_symlink():
            raise ValueError(f"Refusing symlink ancestor: {ancestor}")
        if ancestor == ancestor.parent:
            break


def _write_receipt(path: Path, receipt: dict[str, Any]) -> None:
    _reject_symlink_chain(path)
    text = dump_canonical_json(receipt)
    if path.exists():
        if path.read_text(encoding="utf-8") == text:
            return
        raise RuntimeError(f"Refusing to overwrite a different receipt: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f".{path.name}.{os.getpid()}.tmp"
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def _resolve_checkpoint(request: dict[str, Any], cfg: dict[str, Any]) -> tuple[str, Path, int]:
    run_id = validate_run_id(str(request.get("run_id") or ""))
    raw = str(request.get("checkpoint") or "")
    path = Path(raw)
    if not path.is_absolute():
        raise ValueError("checkpoint must be an absolute real path")
    _reject_symlink_chain(path)
    resolved = path.resolve(strict=True)
    if not resolved.is_dir() or not re.fullmatch(r"checkpoint-(\d+)", resolved.name):
        raise ValueError("checkpoint must name an existing checkpoint-<step> directory")
    root = Path(cfg["paths"]["checkpoint_root"]).resolve(strict=True)
    if not resolved.is_relative_to(root):
        raise ValueError(f"checkpoint is outside checkpoint_root: {root}")
    return run_id, resolved, int(resolved.name.split("-", 1)[1])


def _inspect_tokenizer(ckpt_dir: Path) -> dict[str, Any]:
    config_path = ckpt_dir / "tokenizer_config.json"
    if not config_path.is_file() or config_path.stat().st_size == 0:
        raise ValueError("missing or empty tokenizer_config.json")
    json.loads(config_path.read_text(encoding="utf-8"))
    vocab_path = next(
        (p for name in ("tokenizer.json", "tokenizer.model") if (p := ckpt_dir / name).is_file() and p.stat().st_size > 0),
        None,
    )
    if vocab_path is None:
        raise ValueError("missing non-empty tokenizer.json or tokenizer.model")
    return {
        "ok": True,
        "config": config_path.name,
        "vocabulary": vocab_path.name,
        "chat_template_present": (ckpt_dir / "chat_template.jinja").is_file(),
    }


def inspect_request(request: dict[str, Any], cfg: dict[str, Any]) -> dict[str, Any]:
    run_id, ckpt_dir, step = _resolve_checkpoint(request, cfg)
    integrity = inspect_checkpoint_integrity(ckpt_dir)
    if not integrity["shards_ok"]:
        raise ValueError(f"incomplete checkpoint: {integrity['status']}: {integrity['reason']}")
    tokenizer = _inspect_tokenizer(ckpt_dir)
    return {
        "v": 1,
        "status": "CHECKPOINT_INSPECTION_OK",
        "input": {"run_id": run_id, "checkpoint": str(ckpt_dir)},
        "step": step,
        "integrity": integrity,
        "tokenizer": tokenizer,
        "weights_copied": 0,
    }


def _existing_entry(cfg: dict[str, Any], run_id: str) -> dict[str, Any] | None:
    reg_path = Path(cfg["paths"]["train_registry"])
    if not reg_path.is_file():
        return None
    registry = _load_object(reg_path)
    return next((r for r in registry.get("runs", []) if r.get("id") == run_id), None)


def _build_entry(request: dict[str, Any], cfg: dict[str, Any], run_id: str, ckpt_dir: Path) -> dict[str, Any]:
    existing = _existing_entry(cfg, run_id) or {}
    parent = str(ckpt_dir.parent)
    if existing.get("ckpt_dir") and Path(existing["ckpt_dir"]).resolve() != ckpt_dir.parent:
        raise ValueError(
            f"run {run_id!r} is already bound to a different checkpoint root: {existing['ckpt_dir']}"
        )
    entry = {
        "id": run_id,
        "public_alias": run_id,
        "title": run_id,
        "ckpt_dir": parent,
        "tb_dir": None,
        "warm_start_from": None,
        "nodes": [],
        "gpu_count": None,
        "container_ids": [],
        "reserved_gpus": [],
        "log_files": {},
        "tags": [],
        "notes": "",
        "phase_override": None,
        "evidence": None,
        **existing,
    }
    for key in (
        "public_alias",
        "title",
        "tb_dir",
        "warm_start_from",
        "nodes",
        "gpu_count",
        "container_ids",
        "reserved_gpus",
        "log_files",
        "tags",
        "notes",
        "phase_override",
        "evidence",
    ):
        if key in request:
            entry[key] = request[key]
    entry["id"] = run_id
    entry["ckpt_dir"] = parent
    entry.setdefault("registered_at", datetime.now(timezone.utc).isoformat())
    return entry


def register_request(request: dict[str, Any], cfg: dict[str, Any]) -> dict[str, Any]:
    inspection = inspect_request(request, cfg)
    run_id = inspection["input"]["run_id"]
    ckpt_dir = Path(inspection["input"]["checkpoint"])
    step = inspection["step"]
    entry = _build_entry(request, cfg, run_id, ckpt_dir)
    registry_path = upsert_registry_entry(entry, cfg)
    status = sync_single_run(entry, cfg)
    selected = next((c for c in status["checkpoints"] if c["step"] == step), None)
    if selected is None or not selected["ready"]:
        raise RuntimeError(f"checkpoint {step} did not reach ready state after train-ops synchronization")
    status_path = Path(cfg["paths"]["train_runs"]) / run_id / "status.json"
    ready_path = status_path.parent / "ckpt_ready" / f"{step}.json"
    return {
        "v": 1,
        "status": "REGISTRY_OK",
        "input": inspection["input"],
        "outputs": {
            "registry": str(registry_path),
            "status": str(status_path),
            "ckpt_ready": str(ready_path),
        },
        "step": step,
        "checkpoint": selected,
        "integrity": inspection["integrity"],
        "tokenizer": inspection["tokenizer"],
        "weights_copied": 0,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=resolve_rsi_config_path())
    sub = parser.add_subparsers(dest="cmd", required=True)
    for name, help_text in (("inspect", "Read-only checkpoint inspection."), ("register", "Register and synchronize one checkpoint.")):
        command = sub.add_parser(name, help=help_text)
        command.add_argument("--request", type=Path, required=True, help="Input JSON object.")
        command.add_argument("--output", type=Path, required=True, help="Output JSON receipt; changed overwrite is refused.")
    args = parser.parse_args()
    try:
        cfg = _load_object(args.config)
        request = _load_object(args.request)
        receipt = inspect_request(request, cfg) if args.cmd == "inspect" else register_request(request, cfg)
        _write_receipt(args.output, receipt)
        print(json.dumps(receipt, ensure_ascii=False, separators=(",", ":")))
        return 0
    except (OSError, ValueError, RuntimeError, json.JSONDecodeError) as exc:
        print(json.dumps({"status": "REGISTRY_ERROR", "error": f"{type(exc).__name__}: {exc}"}, ensure_ascii=False), file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
