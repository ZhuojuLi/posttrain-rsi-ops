#!/usr/bin/env python3
"""0-token Training Operations collector (sole writer to D/train/).

Reads registered training directories strictly read-only, verifies checkpoint integrity,
emits immutable ckpt_ready/<step>.json handoffs, and atomically writes status.json.
Never modifies training containers, never writes HTML, never touches D/rsi/ or D/approvals/.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import re
import statistics
import sys
import time
from typing import Any

SAFE_RUN_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")


def validate_run_id(raw_id: str) -> str:
    if not SAFE_RUN_ID_RE.fullmatch(raw_id) or ".." in raw_id:
        raise ValueError(f"Invalid run_id (must match {SAFE_RUN_ID_RE.pattern}): {raw_id!r}")
    return raw_id

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "rsi"))
from blue import inspect_checkpoint_integrity  # noqa: E402
from contract import load_rsi_config  # noqa: E402

PUBLIC_SAFE_NUMERIC_ENUM_KEYS = (
    "tuner_type",
    "freeze_llm",
    "freeze_vit",
    "freeze_aligner",
    "tensor_model_parallel_size",
    "pipeline_model_parallel_size",
    "context_parallel_size",
    "sequence_parallel",
    "micro_batch_size",
    "global_batch_size",
    "max_length",
    "packing",
    "packing_length",
    "packing_strategy",
    "learning_rate",
    "min_lr",
    "lr_decay_style",
    "lr_warmup_iters",
    "lr_wsd_decay_iters",
    "weight_decay",
    "clip_grad",
    "train_iters",
    "num_train_epochs",
    "save_interval",
    "eval_interval",
    "eval_iters",
    "save_safetensors",
    "recompute_granularity",
    "recompute_method",
    "recompute_num_layers",
    "attention_backend",
    "cross_entropy_loss_fusion",
    "calculate_per_token_loss",
    "is_binary_loss_scale",
)


def load_config() -> dict[str, Any]:
    return load_rsi_config()


def atomic_write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f".{path.name}.{os.getpid()}.tmp"
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.chmod(tmp, 0o644)
    os.replace(tmp, path)


def parse_duration_s(raw: Any) -> float | None:
    if not isinstance(raw, str) or not raw.strip():
        return None
    total = 0.0
    matched = False
    for val, unit in re.findall(r"(\d+(?:\.\d+)?)\s*([dhms])", raw.lower()):
        matched = True
        v = float(val)
        if unit == "d":
            total += v * 86400.0
        elif unit == "h":
            total += v * 3600.0
        elif unit == "m":
            total += v * 60.0
        elif unit == "s":
            total += v
    return total if matched else None


def parse_iteration(raw: Any) -> tuple[int | None, int | None]:
    if isinstance(raw, int):
        return raw, None
    if isinstance(raw, str) and "/" in raw:
        a, b = raw.split("/", 1)
        try:
            return int(a.strip()), int(b.strip())
        except ValueError:
            return None, None
    return None, None


def downsample_points(points: list[dict[str, Any]], max_pts: int = 160) -> list[dict[str, Any]]:
    if len(points) <= max_pts:
        return points
    keep_idx: set[int] = {0, len(points) - 1}
    # Preserve every null gap point and its immediate neighbors so chart breaks are never silently bridged (SecurityAudit P1-3)
    for i, pt in enumerate(points):
        if pt.get("value") is None:
            keep_idx.add(i)
            if i > 0:
                keep_idx.add(i - 1)
            if i + 1 < len(points):
                keep_idx.add(i + 1)
    stride = (len(points) - 2) / max(1, max_pts - 2)
    for i in range(1, max_pts - 1):
        keep_idx.add(int(round(1 + (i - 1) * stride)))
    return [points[i] for i in sorted(keep_idx)]


def extract_effective_args(args_json_path: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    public_args: dict[str, Any] = {}
    private_meta: dict[str, Any] = {}
    if not args_json_path.is_file():
        return public_args, private_meta
    try:
        raw = json.loads(args_json_path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return public_args, private_meta
    for k in PUBLIC_SAFE_NUMERIC_ENUM_KEYS:
        if k in raw and raw[k] is not None:
            v = raw[k]
            if isinstance(v, (bool, int, float)):
                if isinstance(v, float) and not math.isfinite(v):
                    continue
                public_args[k] = v
            elif isinstance(v, str) and "/" not in v and len(v) <= 48:
                public_args[k] = v
    for k in ("model", "model_type", "template", "mcore_model", "dataset", "val_dataset", "output_dir"):
        if k in raw and raw[k] is not None:
            private_meta[k] = raw[k]
    return public_args, private_meta


def parse_logging_jsonl(log_path: Path) -> dict[str, Any]:
    train_pts: list[dict[str, Any]] = []
    eval_pts: list[dict[str, Any]] = []
    final_meta: dict[str, Any] = {}
    max_steps: int | None = None
    peak_mem_gib: float | None = None
    nan_inf_steps: list[int] = []
    observed_at: str | None = None

    if not log_path.is_file():
        return {
            "train_points": [],
            "eval_points": [],
            "final_meta": {},
            "steps_total": None,
            "vram_peak_gib": None,
            "nan_inf_steps": [],
            "observed_at": None,
        }

    st = log_path.stat()
    observed_at = datetime.fromtimestamp(st.st_mtime, tz=timezone.utc).isoformat()
    prev_step: int | None = None
    prev_elapsed: float | None = None

    for ln in log_path.read_text(encoding="utf-8", errors="replace").splitlines():
        if not ln.strip():
            continue
        try:
            rec = json.loads(ln)
        except json.JSONDecodeError:
            continue
        if "train_dataset" in rec or "best_metric" in rec or "last_model_checkpoint" in rec:
            final_meta.update(rec)
            continue
        step, total = parse_iteration(rec.get("iteration") or rec.get("global_step"))
        if total is not None:
            max_steps = total
        if step is None:
            continue
        elapsed_s = parse_duration_s(rec.get("elapsed_time"))
        mem = rec.get("memory(GiB)")
        if isinstance(mem, (int, float)) and math.isfinite(float(mem)):
            peak_mem_gib = float(mem) if peak_mem_gib is None else max(peak_mem_gib, float(mem))

        if "eval_loss" in rec:
            try:
                ev = float(rec["eval_loss"])
                while eval_pts and eval_pts[-1]["step"] >= step:
                    eval_pts.pop()
                if math.isfinite(ev):
                    eval_pts.append({"step": step, "value": round(ev, 6), "elapsed_s": elapsed_s})
                else:
                    nan_inf_steps.append(step)
                    eval_pts.append({"step": step, "value": None, "elapsed_s": elapsed_s})
            except (TypeError, ValueError):
                pass

        if "loss" in rec:
            try:
                lv = float(rec["loss"])
            except (TypeError, ValueError):
                continue
            while train_pts and train_pts[-1]["step"] >= step:
                train_pts.pop()
            if not math.isfinite(lv):
                nan_inf_steps.append(step)
                train_pts.append({"step": step, "value": None, "grad_norm": None, "lr": None, "elapsed_s": elapsed_s, "step_dt": None})
                continue
            step_dt = None
            if (
                prev_step is not None
                and prev_elapsed is not None
                and elapsed_s is not None
                and step > prev_step
                and step >= 2
                and elapsed_s > prev_elapsed
            ):
                step_dt = round((elapsed_s - prev_elapsed) / (step - prev_step), 2)
            gn = rec.get("grad_norm")
            gn_val = round(float(gn), 5) if isinstance(gn, (int, float)) and math.isfinite(float(gn)) else None
            lr = rec.get("learning_rate")
            lr_val = float(lr) if isinstance(lr, (int, float)) and math.isfinite(float(lr)) else None
            train_pts.append({
                "step": step,
                "value": round(lv, 6),
                "grad_norm": gn_val,
                "lr": lr_val,
                "elapsed_s": elapsed_s,
                "step_dt": step_dt,
            })
            prev_step = step
            prev_elapsed = elapsed_s

    return {
        "train_points": train_pts,
        "eval_points": eval_pts,
        "final_meta": final_meta,
        "steps_total": max_steps,
        "vram_peak_gib": round(peak_mem_gib, 2) if peak_mem_gib is not None else None,
        "nan_inf_steps": sorted(set(nan_inf_steps)),
        "observed_at": observed_at,
    }


def sync_single_run(entry: dict[str, Any], cfg: dict[str, Any]) -> dict[str, Any]:
    run_id = validate_run_id(str(entry["id"]))
    ckpt_dir = Path(entry["ckpt_dir"])
    runs_base = Path(cfg["paths"]["train_runs"]).resolve()
    run_out = (runs_base / run_id).resolve()
    if run_out.parent != runs_base:
        raise ValueError(f"Refusing path escape outside {runs_base}: {run_out}")
    ready_dir = run_out / "ckpt_ready"
    (run_out / "diagnostics").mkdir(parents=True, exist_ok=True)
    ready_dir.mkdir(parents=True, exist_ok=True)

    status_path = run_out / "status.json"
    prev_seq = 0
    if status_path.is_file():
        try:
            prev_seq = int(json.loads(status_path.read_text(encoding="utf-8")).get("seq", 0))
        except Exception:
            prev_seq = 0

    now_utc = datetime.now(timezone.utc)
    now_iso = now_utc.isoformat()
    public_args, private_meta = extract_effective_args(ckpt_dir / "args.json")
    parsed = parse_logging_jsonl(ckpt_dir / "logging.jsonl")
    train_pts = parsed["train_points"]
    eval_pts = parsed["eval_points"]
    eval_by_step = {p["step"]: p["value"] for p in eval_pts}

    valid_train_pts = [p for p in train_pts if p.get("value") is not None]
    valid_eval_pts = [p for p in eval_pts if p.get("value") is not None]
    latest_train = valid_train_pts[-1] if valid_train_pts else None
    latest_eval = valid_eval_pts[-1] if valid_eval_pts else None
    best_eval = min(valid_eval_pts, key=lambda p: (p["value"], p["step"])) if valid_eval_pts else None
    cur_step = latest_train["step"] if latest_train else 0
    steps_total = parsed["steps_total"] or public_args.get("train_iters")

    # Instantaneous recent step_time_p50_s (strictly step >= 2, never cumulative avg!)
    recent_dts = [p["step_dt"] for p in train_pts[-30:] if p.get("step_dt") is not None]
    step_time_p50_s = round(statistics.median(recent_dts), 2) if recent_dts else None
    recent_gns = sorted(p["grad_norm"] for p in train_pts[-64:] if p.get("grad_norm") is not None)
    grad_norm_p95 = round(recent_gns[int(0.95 * (len(recent_gns) - 1))], 4) if recent_gns else None
    eta_s = (
        round((steps_total - cur_step) * step_time_p50_s, 1)
        if (steps_total and step_time_p50_s and cur_step < steps_total)
        else (0.0 if (steps_total and cur_step >= steps_total) else None)
    )

    # Phase determination (never equate mtime silence to proven process exit)
    phase_override = entry.get("phase_override")
    stale_log = False
    if parsed["observed_at"]:
        obs_dt = datetime.fromisoformat(parsed["observed_at"])
        stale_log = (now_utc - obs_dt).total_seconds() > float(cfg["cadence_seconds"]["train_ops_stale_after"])

    if phase_override in ("preflight", "running", "blocked", "finished", "failed", "aborted", "unknown"):
        phase = phase_override
    elif steps_total and cur_step >= steps_total:
        phase = "finished"
    elif parsed["final_meta"].get("last_model_checkpoint"):
        phase = "finished"
    elif cur_step > 0 and not stale_log:
        phase = "running"
    elif cur_step > 0 and stale_log:
        phase = "unknown"
    else:
        phase = "preflight"

    # Scan checkpoints & emit immutable ckpt_ready/<step>.json
    checkpoints: list[dict[str, Any]] = []
    if ckpt_dir.is_dir():
        for d in sorted(ckpt_dir.glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[1]) if p.name.split("-")[1].isdigit() else -1):
            m = re.fullmatch(r"checkpoint-(\d+)", d.name)
            if not m or not d.is_dir():
                continue
            cstep = int(m.group(1))
            integrity = inspect_checkpoint_integrity(d)
            ev_loss = eval_by_step.get(cstep)
            fp = integrity.get("artifact_fingerprint") or integrity.get("manifest_sha256") or "none"
            event_id = f"{run_id}:step-{cstep}:{fp[:12]}"
            ready_file = ready_dir / f"{cstep}.json"
            if integrity["shards_ok"] and not ready_file.is_file():
                ready_doc = {
                    "v": 2,
                    "event_id": event_id,
                    "run_id": run_id,
                    "step": cstep,
                    "ready_at": now_iso,
                    "format": integrity["format"],
                    "artifact_ref": str(d),
                    "manifest_sha256": integrity["manifest_sha256"],
                    "artifact_fingerprint": integrity.get("artifact_fingerprint"),
                    "integrity": integrity,
                    "eval_loss": ev_loss,
                    "serving_config_ref": str(d / "chat_template.jinja") if (d / "chat_template.jinja").is_file() else None,
                    "serving_config_sha256": None,
                    "serving_config_verified": False,
                }
                atomic_write_json(ready_file, ready_doc)
            ready_exists = ready_file.is_file()
            ready_at = None
            stored_eid = event_id
            stored_fp = None
            if ready_exists:
                try:
                    rd_old = json.loads(ready_file.read_text(encoding="utf-8"))
                    ready_at = rd_old.get("ready_at")
                    stored_eid = str(rd_old.get("event_id") or event_id)
                    stored_fp = rd_old.get("artifact_fingerprint")
                except Exception:
                    ready_at = None
            fp_matches = (stored_fp is not None) and (stored_fp == integrity.get("artifact_fingerprint"))
            live_ready = bool(integrity["shards_ok"]) and ready_exists and fp_matches
            if live_ready:
                ckpt_status = integrity["status"]
            elif ready_exists and not integrity["shards_ok"]:
                ckpt_status = "degraded_after_ready"
            elif ready_exists and not fp_matches:
                ckpt_status = "fingerprint_mismatch_after_ready"
            else:
                ckpt_status = integrity["status"]
            checkpoints.append({
                "step": cstep,
                "event_id": stored_eid if live_ready else None,
                "ready": live_ready,
                "ready_at": ready_at if live_ready else None,
                "eval_loss": ev_loss,
                "format": integrity["format"],
                "status": ckpt_status,
                "expected_shards": integrity["expected_shards"],
                "present_shards": integrity["present_shards"],
                "shards_readable_by_uid": integrity["shards_readable_by_uid"],
                "needs_materialize_serving_view": integrity["needs_materialize_serving_view"],
            })

    # Redline alerts (strictly report-only, never act!)
    alerts: list[dict[str, Any]] = []
    redlines = cfg["redlines"]
    if parsed["nan_inf_steps"]:
        alerts.append({"code": "nan_inf_loss", "severity": "critical", "message": f"NaN/Inf loss at steps {parsed['nan_inf_steps'][:5]}"})
    if parsed["vram_peak_gib"] is not None and parsed["vram_peak_gib"] >= float(redlines["vram_gib"]):
        alerts.append({"code": "vram_redline", "severity": "warning", "message": f"Peak rank0 VRAM {parsed['vram_peak_gib']} GiB >= {redlines['vram_gib']} GiB"})
    tail3_dts = [p["step_dt"] for p in train_pts[-3:] if p.get("step_dt") is not None]
    if len(tail3_dts) == 3 and all(dt > float(redlines["step_time_s"]) for dt in tail3_dts):
        alerts.append({"code": "step_time_redline", "severity": "warning", "message": f"Last 3 steps exceeded {redlines['step_time_s']}s: {tail3_dts}"})
    if grad_norm_p95 is not None and grad_norm_p95 > float(redlines["grad_norm_p95"]):
        alerts.append({"code": "grad_norm_redline", "severity": "warning", "message": f"grad_norm_p95={grad_norm_p95} > {redlines['grad_norm_p95']}"})
    forbidden = set(redlines.get("forbidden_hosts") or [])
    active_nodes = list(entry.get("nodes") or [])
    if phase == "running" and (forbidden & set(active_nodes)):
        alerts.append({"code": "forbidden_host_touch", "severity": "critical", "message": f"Active run lists forbidden host: {sorted(forbidden & set(active_nodes))}"})
    if phase == "unknown":
        alerts.append({"code": "telemetry_stale", "severity": "warning", "message": "logging.jsonl mtime exceeded stale threshold without completion receipt"})

    overfitting_detected = False
    overfitting_delta = None
    if best_eval and latest_eval and latest_eval["step"] > best_eval["step"] and latest_eval["value"] > best_eval["value"]:
        overfitting_detected = True
        overfitting_delta = round(latest_eval["value"] - best_eval["value"], 6)

    status_doc = {
        "v": 1,
        "run_id": run_id,
        "public_alias": entry.get("public_alias") or run_id,
        "title": entry.get("title") or run_id,
        "seq": prev_seq + 1,
        "heartbeat_at": now_iso,
        "observed_at": parsed["observed_at"],
        "phase": phase,
        "step": cur_step,
        "steps_total": steps_total,
        "progress_pct": round(100.0 * cur_step / steps_total, 2) if steps_total else None,
        "eta_s": eta_s,
        "effective_args": public_args,
        "private_meta": {
            "ckpt_dir": str(ckpt_dir),
            "tb_dir": entry.get("tb_dir"),
            "warm_start_from": entry.get("warm_start_from"),
            "notes": entry.get("notes") or "",
            "tags": entry.get("tags") or [],
            "log_files": entry.get("log_files") or {},
            **private_meta,
        },
        "metrics": {
            "train_loss": {"step": latest_train["step"], "value": latest_train["value"]} if latest_train else None,
            "eval_loss": {"step": latest_eval["step"], "value": latest_eval["value"]} if latest_eval else None,
            "best_eval_loss": {"step": best_eval["step"], "value": best_eval["value"]} if best_eval else None,
            "current_lr": latest_train["lr"] if latest_train else public_args.get("learning_rate"),
            "grad_norm_p95": {"value": grad_norm_p95, "window_steps": len(recent_gns), "source": "swift_rank0_log"},
            "step_time_p50_s": {
                "value": step_time_p50_s,
                "window_steps": len(recent_dts),
                "method": "median_instantaneous_delta_step_ge_2",
            },
            "vram_peak_gib": {"value": parsed["vram_peak_gib"], "source": "swift_rank0_log"},
            "overfitting_detected": overfitting_detected,
            "overfitting_delta": overfitting_delta,
        },
        "series": {
            "train_loss": [{"step": p["step"], "value": p["value"]} for p in downsample_points(train_pts, 160)],
            "eval_loss": [{"step": p["step"], "value": p["value"]} for p in eval_pts],
        },
        "checkpoints": checkpoints,
        "resources": {
            "nodes": active_nodes,
            "gpu_count": entry.get("gpu_count"),
            "container_ids": entry.get("container_ids") or [],
            "reserved_gpus": entry.get("reserved_gpus") or [],
        },
        "evidence": entry.get("evidence") or {
            "preflight_parallel_gbs": "missing",
            "preflight_template_tail": "missing",
            "preflight_val_coverage": "missing",
            "preflight_ib_gdrdma": "missing",
            "preflight_gpu_isolation": "missing",
            "preflight_disk_quota": "missing",
        },
        "alerts": alerts,
    }
    atomic_write_json(status_path, status_doc)

    # Emit/refresh a canonical run_manifest.json alongside status.json so downstream agents
    # (`ckpt_selector.py`, `eval_runner.py`, `rsi-lead`) have ONE uniform entry point for both
    # standardized new runs and legacy runs.
    manifest_doc = {
        "v": 1,
        "schema": "train-run-manifest-v1",
        "run_id": run_id,
        "public_alias": entry.get("public_alias") or run_id,
        "title": entry.get("title") or run_id,
        "updated_at": now_iso,
        "layout": "standard_v1" if entry.get("run_manifest") else "legacy_mapped_v1",
        "phase": phase,
        "step": cur_step,
        "steps_total": steps_total,
        "model": {
            "base_model": private_meta.get("model"),
            "warm_start_from": entry.get("warm_start_from"),
            "model_type": private_meta.get("model_type"),
            "template": private_meta.get("template"),
        },
        "data": {
            "train_dataset": private_meta.get("dataset"),
            "val_dataset": private_meta.get("val_dataset"),
        },
        "paths": {
            "run_dir": entry.get("run_dir") or str(ckpt_dir.parent),
            "source_manifest": entry.get("run_manifest"),
            "checkpoints_dir": str(ckpt_dir),
            "tensorboard_dir": str(entry["tb_dir"]) if entry.get("tb_dir") else None,
            "selection_dir": entry.get("selection_dir") or str((run_out / "selection")),
            "logging_jsonl": str(ckpt_dir / "logging.jsonl") if (ckpt_dir / "logging.jsonl").is_file() else None,
            "log_files": entry.get("log_files") or {},
            "status_json": str(status_path),
        },
        "cluster": {
            "nodes": active_nodes,
            "gpu_count": entry.get("gpu_count"),
            "reserved_gpus": entry.get("reserved_gpus") or [],
        },
        "selection_policy": {
            "trigger": "on_run_terminal",
            "intermediate_ckpts_purpose": "oom_resume_only",
            "max_eval_candidates": 2,
            "min_progress_frac": 0.25,
        },
    }
    atomic_write_json(run_out / "run_manifest.json", manifest_doc)
    return status_doc


def upsert_registry_entry(entry: dict[str, Any], cfg: dict[str, Any]) -> Path:
    run_id = validate_run_id(str(entry["id"]))
    reg_path = Path(cfg["paths"]["train_registry"])
    reg = json.loads(reg_path.read_text(encoding="utf-8")) if reg_path.is_file() else {"v": 1, "runs": []}
    runs = [r for r in reg.get("runs", []) if r.get("id") != run_id]
    runs.insert(0, entry)
    reg["v"] = 1
    reg["runs"] = runs
    atomic_write_json(reg_path, reg)
    return reg_path


def cmd_register(args: argparse.Namespace) -> int:
    validate_run_id(args.id)
    cfg = load_config()

    log_map: dict[str, str] = {}
    for item in args.log_file:
        if "=" in item:
            k, v = item.split("=", 1)
            log_map[k.strip()] = v.strip()
        else:
            p = Path(item.strip())
            log_map[p.name] = str(p)

    evidence = {}
    for item in args.evidence:
        if "=" in item:
            k, v = item.split("=", 1)
            if v.strip() in ("pass", "fail", "missing"):
                evidence[k.strip()] = v.strip()

    entry = {
        "id": args.id,
        "public_alias": args.public_alias or args.id,
        "title": args.title or args.id,
        "ckpt_dir": str(args.ckpt_dir),
        "tb_dir": str(args.tb_dir) if args.tb_dir else None,
        "warm_start_from": args.warm_start_from or None,
        "nodes": [x.strip() for x in args.nodes.split(",") if x.strip()],
        "gpu_count": args.gpu_count,
        "container_ids": [x.strip() for x in args.containers.split(",") if x.strip()],
        "reserved_gpus": [x.strip() for x in args.reserved_gpus.split(",") if x.strip()],
        "log_files": log_map,
        "tags": [x.strip() for x in args.tags.split(",") if x.strip()],
        "notes": args.notes or "",
        "phase_override": args.phase_override or None,
        "evidence": evidence or None,
        "registered_at": datetime.now(timezone.utc).isoformat(),
    }
    reg_path = upsert_registry_entry(entry, cfg)
    print(f"TRAIN_OPS_REGISTERED id={args.id} alias={entry['public_alias']} registry={reg_path}")
    return 0


def cmd_sync(args: argparse.Namespace) -> int:
    cfg = load_config()
    reg_path = Path(cfg["paths"]["train_registry"])
    if not reg_path.is_file():
        print(f"No registry found at {reg_path}", file=sys.stderr)
        return 1
    reg = json.loads(reg_path.read_text(encoding="utf-8"))
    results = []
    for entry in reg.get("runs", []):
        st = sync_single_run(entry, cfg)
        results.append({
            "run_id": st["run_id"],
            "phase": st["phase"],
            "step": st["step"],
            "steps_total": st["steps_total"],
            "ready_ckpts": sum(1 for c in st["checkpoints"] if c["ready"]),
            "alerts": len(st["alerts"]),
        })
    print(json.dumps({"status": "TRAIN_OPS_SYNC_OK", "runs": results}, ensure_ascii=False))
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="0-token train-ops collector writing strictly to D/train/.")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_reg = sub.add_parser("register", help="Register a training run in D/train/registry.json.")
    p_reg.add_argument("--id", required=True)
    p_reg.add_argument("--public-alias", default="")
    p_reg.add_argument("--title", default="")
    p_reg.add_argument("--ckpt-dir", required=True)
    p_reg.add_argument("--tb-dir", default="")
    p_reg.add_argument("--warm-start-from", default="")
    p_reg.add_argument("--nodes", default="")
    p_reg.add_argument("--gpu-count", type=int, default=None)
    p_reg.add_argument("--containers", default="")
    p_reg.add_argument("--reserved-gpus", default="")
    p_reg.add_argument("--log-file", action="append", default=[])
    p_reg.add_argument("--tags", default="")
    p_reg.add_argument("--notes", default="")
    p_reg.add_argument("--phase-override", default="")
    p_reg.add_argument("--evidence", action="append", default=[])

    sub.add_parser("sync", help="Collect telemetry & emit immutable ckpt_ready handoffs.")

    p_watch = sub.add_parser("watch", help="Run periodic 0-token sync loop.")
    p_watch.add_argument("--interval", type=int, default=180)

    args = ap.parse_args()
    if args.cmd == "register":
        return cmd_register(args)
    if args.cmd == "sync":
        return cmd_sync(args)
    if args.cmd == "watch":
        while True:
            cmd_sync(args)
            time.sleep(max(30, args.interval))
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
