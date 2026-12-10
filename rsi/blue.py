#!/usr/bin/env python3
"""Blue Team (Training / Solver): native tfevents checkpoint selector, paired multi-suite regression, and proposals.

Zero heavy frameworks (Python 3.10+ stdlib; uses existing local tensorboard EventAccumulator only in select-ckpt).
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
import re
import statistics
import sys
from pathlib import Path
from typing import Any

from audit_rules import (
    audit_probe_item,
    detect_credential_severity,
)
from contract import (
    BLUE_TO_RED,
    RED_TO_BLUE,
    exact_sign_test_p,
    item_passed_dim,
    run_evaluator_sanity_check,
    sha256_file,
    validate_round_dir,
    validate_schema,
    write_json_idempotent,
)


# ---------------------------------------------------------------------------
# 1. Native TensorBoard tfevents Checkpoint Selector (M1)
# ---------------------------------------------------------------------------


def inspect_checkpoint_integrity(ckpt_dir: Path) -> dict[str, Any]:
    """Verify checkpoint completeness, truncation via metadata.total_size, exact MCore iter,
    shard readability, and unique layout+shard-stat fingerprint."""
    idx_path = ckpt_dir / "model.safetensors.index.json"
    single_path = ckpt_dir / "model.safetensors"
    m_step = re.fullmatch(r"checkpoint-(\d+)", ckpt_dir.name)
    ckpt_step = int(m_step.group(1)) if m_step else None
    marker_path = ckpt_dir / "latest_checkpointed_iteration.txt"
    has_mcore = False
    if ckpt_step is not None:
        exact_iter = ckpt_dir / f"iter_{ckpt_step:07d}"
        if exact_iter.is_dir() and marker_path.is_file():
            try:
                has_mcore = int(marker_path.read_text(encoding="utf-8").strip()) == ckpt_step
            except (ValueError, OSError):
                has_mcore = False
    else:
        has_mcore = any(p.is_dir() for p in ckpt_dir.glob("iter_*")) and marker_path.is_file()
    has_config = (ckpt_dir / "config.json").is_file()

    if idx_path.is_file():
        try:
            idx = json.loads(idx_path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            return {
                "shards_ok": False,
                "format": "dual_hf_mcore" if has_mcore else "hf_safetensors",
                "status": "corrupt_index_json",
                "reason": "corrupt_index_json",
                "expected_shards": 0,
                "present_shards": 0,
                "readable_shards": 0,
                "manifest_sha256": None,
                "artifact_fingerprint": None,
                "has_mcore_iter": has_mcore,
                "shards_readable_by_uid": False,
                "needs_materialize_serving_view": True,
                "verifier_version": "ckpt-verifier-v3",
            }
        shards = sorted(set((idx.get("weight_map") or {}).values()))
        idx_sha = sha256_file(idx_path)
        if not shards:
            return {
                "shards_ok": False,
                "format": "dual_hf_mcore" if has_mcore else "hf_safetensors",
                "status": "corrupt_index_json",
                "reason": "empty_weight_map",
                "expected_shards": 0,
                "present_shards": 0,
                "readable_shards": 0,
                "manifest_sha256": idx_sha,
                "artifact_fingerprint": None,
                "has_mcore_iter": has_mcore,
                "shards_readable_by_uid": False,
                "needs_materialize_serving_view": True,
                "verifier_version": "ckpt-verifier-v3",
            }
        present: list[str] = []
        readable: list[str] = []
        actual_bytes = 0
        fp_parts = [f"index:{idx_sha}", f"step:{ckpt_step}"]
        for s in shards:
            sp = ckpt_dir / s
            if sp.is_file():
                st = sp.stat()
                if st.st_size > 0:
                    present.append(s)
                    actual_bytes += st.st_size
                    fp_parts.append(f"{s}:{st.st_size}:{st.st_mtime_ns}:{st.st_ino}")
                    if os.access(sp, os.R_OK):
                        readable.append(s)
        expected_total_size = (idx.get("metadata") or {}).get("total_size")
        truncated = isinstance(expected_total_size, int) and expected_total_size > 0 and actual_bytes < expected_total_size
        missing_n = len(shards) - len(present)
        ok = missing_n == 0 and has_config and not truncated
        fmt = "dual_hf_mcore" if has_mcore else "hf_safetensors"
        all_readable = ok and len(readable) == len(shards)
        art_fp = hashlib.sha256("|".join(fp_parts).encode("utf-8")).hexdigest() if ok else None
        if not ok:
            if missing_n > 0:
                status, reason = "incomplete", f"missing_shards:{missing_n}"
            elif truncated:
                status, reason = "truncated_shards", f"actual_bytes({actual_bytes})<total_size({expected_total_size})"
            else:
                status, reason = "missing_config", "missing_config_json"
        else:
            status = "ready_for_serving" if all_readable else "ready_needs_materialize"
            reason = f"sharded_ok({len(shards)})"
        return {
            "shards_ok": ok,
            "format": fmt,
            "status": status,
            "reason": reason,
            "expected_shards": len(shards),
            "present_shards": len(present),
            "readable_shards": len(readable),
            "actual_shard_bytes": actual_bytes,
            "expected_total_bytes": expected_total_size if isinstance(expected_total_size, int) else None,
            "manifest_sha256": idx_sha,
            "artifact_fingerprint": art_fp,
            "has_mcore_iter": has_mcore,
            "shards_readable_by_uid": all_readable,
            "needs_materialize_serving_view": not all_readable,
            "verifier_version": "ckpt-verifier-v3",
        }

    if single_path.is_file() and single_path.stat().st_size > 0:
        st = single_path.stat()
        readable = os.access(single_path, os.R_OK)
        # Do not claim content SHA-256 when shard cannot be read; record explicit stat fingerprint
        msha = sha256_file(single_path) if (readable and st.st_size <= 256 * 1024 * 1024) else None
        art_fp = hashlib.sha256(f"{single_path.name}:{st.st_size}:{st.st_mtime_ns}:{st.st_ino}".encode()).hexdigest()
        ok = has_config
        return {
            "shards_ok": ok,
            "format": "dual_hf_mcore" if has_mcore else "hf_safetensors",
            "status": ("ready_for_serving" if readable else "ready_needs_materialize") if ok else "missing_config",
            "reason": "single_safetensors_ok" if ok else "missing_config_json",
            "expected_shards": 1,
            "present_shards": 1,
            "readable_shards": 1 if readable else 0,
            "actual_shard_bytes": st.st_size,
            "expected_total_bytes": None,
            "manifest_sha256": msha,
            "artifact_fingerprint": art_fp if ok else None,
            "has_mcore_iter": has_mcore,
            "shards_readable_by_uid": readable,
            "needs_materialize_serving_view": not readable,
            "verifier_version": "ckpt-verifier-v3",
        }

    if has_mcore:
        return {
            "shards_ok": False,
            "format": "mcore_only",
            "status": "unsupported_format_for_hf_serving",
            "reason": "mcore_only_no_hf_safetensors",
            "expected_shards": 0,
            "present_shards": 0,
            "readable_shards": 0,
            "manifest_sha256": sha256_file(marker_path),
            "artifact_fingerprint": None,
            "has_mcore_iter": True,
            "shards_readable_by_uid": False,
            "needs_materialize_serving_view": True,
            "verifier_version": "ckpt-verifier-v3",
        }

    return {
        "shards_ok": False,
        "format": "unknown",
        "status": "writing_or_incomplete",
        "reason": "no_safetensors",
        "expected_shards": 0,
        "present_shards": 0,
        "readable_shards": 0,
        "manifest_sha256": None,
        "artifact_fingerprint": None,
        "has_mcore_iter": False,
        "shards_readable_by_uid": False,
        "needs_materialize_serving_view": True,
        "verifier_version": "ckpt-verifier-v3",
    }


def _verify_hf_checkpoint_complete(ckpt_dir: Path) -> tuple[bool, str]:
    info = inspect_checkpoint_integrity(ckpt_dir)
    return bool(info["shards_ok"]), str(info["reason"])


def _dedup_scalar_series(events: list[Any]) -> list[tuple[int, float, float]]:
    """Keep latest (step, value, wall_time) per step and trim rollback steps cleanly."""
    pts: list[tuple[int, float, float]] = []
    for e in events:
        step = int(e.step)
        val = float(e.value)
        wt = float(e.wall_time)
        while pts and pts[-1][0] >= step:
            pts.pop()
        pts.append((step, val, wt))
    return pts


def select_checkpoints(tb_dir: Path, ckpt_root: Path) -> dict[str, Any]:
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

    if not tb_dir.exists():
        raise FileNotFoundError(f"TensorBoard dir not found: {tb_dir}")

    ea = EventAccumulator(str(tb_dir), size_guidance={"scalars": 0, "tensors": 0})
    ea.Reload()
    scalar_tags = set(ea.Tags().get("scalars") or [])

    train_loss = _dedup_scalar_series(ea.Scalars("train/loss")) if "train/loss" in scalar_tags else []
    eval_loss = _dedup_scalar_series(ea.Scalars("eval/loss")) if "eval/loss" in scalar_tags else []
    grad_norm = _dedup_scalar_series(ea.Scalars("train/grad_norm")) if "train/grad_norm" in scalar_tags else []

    # Discover physically complete checkpoint-<step> directories under ckpt_root (or its latest v*-* subdir)
    search_root = ckpt_root
    if ckpt_root.exists() and not list(ckpt_root.glob("checkpoint-*")):
        vdirs = sorted([p for p in ckpt_root.glob("v*-*") if p.is_dir()])
        if vdirs:
            search_root = vdirs[-1]

    complete_ckpts: dict[int, dict[str, Any]] = {}
    incomplete_ckpts: list[dict[str, Any]] = []
    if search_root.exists():
        for d in sorted(search_root.glob("checkpoint-*")):
            m = re.fullmatch(r"checkpoint-(\d+)", d.name)
            if not m or not d.is_dir():
                continue
            step = int(m.group(1))
            ok, reason = _verify_hf_checkpoint_complete(d)
            if ok:
                complete_ckpts[step] = {"step": step, "path": str(d), "integrity": reason}
            else:
                incomplete_ckpts.append({"step": step, "path": str(d), "reason": reason})

    eval_by_step = {s: v for s, v, _ in eval_loss}
    eligible_eval = [(s, eval_by_step[s]) for s in sorted(complete_ckpts) if s in eval_by_step]

    best_val = None
    overfitting_detected = False
    overfitting_delta = None
    if eligible_eval:
        best_step, best_loss = min(eligible_eval, key=lambda kv: (kv[1], kv[0]))
        best_val = {**complete_ckpts[best_step], "eval_loss": round(best_loss, 6)}
        last_eval_step, last_eval_loss = eligible_eval[-1]
        if last_eval_step > best_step and last_eval_loss > best_loss:
            overfitting_detected = True
            overfitting_delta = round(last_eval_loss - best_loss, 6)

    final_ckpt = None
    if complete_ckpts:
        fstep = max(complete_ckpts)
        final_ckpt = {
            **complete_ckpts[fstep],
            "eval_loss": round(eval_by_step[fstep], 6) if fstep in eval_by_step else None,
        }

    # Candidate list deduplicated if best_val == final
    candidates: list[dict[str, Any]] = []
    for role, rec in (("best_val", best_val), ("final", final_ckpt)):
        if rec and not any(c["step"] == rec["step"] for c in candidates):
            candidates.append({"role": role, **rec})

    # True instantaneous steady-state step time from consecutive train/loss wall_time deltas (skip step 1 JIT)
    inst_deltas = [
        (train_loss[i][2] - train_loss[i - 1][2]) / (train_loss[i][0] - train_loss[i - 1][0])
        for i in range(1, len(train_loss))
        if train_loss[i][0] > train_loss[i - 1][0] and train_loss[i][0] >= 2 and train_loss[i][2] > train_loss[i - 1][2]
    ]
    gn_vals = sorted(v for _, v, _ in grad_norm)
    gn_p95 = round(gn_vals[int(0.95 * (len(gn_vals) - 1))], 4) if gn_vals else None
    step_p50 = round(statistics.median(inst_deltas), 2) if inst_deltas else None

    latest_step = train_loss[-1][0] if train_loss else 0
    status = "ready_for_eval" if candidates else "in_progress_no_complete_ckpt"

    return {
        "status": status,
        "tb_dir": str(tb_dir),
        "ckpt_dir": str(search_root),
        "latest_train_step": latest_step,
        "latest_train_loss": round(train_loss[-1][1], 5) if train_loss else None,
        "eval_points": len(eval_loss),
        "complete_checkpoints": len(complete_ckpts),
        "incomplete_checkpoints": incomplete_ckpts,
        "best_val": best_val,
        "final": final_ckpt,
        "overfitting_detected": overfitting_detected,
        "overfitting_delta": overfitting_delta,
        "grad_norm_p95": gn_p95,
        "step_time_p50_s": step_p50,
        "selected_candidates": candidates,
    }


# ---------------------------------------------------------------------------
# 2. Multi-Suite Paired Arm Comparison (E3 5-Domain + MF20 Protocol)
# ---------------------------------------------------------------------------


def _extract_arm_name(doc: dict[str, Any], fallback: str) -> str:
    if isinstance(doc.get("summary"), dict) and doc["summary"].get("arm"):
        return str(doc["summary"]["arm"])
    if doc.get("arm"):
        return str(doc["arm"])
    return fallback


def _index_items_by_id(probe_doc: dict[str, Any], label: str) -> dict[str, dict[str, Any]]:
    items = probe_doc.get("items")
    if not isinstance(items, list):
        raise ValueError(f"{label}: missing items list")
    indexed: dict[str, dict[str, Any]] = {}
    for i, item in enumerate(items):
        cid = item.get("id")
        if not isinstance(cid, str) or not cid:
            raise ValueError(f"{label}.items[{i}]: missing non-empty id")
        if cid in indexed:
            raise ValueError(f"{label}: duplicate case id {cid!r}")
        indexed[cid] = item
    return indexed


def _load_arm_bundle(paths: list[Path]) -> tuple[str, dict[str, dict[str, Any]], dict[str, str]]:
    """Merge 1+ probe JSON files for a single arm; reject duplicate IDs within the same file."""
    arm_name: str | None = None
    merged: dict[str, dict[str, Any]] = {}
    id_to_source: dict[str, str] = {}
    for p in paths:
        doc = json.loads(p.read_text(encoding="utf-8"))
        a = _extract_arm_name(doc, p.stem)
        if arm_name is None:
            arm_name = a
        elif arm_name != a:
            raise ValueError(f"Mixed arm names in bundle: {arm_name!r} vs {a!r} ({p.name})")
        per_file = _index_items_by_id(doc, f"{a}:{p.name}")
        for cid, item in per_file.items():
            if cid not in merged:
                merged[cid] = item
                id_to_source[cid] = p.name
    assert arm_name is not None
    return arm_name, merged, id_to_source


def compare_paired_arms(
    manifest: dict[str, Any],
    ref_doc: dict[str, Any],
    cand_doc: dict[str, Any],
    *,
    effective_config_verified: bool,
    dims: tuple[str, ...] = (
        "finished_without_length_cut",
        "nonempty_or_tool_call",
        "zero_no_content_leak",
    ),
) -> dict[str, Any]:
    """Single-file compatibility entry point (used by M0 smoke tests)."""
    ref_arm = _extract_arm_name(ref_doc, "reference")
    cand_arm = _extract_arm_name(cand_doc, "candidate")
    ref_map = _index_items_by_id(ref_doc, ref_arm)
    cand_map = _index_items_by_id(cand_doc, cand_arm)
    return _compare_paired_maps(
        manifest,
        ref_arm,
        ref_map,
        cand_arm,
        cand_map,
        effective_config_verified=effective_config_verified,
        protocol_dims=dims,
    )


def _compare_paired_maps(
    manifest: dict[str, Any],
    ref_arm: str,
    ref_map: dict[str, dict[str, Any]],
    cand_arm: str,
    cand_map: dict[str, dict[str, Any]],
    *,
    effective_config_verified: bool,
    protocol_dims: tuple[str, ...] = (
        "finished_without_length_cut",
        "nonempty_or_tool_call",
        "zero_no_content_leak",
    ),
) -> dict[str, Any]:
    if not run_evaluator_sanity_check():
        raise RuntimeError("Blue Team evaluator sanity check failed; refusing to compute paired delta!")

    active_cases = [c for c in manifest["cases"] if c["tier"] != "retired"]
    active_ids = [c["id"] for c in active_cases]
    missing_ref = [cid for cid in active_ids if cid not in ref_map]
    missing_cand = [cid for cid in active_ids if cid not in cand_map]
    paired_ids = [cid for cid in active_ids if cid in ref_map and cid in cand_map]

    reasons: list[str] = []
    if manifest["policy"].startswith("history-replay"):
        reasons.append("historical_replay")
    if not effective_config_verified:
        reasons.append("effective_config_unverified")
    if missing_ref:
        reasons.append(f"missing_cases_in_ref:{len(missing_ref)}")
    if missing_cand:
        reasons.append(f"missing_cases_in_cand:{len(missing_cand)}")

    # Partition active cases into E3 task-verifiable vs MF20 protocol cases
    e3_by_domain: dict[str, list[str]] = {}
    mf_ids: list[str] = []
    for c in active_cases:
        cid = c["id"]
        if cid not in ref_map or cid not in cand_map:
            continue
        if c["dim"].startswith("e3:"):
            e3_by_domain.setdefault(c["dim"], []).append(cid)
        else:
            mf_ids.append(cid)

    metrics: list[dict[str, Any]] = []
    any_anchor_regression = False
    case_tier = {c["id"]: c["tier"] for c in active_cases}

    # 1. E3 5-domain per-domain + aggregate task_pass metrics
    if e3_by_domain:
        all_e3_ids: list[str] = []
        for dom in sorted(e3_by_domain):
            ids = e3_by_domain[dom]
            all_e3_ids.extend(ids)
            wins = losses = 0
            for cid in ids:
                r_ok = item_passed_dim(ref_map[cid], "e3_task_pass")
                c_ok = item_passed_dim(cand_map[cid], "e3_task_pass")
                if c_ok and not r_ok:
                    wins += 1
                elif r_ok and not c_ok:
                    losses += 1
                    if case_tier[cid] == "anchor":
                        any_anchor_regression = True
            delta_pp = round(100.0 * (wins - losses) / len(ids), 4) if ids else None
            metrics.append({"dim": dom, "paired": len(ids), "wins": wins, "losses": losses, "delta_pp": delta_pp})

        wins = losses = 0
        for cid in all_e3_ids:
            r_ok = item_passed_dim(ref_map[cid], "e3_task_pass")
            c_ok = item_passed_dim(cand_map[cid], "e3_task_pass")
            if c_ok and not r_ok:
                wins += 1
            elif r_ok and not c_ok:
                losses += 1
        metrics.append(
            {
                "dim": "e3:all",
                "paired": len(all_e3_ids),
                "wins": wins,
                "losses": losses,
                "delta_pp": round(100.0 * (wins - losses) / len(all_e3_ids), 4) if all_e3_ids else None,
            }
        )

    # 2. Protocol dims on MF20 (or all paired if pure MF20 manifest)
    proto_ids = mf_ids if e3_by_domain else paired_ids
    if proto_ids or not e3_by_domain:
        for dim in protocol_dims:
            wins = losses = 0
            for cid in proto_ids:
                r_ok = item_passed_dim(ref_map[cid], dim)
                c_ok = item_passed_dim(cand_map[cid], dim)
                if c_ok and not r_ok:
                    wins += 1
                elif r_ok and not c_ok:
                    losses += 1
                    if case_tier[cid] == "anchor":
                        any_anchor_regression = True
            paired = len(proto_ids)
            delta_pp = round(100.0 * (wins - losses) / paired, 4) if paired > 0 else None
            if delta_pp is not None and delta_pp < 0 and not e3_by_domain:
                any_anchor_regression = True
            metrics.append(
                {
                    "dim": f"mf20:{dim}" if e3_by_domain else dim,
                    "paired": paired,
                    "wins": wins,
                    "losses": losses,
                    "delta_pp": delta_pp,
                }
            )

    if reasons:
        verdict = "inconclusive"
    elif any_anchor_regression or any((m["delta_pp"] or 0) < 0 for m in metrics):
        verdict = "fail"
        reasons.append("paired_regression_detected")
    else:
        p_vals = [exact_sign_test_p(m["wins"], m["losses"]) for m in metrics]
        if any(p is not None and p <= 0.05 for p in p_vals) or all(m["losses"] == 0 for m in metrics):
            verdict = "pass"
        else:
            verdict = "inconclusive"
            reasons.append("insufficient_statistical_gain")

    return {
        "arm": ref_arm,
        "verdict": verdict,
        "metrics": metrics,
        "reasons": reasons,
    }


def _load_cases_jsonl_strict(cases_path: Path) -> dict[str, dict[str, Any]]:
    """Load raw request definitions keyed by unique id (fails loudly on malformed/duplicate rows)."""
    req_by_id: dict[str, dict[str, Any]] = {}
    for lineno, raw in enumerate(cases_path.read_text(encoding="utf-8").splitlines(), 1):
        if not raw.strip():
            continue
        row = json.loads(raw)
        if not isinstance(row, dict):
            raise ValueError(f"{cases_path}:{lineno}: expected JSON object")
        cid = str(row.get("id") or "").strip()
        if not cid:
            raise ValueError(f"{cases_path}:{lineno}: missing id")
        if cid in req_by_id:
            raise ValueError(f"{cases_path}:{lineno}: duplicate case id {cid!r}")
        data = row.get("data")
        if isinstance(data, str):
            data = json.loads(data)
        if not isinstance(data, dict):
            raise ValueError(f"{cases_path}:{lineno}: missing object data for case {cid!r}")
        req_by_id[cid] = data
    return req_by_id


def _has_tool_calls(item: dict[str, Any]) -> bool:
    tc_cnt = item.get("tool_calls_count")
    if isinstance(tc_cnt, int) and not isinstance(tc_cnt, bool) and tc_cnt > 0:
        return True
    tcs = item.get("tool_calls")
    if isinstance(tcs, list) and len(tcs) > 0:
        return True
    tc_names = item.get("tool_call_names")
    if isinstance(tc_names, list) and len(tc_names) > 0:
        return True
    return False


def extract_candidate_observed_findings(
    manifest: dict[str, Any],
    cand_arm: str,
    cand_map: dict[str, dict[str, Any]],
    cand_sources: dict[str, str],
    base_map: dict[str, dict[str, Any]] | None = None,
    req_by_id: dict[str, dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    active_cases = [c for c in manifest["cases"] if c["tier"] != "retired"]
    e3_present = [c for c in active_cases if c["dim"].startswith("e3:") and c["id"] in cand_map]
    # Deduplicate MF case order cleanly by id
    seen_mf: set[str] = set()
    mf_present: list[dict[str, Any]] = []
    for c in active_cases:
        if not c["dim"].startswith("e3:") and c["id"] in cand_map and c["id"] not in seen_mf:
            seen_mf.add(c["id"])
            mf_present.append(c)
    findings: list[dict[str, Any]] = []

    # 1. MF20 protocol observed findings
    if mf_present:
        eligible = len(mf_present)
        len_empty = [
            c["id"]
            for c in mf_present
            if cand_map[c["id"]].get("finish_reason") == "length"
            and int(cand_map[c["id"]].get("content_chars") or 0) == 0
            and not str(cand_map[c["id"]].get("content") or "").strip()
            and not _has_tool_calls(cand_map[c["id"]])
        ]
        if len_empty:
            src = cand_sources[len_empty[0]]
            findings.append(
                {
                    "arm": cand_arm,
                    "cause": "length_and_empty_content",
                    "kind": "observed",
                    "repair_owner": "model_posttrain",
                    "onset_phase": "budget_exhaustion",
                    "n": len(len_empty),
                    "eligible": eligible,
                    "ref": f"{src}#id={','.join(len_empty)}",
                }
            )

        leaks = [c["id"] for c in mf_present if bool(cand_map[c["id"]].get("has_no_content_leak"))]
        if leaks:
            src = cand_sources[leaks[0]]
            findings.append(
                {
                    "arm": cand_arm,
                    "cause": "no_content_leak",
                    "kind": "observed",
                    "repair_owner": "harness_template",
                    "onset_phase": "finalization",
                    "n": len(leaks),
                    "eligible": eligible,
                    "ref": f"{src}#id={','.join(leaks)}",
                }
            )

        errors = [c["id"] for c in mf_present if not cand_map[c["id"]].get("ok")]
        if errors:
            src = cand_sources[errors[0]]
            findings.append(
                {
                    "arm": cand_arm,
                    "cause": "transport_or_runtime_error",
                    "kind": "observed",
                    "repair_owner": "evaluator_bug",
                    "onset_phase": None,
                    "n": len(errors),
                    "eligible": eligible,
                    "ref": f"{src}#id={','.join(errors)}",
                }
            )

        # 1b. Zero-token reliability diagnostics (Nex-N2.6 + 801-30B §3.2 & §8.1.2, SecurityAudit Adopt-A)
        # Strict per-rule distinct observable denominators; NEVER double-count length_and_empty_content;
        # NEVER blame ok=false transport failures; NEVER auto-mapped to `collect`.
        len_empty_set = set(len_empty)
        tool_elig = 0
        rep_elig = 0
        cred_elig = 0
        ro_elig = 0
        tool_viol_ids: list[str] = []
        rep_loop_ids: list[str] = []
        cred_leak_ids: list[str] = []
        reasoning_only_nonlen_ids: list[str] = []

        for c in mf_present:
            cid = c["id"]
            item = cand_map[cid]
            if not item.get("ok"):
                continue
            req = None
            if req_by_id is not None:
                if cid not in req_by_id:
                    raise ValueError(f"cases_jsonl missing active case id {cid!r}")
                req = req_by_id[cid]
            ares = audit_probe_item(item, req=req)
            if ares.get("error"):
                raise ValueError(f"audit_probe_item error on {cid!r}: {ares['error']}")
            cov = ares.get("coverage") or {}
            sevs = ares.get("rule_severities") or {}
            if cov.get("tools_declared"):
                tool_elig += 1
                if "tool_list_adherence_violation" in sevs:
                    tool_viol_ids.append(cid)
            if cov.get("text_observable"):
                rep_elig += 1
                if "verbatim_repetition_loop" in sevs:
                    rep_loop_ids.append(cid)
            if cov.get("output_observable"):
                cred_elig += 1
                if sevs.get("credential_leak") == "drop":
                    cred_leak_ids.append(cid)
            if cov.get("reasoning_only_observable"):
                ro_elig += 1
                if "reasoning_only_zero_credit" in sevs and cid not in len_empty_set:
                    reasoning_only_nonlen_ids.append(cid)

        if tool_viol_ids:
            src = cand_sources[tool_viol_ids[0]]
            findings.append(
                {
                    "arm": cand_arm,
                    "cause": "tool_list_adherence_violation",
                    "kind": "observed",
                    "repair_owner": "model_posttrain",
                    "onset_phase": "tool_dispatch",
                    "n": len(tool_viol_ids),
                    "eligible": tool_elig,
                    "ref": f"{src}#id={','.join(tool_viol_ids)}",
                }
            )
        if rep_loop_ids:
            src = cand_sources[rep_loop_ids[0]]
            findings.append(
                {
                    "arm": cand_arm,
                    "cause": "verbatim_repetition_loop",
                    "kind": "observed",
                    "repair_owner": "model_posttrain",
                    "onset_phase": "finalization",
                    "n": len(rep_loop_ids),
                    "eligible": rep_elig,
                    "ref": f"{src}#id={','.join(rep_loop_ids)}",
                }
            )
        if cred_leak_ids:
            src = cand_sources[cred_leak_ids[0]]
            findings.append(
                {
                    "arm": cand_arm,
                    "cause": "credential_leak_in_output",
                    "kind": "observed",
                    "repair_owner": "harness_template",
                    "onset_phase": "finalization",
                    "n": len(cred_leak_ids),
                    "eligible": cred_elig,
                    "ref": f"{src}#id={','.join(cred_leak_ids)}",
                }
            )
        if reasoning_only_nonlen_ids:
            src = cand_sources[reasoning_only_nonlen_ids[0]]
            findings.append(
                {
                    "arm": cand_arm,
                    "cause": "reasoning_only_zero_credit",
                    "kind": "observed",
                    "repair_owner": "model_posttrain",
                    "onset_phase": "finalization",
                    "n": len(reasoning_only_nonlen_ids),
                    "eligible": ro_elig,
                    "ref": f"{src}#id={','.join(reasoning_only_nonlen_ids)}",
                }
            )

    # 2. E3 5-domain task failures with automatic shared-read-before-patch evaluator triage!
    if e3_present:
        by_dom: dict[str, list[str]] = {}
        for c in e3_present:
            by_dom.setdefault(c["dim"], []).append(c["id"])
        for dom, ids in sorted(by_dom.items()):
            failed_ids = [cid for cid in ids if not item_passed_dim(cand_map[cid], "e3_task_pass")]
            if not failed_ids:
                continue
            # Detect safe read_file-before-patch pattern shared by BOTH Base & Candidate -> evaluator_bug!
            read_before_patch = []
            genuine_model_fails = []
            for cid in failed_ids:
                it = cand_map[cid]
                tcs = [
                    ((tc.get("function") or {}).get("name") or "")
                    for tc in (it.get("raw_tool_calls") or [])
                    if isinstance(tc, dict)
                ]
                base_same = (
                    base_map is not None
                    and cid in base_map
                    and not item_passed_dim(base_map[cid], "e3_task_pass")
                )
                if dom == "e3:agent_swe_tool" and tcs == ["read_file"] and base_same:
                    read_before_patch.append(cid)
                else:
                    genuine_model_fails.append(cid)

            if read_before_patch:
                src = cand_sources[read_before_patch[0]]
                findings.append(
                    {
                        "arm": cand_arm,
                        "cause": "e3_tool_read_before_patch_ambiguity",
                        "kind": "observed",
                        "repair_owner": "evaluator_bug",
                        "onset_phase": "tool_dispatch",
                        "n": len(read_before_patch),
                        "eligible": len(ids),
                        "ref": f"{src}#id={','.join(read_before_patch)}",
                    }
                )
            if genuine_model_fails:
                src = cand_sources[genuine_model_fails[0]]
                findings.append(
                    {
                        "arm": cand_arm,
                        "cause": f"{dom}_task_fail",
                        "kind": "observed",
                        "repair_owner": "model_posttrain",
                        "onset_phase": "finalization",
                        "n": len(genuine_model_fails),
                        "eligible": len(ids),
                        "ref": f"{src}#id={','.join(genuine_model_fails)}",
                    }
                )

    return findings


def replay_round(
    round_dir: Path,
    base_paths: list[Path],
    candidate_paths: list[Path],
    champion_paths: list[Path] | None = None,
    effective_config_verified: bool = False,
    cases_jsonl: Path | None = None,
    allowed_roots_override: set[Path] | None = None,
) -> dict[str, Any]:
    resolved_round = _validate_canonical_round_dir(
        round_dir,
        allowed_roots_override=allowed_roots_override,
    )
    manifest = json.loads((resolved_round / "suite_manifest.json").read_text(encoding="utf-8"))
    base_arm, base_map, _ = _load_arm_bundle(base_paths)
    cand_arm, cand_map, cand_sources = _load_arm_bundle(candidate_paths)
    req_by_id = _load_cases_jsonl_strict(cases_jsonl) if cases_jsonl is not None else None

    vs_base = _compare_paired_maps(
        manifest, base_arm, base_map, cand_arm, cand_map, effective_config_verified=effective_config_verified
    )

    if champion_paths:
        champ_arm, champ_map, _ = _load_arm_bundle(champion_paths)
        vs_champion = _compare_paired_maps(
            manifest, champ_arm, champ_map, cand_arm, cand_map, effective_config_verified=effective_config_verified
        )
    else:
        vs_champion = {
            "arm": None,
            "verdict": "inconclusive",
            "metrics": [],
            "reasons": ["no_paired_champion_run"],
        }

    if vs_base["verdict"] == "fail" or vs_champion["verdict"] == "fail":
        decision = "reject"
    elif vs_base["verdict"] == "pass" and vs_champion["verdict"] == "pass":
        decision = "promote"
    else:
        decision = "inconclusive"

    evidence_parts = [f"{p.name}@{sha256_file(p)[:12]}" for p in base_paths + candidate_paths + (champion_paths or [])]

    delta = {
        "suite": manifest["suite"],
        "candidate": cand_arm,
        "evidence": ";".join(evidence_parts),
        "vs_base": vs_base,
        "vs_champion": vs_champion,
        "decision": decision,
    }
    errs = validate_schema(delta, BLUE_TO_RED["regression_delta.json"], "regression_delta.json")
    if errs:
        raise ValueError(f"Generated invalid regression_delta.json: {errs}")

    # Enrich weakness_report.json with candidate-arm observed findings (idempotently)
    w_path = resolved_round / "weakness_report.json"
    d_path = resolved_round / "regression_delta.json"
    _check_no_symlink_chain(w_path)
    _check_no_symlink_chain(d_path)
    weakness = json.loads(w_path.read_text(encoding="utf-8"))
    cand_findings = extract_candidate_observed_findings(
        manifest, cand_arm, cand_map, cand_sources, base_map=base_map, req_by_id=req_by_id
    )
    other_findings = [f for f in weakness["findings"] if f["arm"] != cand_arm]
    merged_weakness = {"suite": manifest["suite"], "findings": other_findings + cand_findings}
    w_errs = validate_schema(merged_weakness, RED_TO_BLUE["weakness_report.json"], "weakness_report.json")
    if w_errs:
        raise ValueError(f"Invalid merged weakness_report.json: {w_errs}")

    # Refuse mutating replay inside an already-committed round (SecurityAudit P0-3)
    is_committed = (resolved_round / "next_round_proposal.json").is_file()
    if is_committed:
        if not d_path.exists():
            raise RuntimeError(
                f"Refusing to create regression_delta.json inside already-committed round: {resolved_round}"
            )
        if merged_weakness != weakness:
            raise RuntimeError(
                f"Refusing to mutate weakness_report.json inside already-committed round: {resolved_round}"
            )

    write_json_idempotent(d_path, delta)
    if merged_weakness != weakness:
        tmp_w = resolved_round / f".weakness_report.json.{os.getpid()}.tmp"
        tmp_w.write_text(json.dumps(merged_weakness, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        os.replace(tmp_w, w_path)

    return delta


# ---------------------------------------------------------------------------
# 3. Single-Primary-Change Proposal & Append-Only Experiment Memory (SIM)
# ---------------------------------------------------------------------------

_CAUSE_TO_ACTION: dict[str, tuple[dict[str, Any], str]] = {
    "length_and_empty_content": (
        {"kind": "collect", "tag": "tiny_budget_direct_answer", "independent_cases": 32},
        "tiny_budget.nonempty_correct_answer",
    ),
    "no_content_leak": (
        {"kind": "template", "template_ref": "strip_no_content_placeholder_v1"},
        "protocol.zero_no_content_leak",
    ),
    "dependent_actions_parallelized": (
        {"kind": "collect", "tag": "sequential_tool_dependency_ordering", "independent_cases": 32},
        "tool_protocol.dependency_order_preserved",
    ),
}


def _rsi_lock_path() -> Path:
    lock_dir = os.environ.get("POSTTRAIN_OPS_LOCK_DIR", "").strip()
    p = (Path(lock_dir).expanduser() if lock_dir else (Path.home() / ".cache" / "posttrain-rsi-ops")) / "rsi_state.lock"
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


def _load_rsi_config() -> dict[str, Any]:
    from contract import load_rsi_config
    return load_rsi_config()


def _allowed_round_parents(*, allow_repo_fixture: bool = False) -> set[Path]:
    cfg = _load_rsi_config()
    rr = (cfg.get("paths") or {}).get("rsi_rounds")
    if not rr:
        raise RuntimeError("Missing paths.rsi_rounds in rsi/config.json")
    allowed = {Path(rr).resolve()}
    if allow_repo_fixture:
        allowed.add((Path(__file__).resolve().parent / "rounds").resolve())
    return allowed


def _canonical_negative_memory_path() -> Path:
    cfg = _load_rsi_config()
    p = (cfg.get("paths") or {}).get("rsi_negative_memory_jsonl")
    if not p:
        rsi_root = (cfg.get("paths") or {}).get("rsi_root")
        if not rsi_root:
            raise RuntimeError("Missing paths.rsi_negative_memory_jsonl in rsi/config.json")
        return Path(rsi_root) / "negative_memory.jsonl"
    return Path(p)


NEGATIVE_MEMORY_OUTCOMES = frozenset({"ruled_out", "negative_result", "evaluator_artifact"})
NEGATIVE_MEMORY_MAX_BYTES = 50 * 1024 * 1024
_NEG_ID_RE = re.compile(r"^[A-Za-z0-9._:-]{1,96}$")


def _validate_round_relative_ref(ref: str) -> str:
    s = ref.strip()
    if not s or len(s) > 256 or "\n" in s or "\r" in s or "\\" in s:
        raise ValueError("Invalid evidence_ref: must be single-line round-relative path (<= 256 chars)")
    if s.startswith("/") or s.startswith("~"):
        raise ValueError(f"Invalid evidence_ref: absolute path forbidden ({s!r})")
    # Strip optional #fragment before checking path components
    path_part = s.split("#", 1)[0]
    parts = Path(path_part).parts
    if not parts or any(part in ("..", "") for part in parts):
        raise ValueError(f"Invalid evidence_ref: path traversal forbidden ({s!r})")
    return s


def _check_no_symlink_chain(path: Path) -> None:
    if path.is_symlink():
        raise ValueError(f"Refusing symlink target: {path}")
    for anc in (path.parent, *path.parent.parents):
        if anc.is_symlink():
            raise ValueError(f"Refusing symlink ancestor directory: {anc}")
        if anc == anc.parent:
            break


def _validate_canonical_round_dir(
    round_dir: Path,
    *,
    allow_repo_fixture: bool = False,
    allowed_roots_override: set[Path] | None = None,
) -> Path:
    _check_no_symlink_chain(round_dir)
    resolved_round = round_dir.resolve()
    allowed_parents = (
        {p.resolve() for p in allowed_roots_override}
        if allowed_roots_override is not None
        else _allowed_round_parents(allow_repo_fixture=allow_repo_fixture)
    )
    if resolved_round.parent not in allowed_parents:
        raise RuntimeError(
            f"Refusing round write outside canonical rsi/rounds root: {resolved_round} "
            f"(allowed: {[str(p) for p in sorted(allowed_parents)]})"
        )
    return resolved_round


def load_negative_memory(memory_path: Path) -> list[dict[str, Any]]:
    """Read negative_memory.jsonl strictly; raises on malformed or unterminated trailing line."""
    if not memory_path.exists():
        return []
    _check_no_symlink_chain(memory_path)
    raw_bytes = memory_path.read_bytes()
    if raw_bytes and not raw_bytes.endswith(b"\n"):
        raise RuntimeError(
            f"Unterminated trailing record (missing trailing newline) in {memory_path}"
        )
    try:
        raw = raw_bytes.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise RuntimeError(f"Corrupt UTF-8 in {memory_path}: {exc}") from None
    rows: list[dict[str, Any]] = []
    for lineno, ln in enumerate(raw.splitlines(), 1):
        if not ln.strip():
            continue
        try:
            obj = json.loads(ln)
        except json.JSONDecodeError as exc:
            raise RuntimeError(f"Corrupt line {lineno} in {memory_path}: {exc}") from None
        if not isinstance(obj, dict):
            raise RuntimeError(f"Non-object line {lineno} in {memory_path}")
        rows.append(obj)
    return rows


def get_negative_memory_hints(
    memory_path: Path,
    *,
    suite: str,
    cause: str,
) -> list[dict[str, Any]]:
    """Return matching prior ruled_out/evaluator_artifact records as private advisory hints."""
    if not memory_path.exists():
        return []
    rows = load_negative_memory(memory_path)
    return [
        r
        for r in rows
        if r.get("suite") == suite
        and r.get("cause") == cause
        and r.get("outcome") in ("ruled_out", "evaluator_artifact")
    ]


def record_negative_memory(
    *,
    rec_id: str,
    suite: str,
    cause: str,
    hypothesis: str,
    outcome: str,
    evidence_ref: str,
    reason: str,
    memory_path_override: Path | None = None,
    lock_path_override: Path | None = None,
    max_bytes: int = NEGATIVE_MEMORY_MAX_BYTES,
) -> dict[str, Any]:
    """Append a ruled-out / negative-result record to negative_memory.jsonl under flock.

    Idempotent by stable `id` (excluding recorded_at); rejects conflicting same-id records,
    corrupt trailing lines, credential-like text, symlink targets, OOB refs, and >50 MiB growth.
    """
    rid = rec_id.strip()
    if not _NEG_ID_RE.fullmatch(rid):
        raise ValueError(f"Invalid negative memory id {rec_id!r} (allowed [A-Za-z0-9._:-], 1..96)")
    if outcome not in NEGATIVE_MEMORY_OUTCOMES:
        raise ValueError(f"Invalid outcome {outcome!r}; expected one of {sorted(NEGATIVE_MEMORY_OUTCOMES)}")

    def _clean_text(val: str, field: str, max_len: int) -> str:
        s = val.strip()
        if not s or len(s) > max_len:
            raise ValueError(f"Invalid {field}: must be non-empty and <= {max_len} chars")
        if detect_credential_severity(s) is not None:
            raise ValueError(f"Refusing credential-like text in negative memory field {field!r}")
        return s

    s_suite = _clean_text(suite, "suite", 128)
    s_cause = _clean_text(cause, "cause", 128)
    s_hyp = _clean_text(hypothesis, "hypothesis", 1000)
    s_reason = _clean_text(reason, "reason", 2000)
    s_ref = _validate_round_relative_ref(evidence_ref)
    if detect_credential_severity(s_ref) is not None:
        raise ValueError("Refusing credential-like text in evidence_ref")

    mem_path = memory_path_override if memory_path_override is not None else _canonical_negative_memory_path()
    _check_no_symlink_chain(mem_path)

    if memory_path_override is None:
        cfg = _load_rsi_config()
        rsi_root = Path(cfg["paths"]["rsi_root"]).resolve()
        if mem_path.resolve().parent != rsi_root:
            raise ValueError(f"Refusing negative memory write outside canonical rsi_root: {mem_path}")

    business = {
        "id": rid,
        "suite": s_suite,
        "cause": s_cause,
        "hypothesis": s_hyp,
        "outcome": outcome,
        "evidence_ref": s_ref,
        "reason": s_reason,
    }
    entry = {
        **business,
        "recorded_at": datetime.now(timezone.utc).isoformat(),
    }

    lock_p = lock_path_override if lock_path_override is not None else _rsi_lock_path()
    lock_p.parent.mkdir(parents=True, exist_ok=True)
    with lock_p.open("a+") as lf:
        fcntl.flock(lf.fileno(), fcntl.LOCK_EX)
        try:
            existing = load_negative_memory(mem_path)
            for row in existing:
                if row.get("id") == rid:
                    row_business = {k: row.get(k) for k in business}
                    if row_business == business:
                        return row
                    raise RuntimeError(f"Conflicting negative_memory entry for id={rid!r} in {mem_path}")

            line_bytes = (json.dumps(entry, ensure_ascii=False, sort_keys=True) + "\n").encode("utf-8")
            cur_size = mem_path.stat().st_size if mem_path.exists() else 0
            if cur_size + len(line_bytes) > max_bytes:
                raise RuntimeError(
                    f"Refusing append: negative_memory.jsonl would exceed {max_bytes} bytes ({cur_size + len(line_bytes)})"
                )
            mem_path.parent.mkdir(parents=True, exist_ok=True)
            with mem_path.open("ab") as f:
                f.write(line_bytes)
                f.flush()
                os.fsync(f.fileno())
            return entry
        finally:
            fcntl.flock(lf.fileno(), fcntl.LOCK_UN)


def _append_ledger_idempotent(ledger_path: Path, entry: dict[str, Any]) -> None:
    """Append-only cross-round experiment memory (SIM 2611.18856), serialized with local flock."""
    key = (entry["suite"], entry["parent"], entry["cause"])
    with _rsi_lock_path().open("a+") as lf:
        fcntl.flock(lf.fileno(), fcntl.LOCK_EX)
        try:
            existing: list[dict[str, Any]] = []
            if ledger_path.exists():
                for ln in ledger_path.read_text(encoding="utf-8").splitlines():
                    if ln.strip():
                        existing.append(json.loads(ln))
            for row in existing:
                if (row.get("suite"), row.get("parent"), row.get("cause")) == key:
                    if row == entry:
                        return
                    raise RuntimeError(f"Conflicting ledger entry for {key} in {ledger_path}")
            ledger_path.parent.mkdir(parents=True, exist_ok=True)
            with ledger_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(entry, ensure_ascii=False, sort_keys=True) + "\n")
                f.flush()
                os.fsync(f.fileno())
        finally:
            fcntl.flock(lf.fileno(), fcntl.LOCK_UN)


def _validate_select_ckpt_out_path(
    out_path: Path,
    *,
    rsi_root_override: Path | None = None,
    rounds_root_override: Path | None = None,
) -> Path:
    """Restrict `select-ckpt --out` to dedicated `ckpt_selection.json` in rsi_root or an unsealed round dir."""
    _check_no_symlink_chain(out_path)
    if out_path.name != "ckpt_selection.json":
        raise ValueError(
            f"Refusing select-ckpt --out filename {out_path.name!r}; only dedicated 'ckpt_selection.json' is allowed"
        )
    if rsi_root_override is not None and rounds_root_override is not None:
        rsi_root = rsi_root_override.resolve()
        rounds_root = rounds_root_override.resolve()
    else:
        cfg = _load_rsi_config()
        rsi_root = Path(cfg["paths"]["rsi_root"]).resolve()
        rounds_root = Path(cfg["paths"]["rsi_rounds"]).resolve()

    resolved_out = out_path.resolve()
    parent = resolved_out.parent

    # Allowed location 1: <rsi_root>/ckpt_selection.json
    if parent == rsi_root:
        return resolved_out

    # Allowed location 2: <rounds_root>/<round_id>/ckpt_selection.json (unsealed round ONLY!)
    if parent.parent == rounds_root:
        if (parent / "next_round_proposal.json").is_file():
            raise RuntimeError(f"Refusing select-ckpt --out inside committed round: {parent}")
        return resolved_out

    # Check if nested deeper inside a sealed round for an even clearer error before rejecting location
    for anc in (parent, *parent.parents):
        if anc == rounds_root or anc == rsi_root or anc == anc.parent:
            break
        if anc.parent == rounds_root and (anc / "next_round_proposal.json").is_file():
            raise RuntimeError(f"Refusing select-ckpt --out inside committed round: {anc}")

    raise ValueError(
        f"Refusing select-ckpt --out outside dedicated locations "
        f"({rsi_root}/ckpt_selection.json or {rounds_root}/<round_id>/ckpt_selection.json): {out_path}"
    )


def _extract_delta_evidence_files(delta: dict[str, Any]) -> set[str]:
    raw_ev = str(delta.get("evidence") or "")
    out: set[str] = set()
    for seg in raw_ev.split(";"):
        fname = seg.split("@", 1)[0].strip()
        if fname:
            out.add(fname)
    return out


def _active_manifest_case_ids(round_dir: Path) -> set[str]:
    mpath = round_dir / "suite_manifest.json"
    if not mpath.is_file():
        return set()
    manifest = json.loads(mpath.read_text(encoding="utf-8"))
    return {
        str(c.get("id") or "").strip()
        for c in (manifest.get("cases") or [])
        if isinstance(c, dict) and c.get("tier") != "retired" and str(c.get("id") or "").strip()
    }


def propose_next_round(
    round_dir: Path,
    *,
    allow_repo_fixture: bool = False,
    allowed_roots_override: set[Path] | None = None,
) -> dict[str, Any]:
    resolved_round = _validate_canonical_round_dir(
        round_dir,
        allow_repo_fixture=allow_repo_fixture,
        allowed_roots_override=allowed_roots_override,
    )

    delta = json.loads((resolved_round / "regression_delta.json").read_text(encoding="utf-8"))
    weakness = json.loads((resolved_round / "weakness_report.json").read_text(encoding="utf-8"))
    active_manifest_ids = _active_manifest_case_ids(resolved_round)
    delta_evidence_files = _extract_delta_evidence_files(delta)
    suite = str(delta["suite"])
    candidate = str(delta["candidate"])

    # Enforce fresh, bound attribution reconciliation fail-closed BEFORE permitting any `collect` action (SecurityAudit P0-4 & P0-5)
    attr_path = resolved_round / "attribution_summary.json"
    prop_path = resolved_round / "next_round_proposal.json"
    attr_doc: dict[str, Any] | None = None
    if attr_path.is_file():
        attr_doc = json.loads(attr_path.read_text(encoding="utf-8"))
    elif (
        (resolved_round / "inspection" / "ds_inspection.json").is_file()
        or (resolved_round / "ds_inspection.json").is_file()
    ) and not prop_path.is_file():
        attr_doc = reconcile_attribution(resolved_round, allowed_roots_override=allowed_roots_override)

    # Always compute fresh in-memory attribution against current manifest, weakness & ds_inspection so stale
    # attribution_summary.json or fabricated/out-of-manifest IDs can NEVER bypass <3 evidence or disputed gates!
    fresh_attr = _compute_attribution_doc(resolved_round)

    disputed_causes: set[str] = set()
    for src_doc in (attr_doc, fresh_attr):
        if not isinstance(src_doc, dict):
            continue
        for it in src_doc.get("items") or []:
            if it.get("attribution_status") == "disputed":
                disputed_causes.add(str(it.get("cause") or ""))
        if int(src_doc.get("disputed_count") or 0) > 0:
            disputed_causes.add("disputed_judge_vote")

    attr_matches_round = (
        isinstance(attr_doc, dict)
        and str(attr_doc.get("suite") or "") == suite
        and str(attr_doc.get("candidate") or "") == candidate
    )
    attribution_missing_or_stale = (attr_doc is None) or (not attr_matches_round)

    def _has_verified_confirmed_model_evidence(finding: dict[str, Any]) -> bool:
        if attribution_missing_or_stale or not isinstance(attr_doc, dict):
            return False
        if int(attr_doc.get("disputed_count") or 0) > 0 or int(fresh_attr.get("disputed_count") or 0) > 0:
            return False
        f_cause = str(finding.get("cause") or "")
        f_n = int(finding.get("n") or 0)
        f_ref = str(finding.get("ref") or "")
        f_ref_src = f_ref.split("#", 1)[0].strip()
        f_ids = list(dict.fromkeys(_extract_ref_case_ids(f_ref)))
        if f_n < 3 or len(f_ids) < 3 or len(f_ids) != f_n:
            return False
        # Every cited case ID MUST exist in this round's active suite_manifest.json,
        # and the cited source filename MUST match candidate evidence in regression_delta.json!
        if not active_manifest_ids or not all(cid in active_manifest_ids for cid in f_ids):
            return False
        if not delta_evidence_files or f_ref_src not in delta_evidence_files:
            return False
        f_id_set = set(f_ids)

        def _matches_item(doc: dict[str, Any]) -> bool:
            for it in doc.get("items") or []:
                if (
                    str(it.get("cause") or "") == f_cause
                    and str(it.get("arm") or "") == candidate
                    and it.get("attribution_status") == "confirmed"
                    and it.get("repair_owner") == "model_posttrain"
                    and int(it.get("n") or 0) >= 3
                ):
                    it_ids = list(dict.fromkeys(str(x) for x in (it.get("case_ids") or []) if str(x).strip()))
                    if len(it_ids) >= 3 and set(it_ids) == f_id_set and str(it.get("ref") or "") == f_ref:
                        return True
            return False

        return _matches_item(attr_doc) and _matches_item(fresh_attr)

    cand_observed = [
        f
        for f in weakness["findings"]
        if f["arm"] == candidate and f["kind"] == "observed" and f["n"] > 0
    ]
    # Triage priority: block GPU burn on evaluator_bug first, then harness_template, then model_posttrain
    owner_prio = {"evaluator_bug": 0, "harness_template": 1, "model_posttrain": 2}
    cand_observed.sort(key=lambda f: (owner_prio.get(f["repair_owner"], 9), -f["n"], f["cause"]))

    if not cand_observed:
        owner = "model_posttrain"
        proposal = {
            "suite": suite,
            "parent": candidate,
            "cause": "no_actionable_observed_weakness",
            "change": None,
            "verify": "paired_regression.effective_config_verified",
        }
    else:
        top = cand_observed[0]
        owner = top["repair_owner"]
        top_unique_ids = list(dict.fromkeys(_extract_ref_case_ids(str(top.get("ref", "")))))
        if top["cause"] in disputed_causes:
            change, verify = None, f"resolve_attribution_conflict.{top['cause']}"
        elif owner == "evaluator_bug":
            change, verify = None, f"fix_evaluator.{top['cause']}"
        else:
            action_verify = _CAUSE_TO_ACTION.get(top["cause"])
            if action_verify is None:
                change, verify = None, f"diagnose.{top['cause']}"
            else:
                change, verify = action_verify
                if owner == "harness_template" and change["kind"] != "template":
                    change = None
                if change and change.get("kind") == "collect":
                    if disputed_causes:
                        change, verify = None, f"resolve_attribution_conflict.{top['cause']}"
                    elif int(top.get("n") or 0) < 3 or len(top_unique_ids) < 3:
                        change, verify = None, f"require_min_evidence.{top['cause']}"
                    elif attribution_missing_or_stale:
                        change, verify = None, f"require_attribution_reconcile.{top['cause']}"
                    elif not _has_verified_confirmed_model_evidence(top):
                        change, verify = None, f"require_min_evidence.{top['cause']}"
        proposal = {
            "suite": suite,
            "parent": candidate,
            "cause": top["cause"],
            "change": change,
            "verify": verify,
        }

    # Private advisory hints from negative_memory.jsonl (NEVER alters ordering, change, verify, or eligibility!)
    neg_mem_path = resolved_round.parent.parent / "negative_memory.jsonl"
    hints = get_negative_memory_hints(neg_mem_path, suite=suite, cause=proposal["cause"])
    for h in hints:
        print(
            f"[NEGATIVE_MEMORY_HINT] id={h.get('id')} outcome={h.get('outcome')} "
            f"suite={h.get('suite')} cause={h.get('cause')} ref={h.get('evidence_ref')} "
            f"hypothesis={h.get('hypothesis')}",
            file=sys.stderr,
        )

    errs = validate_schema(proposal, BLUE_TO_RED["next_round_proposal.json"], "next_round_proposal.json")
    if errs:
        raise ValueError(f"Generated invalid next_round_proposal.json: {errs}")
    _check_no_symlink_chain(prop_path)
    _check_no_symlink_chain(attr_path)

    # Finalize consistent attribution_summary.json BEFORE sealing next_round_proposal.json on first commit,
    # so a valid `collect` round seals with blocks_data_gen=False & is_primary_proposal=True and subsequent
    # reconcile_attribution() is 100% idempotent!
    if not prop_path.is_file():
        final_attr = _compute_attribution_doc(resolved_round, proposal_override=proposal)
        tmp_attr = resolved_round / f".attribution_summary.json.{os.getpid()}.tmp"
        tmp_attr.write_text(json.dumps(final_attr, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        os.replace(tmp_attr, attr_path)

    write_json_idempotent(prop_path, proposal)

    # Validate full 4-file round contract BEFORE committing to append-only ledger
    round_errs = validate_round_dir(resolved_round)
    if round_errs:
        raise RuntimeError(f"Refusing to commit ledger: round contract validation failed: {round_errs}")

    ledger_path = resolved_round.parent.parent / "rsi_ledger.jsonl"
    _append_ledger_idempotent(
        ledger_path,
        {
            "suite": suite,
            "parent": candidate,
            "cause": proposal["cause"],
            "repair_owner": owner,
            "change": proposal["change"],
            "vs_base": delta["vs_base"]["verdict"],
            "vs_champion": delta["vs_champion"]["verdict"],
            "decision": delta["decision"],
            "verify": proposal["verify"],
        },
    )
    return proposal


def _extract_ref_case_ids(ref: str) -> list[str]:
    if "#id=" not in ref:
        return []
    raw = ref.split("#id=", 1)[1]
    return [c.strip() for c in raw.split(",") if c.strip()]


def _compute_attribution_doc(
    round_dir: Path,
    *,
    proposal_override: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Pure in-memory attribution reconciliation between manifest, weakness_report.json, and ds_inspection.json."""
    weakness_path = round_dir / "weakness_report.json"
    delta_path = round_dir / "regression_delta.json"
    proposal_path = round_dir / "next_round_proposal.json"
    insp_candidates = [
        round_dir / "inspection" / "ds_inspection.json",
        round_dir / "ds_inspection.json",
    ]
    insp_path = next((p for p in insp_candidates if p.is_file()), None)

    weakness = json.loads(weakness_path.read_text(encoding="utf-8")) if weakness_path.is_file() else {"findings": []}
    delta = json.loads(delta_path.read_text(encoding="utf-8")) if delta_path.is_file() else {}
    if proposal_override is not None:
        proposal = proposal_override
    else:
        proposal = json.loads(proposal_path.read_text(encoding="utf-8")) if proposal_path.is_file() else {}
    inspection = json.loads(insp_path.read_text(encoding="utf-8")) if insp_path else None
    active_manifest_ids = _active_manifest_case_ids(round_dir)
    delta_evidence_files = _extract_delta_evidence_files(delta)

    candidate_arm = delta.get("candidate") or (inspection or {}).get("candidate_arm") or ""

    # Collect disputed-vote / attribution-disputed items BEFORE filtering `ok=True` (SecurityAudit P0-4)!
    all_judge_by_case: dict[str, dict[str, Any]] = {}
    judge_by_case: dict[str, dict[str, Any]] = {}
    disputed_vote_items: list[dict[str, Any]] = []
    if inspection:
        for item in inspection.get("items") or []:
            if not isinstance(item, dict) or not item.get("id"):
                continue
            cid = str(item["id"])
            all_judge_by_case[cid] = item
            if item.get("disputed_vote") or item.get("attribution_disputed"):
                disputed_vote_items.append(item)
            if item.get("ok"):
                judge_by_case[cid] = item

    reconciled: list[dict[str, Any]] = []
    seen_judge_cases: set[str] = set()

    for f in weakness.get("findings") or []:
        if candidate_arm and f.get("arm") != candidate_arm:
            continue
        raw_ref = str(f.get("ref", ""))
        ref_src = raw_ref.split("#", 1)[0].strip()
        case_ids = list(dict.fromkeys(_extract_ref_case_ids(raw_ref)))
        det_owner = str(f.get("repair_owner", "model_posttrain"))
        matched_judge = [judge_by_case[cid] for cid in case_ids if cid in judge_by_case]
        for j in matched_judge:
            if not (j.get("disputed_vote") or j.get("attribution_disputed")):
                seen_judge_cases.add(str(j["id"]))

        conflicts: list[dict[str, Any]] = []
        judge_reasons: list[str] = []
        for j in matched_judge:
            if j.get("reason_zh"):
                judge_reasons.append(str(j["reason_zh"]))
            # Disputed-vote judge items must NOT fabricate deterministic-vs-judge owner conflicts (SecurityAudit P0-4)
            if j.get("disputed_vote") or j.get("attribution_disputed"):
                continue
            j_owner = str(j.get("repair_owner", "none"))
            if j_owner in ("model_posttrain", "harness_template", "evaluator_bug") and j_owner != det_owner:
                conflicts.append({
                    "case_id": str(j["id"]),
                    "deterministic_owner": det_owner,
                    "judge_owner": j_owner,
                    "judge_cause_tag": str(j.get("cause_tag", "")),
                    "judge_reason_zh": str(j.get("reason_zh", "")),
                })

        n = int(f.get("n", 0))
        eligible = int(f.get("eligible", 0))
        ids_in_manifest = (not active_manifest_ids) or all(cid in active_manifest_ids for cid in case_ids)
        src_in_delta = (not delta_evidence_files) or (ref_src in delta_evidence_files)
        evidence_valid = (
            n >= 3
            and len(case_ids) == n
            and bool(active_manifest_ids)
            and ids_in_manifest
            and src_in_delta
        )
        if conflicts:
            attr_status = "disputed"
        elif f.get("kind") == "hypothesis":
            attr_status = "hypothesis"
        elif not evidence_valid:
            attr_status = "low_evidence"
        else:
            attr_status = "confirmed"

        reconciled.append({
            "source": "deterministic+judge" if matched_judge else "deterministic",
            "arm": f.get("arm"),
            "cause": f.get("cause"),
            "repair_owner": det_owner,
            "onset_phase": f.get("onset_phase"),
            "kind": f.get("kind"),
            "n": n,
            "eligible": eligible,
            "attribution_status": attr_status,
            "is_primary_proposal": proposal.get("cause") == f.get("cause"),
            "case_ids": case_ids,
            "ref": f.get("ref"),
            "summary_zh": judge_reasons[0] if judge_reasons else "",
            "conflicts": conflicts,
        })

    # Add blind-judge-only confirmed defect clusters (disputed items already excluded by red.py)
    if inspection:
        for cl in inspection.get("candidate_defect_clusters") or []:
            cl_cases = list(dict.fromkeys(str(c) for c in (cl.get("cases") or []) if str(c).strip()))
            if cl_cases and all(c in seen_judge_cases for c in cl_cases):
                continue
            # Also guard against legacy/handcrafted inspection JSON containing disputed items (including ok=False)
            if any(
                (all_judge_by_case.get(c) or {}).get("disputed_vote")
                or (all_judge_by_case.get(c) or {}).get("attribution_disputed")
                for c in cl_cases
            ):
                continue
            n = len(cl_cases) if cl_cases else int(cl.get("count", 0))
            j_owner = str(cl.get("repair_owner", "model_posttrain"))
            modality = "visual_3d" if any(
                (judge_by_case.get(c) or {}).get("modality") == "visual_3d" for c in cl_cases
            ) else "text_tool"
            elig = int(inspection.get("visual_3d_count" if modality == "visual_3d" else "text_tool_count", 0))
            cl_in_manifest = (
                modality == "visual_3d"
                or (bool(active_manifest_ids) and all(c in active_manifest_ids for c in cl_cases))
            )
            reconciled.append({
                "source": "blind_judge",
                "arm": candidate_arm,
                "cause": str(cl.get("cause_tag", "unknown")),
                "repair_owner": j_owner,
                "onset_phase": (judge_by_case.get(cl_cases[0]) or {}).get("onset_phase") if cl_cases else None,
                "kind": "observed",
                "n": n,
                "eligible": elig or int(inspection.get("total_inspected", 0)),
                "attribution_status": "confirmed" if (n >= 3 and cl_in_manifest) else "low_evidence",
                "is_primary_proposal": False,
                "case_ids": cl_cases,
                "ref": f"ds_inspection.json#id={','.join(cl_cases)}",
                "summary_zh": str(cl.get("sample_reason_zh", "")),
                "conflicts": [],
            })

        # Surface ALL disputed-vote / attribution-disputed judge items (including ok=False failed revotes!)
        if disputed_vote_items:
            dv_cases = list(dict.fromkeys(str(it["id"]) for it in disputed_vote_items))
            reconciled.append({
                "source": "blind_judge",
                "arm": candidate_arm,
                "cause": "disputed_judge_vote",
                "repair_owner": "model_posttrain",
                "onset_phase": None,
                "kind": "observed",
                "n": len(dv_cases),
                "eligible": int(inspection.get("total_inspected", len(dv_cases))),
                "attribution_status": "disputed",
                "is_primary_proposal": False,
                "case_ids": dv_cases,
                "ref": f"ds_inspection.json#id={','.join(dv_cases)}",
                "summary_zh": "多票盲审出现平票、归属分裂或补票未决，需人工复核后方可采信。",
                "conflicts": [],
            })

    disputed_count = sum(1 for r in reconciled if r["attribution_status"] == "disputed")
    primary_items = [r for r in reconciled if r["is_primary_proposal"]]
    primary_owner = primary_items[0]["repair_owner"] if primary_items else None
    primary_status = primary_items[0]["attribution_status"] if primary_items else None
    blocks_data_gen = (
        disputed_count > 0
        or primary_owner in ("evaluator_bug", "harness_template")
        or (primary_status is not None and primary_status != "confirmed")
        or proposal.get("change") is None
    )
    block_reasons: list[str] = []
    if primary_owner in ("evaluator_bug", "harness_template"):
        block_reasons.append(f"primary_owner_is_{primary_owner}")
    if primary_status in ("low_evidence", "hypothesis"):
        block_reasons.append(f"primary_status_is_{primary_status}")
    if disputed_count > 0:
        block_reasons.append(f"disputed_attribution_count={disputed_count}")
    if proposal.get("change") is None:
        block_reasons.append("proposal_change_is_null")

    return {
        "v": 1,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "suite": delta.get("suite") or weakness.get("suite") or round_dir.name,
        "candidate": candidate_arm,
        "sources": {
            "weakness_report": weakness_path.name if weakness_path.is_file() else None,
            "ds_inspection": str(insp_path.relative_to(round_dir)) if insp_path else None,
        },
        "disputed_count": disputed_count,
        "blocks_data_gen": blocks_data_gen,
        "block_reasons": block_reasons,
        "items": reconciled,
    }


def reconcile_attribution(
    round_dir: Path,
    *,
    allowed_roots_override: set[Path] | None = None,
) -> dict[str, Any]:
    """Reconcile deterministic weakness_report.json and DeepSeek ds_inspection.json into a versioned sidecar.

    Enforces canonical rsi/rounds boundary and committed-round protection (idempotent read only when sealed).
    """
    resolved_round = _validate_canonical_round_dir(
        round_dir,
        allowed_roots_override=allowed_roots_override,
    )
    out_path = resolved_round / "attribution_summary.json"
    _check_no_symlink_chain(out_path)
    out_doc = _compute_attribution_doc(resolved_round)

    # Committed-round protection (SecurityAudit P0-3): refuse mutating or creating attribution_summary.json once sealed!
    if (resolved_round / "next_round_proposal.json").is_file():
        if not out_path.is_file():
            raise RuntimeError(
                f"Refusing to create attribution_summary.json inside already-committed round: {resolved_round}"
            )
        existing = json.loads(out_path.read_text(encoding="utf-8"))
        existing_biz = {k: v for k, v in existing.items() if k != "generated_at"}
        computed_biz = {k: v for k, v in out_doc.items() if k != "generated_at"}
        if existing_biz == computed_biz:
            return existing
        raise RuntimeError(
            f"Refusing to overwrite attribution_summary.json inside committed round: {resolved_round}"
        )

    tmp = resolved_round / f".attribution_summary.json.{os.getpid()}.tmp"
    tmp.write_text(json.dumps(out_doc, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, out_path)
    return out_doc


def main() -> int:
    ap = argparse.ArgumentParser(description="Blue Team RSI CLI (select-ckpt, paired replay, propose, record-negative).")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_sel = sub.add_parser("select-ckpt", help="Select best_val & final from native tfevents ∩ complete safetensors.")
    p_sel.add_argument("--tb-dir", type=Path, required=True)
    p_sel.add_argument("--ckpt-root", type=Path, required=True)
    p_sel.add_argument("--out", type=Path, default=None)

    p_rep = sub.add_parser("replay", help="Compute paired A/B regression_delta.json from 1+ probe JSONs per arm.")
    p_rep.add_argument("--round", type=Path, required=True)
    p_rep.add_argument("--base", type=Path, nargs="+", required=True)
    p_rep.add_argument("--candidate", type=Path, nargs="+", required=True)
    p_rep.add_argument("--champion", type=Path, nargs="+", default=None)
    p_rep.add_argument("--cases-jsonl", type=Path, default=None, help="Optional raw cases JSONL for tool-list adherence.")
    p_rep.add_argument("--effective-config-verified", action="store_true")

    p_prop = sub.add_parser("propose", help="Generate single-primary-change next_round_proposal.json.")
    p_prop.add_argument("--round", type=Path, required=True)

    p_rec = sub.add_parser("reconcile", help="Reconcile deterministic findings vs blind judge into attribution_summary.json.")
    p_rec.add_argument("--round", type=Path, required=True)

    p_neg = sub.add_parser("record-negative", help="Append a ruled-out hypothesis or negative result to negative_memory.jsonl.")
    p_neg.add_argument("--id", required=True, help="Stable unique record ID.")
    p_neg.add_argument("--suite", required=True)
    p_neg.add_argument("--cause", required=True)
    p_neg.add_argument("--hypothesis", required=True)
    p_neg.add_argument("--outcome", choices=sorted(NEGATIVE_MEMORY_OUTCOMES), required=True)
    p_neg.add_argument("--evidence-ref", required=True, help="Round-relative evidence reference.")
    p_neg.add_argument("--reason", required=True)

    args = ap.parse_args()
    if args.cmd == "select-ckpt":
        if args.out is not None:
            _validate_select_ckpt_out_path(args.out)
        res = select_checkpoints(args.tb_dir, args.ckpt_root)
        if args.out is not None:
            args.out.parent.mkdir(parents=True, exist_ok=True)
            tmp_sel = args.out.parent / f".{args.out.name}.{os.getpid()}.tmp"
            tmp_sel.write_text(json.dumps(res, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            os.replace(tmp_sel, args.out)
        print(json.dumps(res, ensure_ascii=False, indent=2))
        return 0

    if args.cmd == "replay":
        delta = replay_round(
            round_dir=args.round,
            base_paths=args.base,
            candidate_paths=args.candidate,
            champion_paths=args.champion,
            effective_config_verified=args.effective_config_verified,
            cases_jsonl=args.cases_jsonl,
        )
        print(
            f"BLUE_REPLAY_OK suite={delta['suite']} candidate={delta['candidate']} "
            f"vs_base={delta['vs_base']['verdict']} vs_champion={delta['vs_champion']['verdict']} "
            f"decision={delta['decision']}"
        )
        return 0

    if args.cmd == "propose":
        proposal = propose_next_round(args.round)
        change_kind = proposal["change"]["kind"] if proposal["change"] else None
        print(
            f"BLUE_PROPOSE_OK suite={proposal['suite']} parent={proposal['parent']} "
            f"cause={proposal['cause']} change={change_kind}"
        )
        return 0

    if args.cmd == "reconcile":
        rec = reconcile_attribution(args.round)
        print(
            f"BLUE_RECONCILE_OK suite={rec['suite']} items={len(rec['items'])} "
            f"disputed={rec['disputed_count']} blocks_data_gen={rec['blocks_data_gen']}"
        )
        return 0

    if args.cmd == "record-negative":
        rec = record_negative_memory(
            rec_id=args.id,
            suite=args.suite,
            cause=args.cause,
            hypothesis=args.hypothesis,
            outcome=args.outcome,
            evidence_ref=args.evidence_ref,
            reason=args.reason,
        )
        print(
            f"BLUE_NEGATIVE_MEMORY_OK id={rec['id']} suite={rec['suite']} "
            f"cause={rec['cause']} outcome={rec['outcome']}"
        )
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
