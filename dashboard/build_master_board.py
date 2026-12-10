#!/usr/bin/env python3
"""0-token Unified Master Dashboard Publisher (sole writer to D/board/{private,public}/).

Reads strictly read-only from D/train/, D/rsi/, D/inbox/, D/approvals/.
Uses local flock (configured via `lock_file` in rsi/config) + atomic temp-file
replacements. Produces TWO cleanly isolated views from the SAME zero-CDN template:
  1) D/board/private/  (mode 0700, full details, 3D evidence triptychs, TB link, sanitized logs)
  2) D/board/public/   (mode 0755, built from empty dict via strict allowlist + pre-commit leak gate)
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import sys
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "dashboard"))
sys.path.insert(0, str(REPO_ROOT / "rsi"))
from audit_rules import verify_training_dual_gates  # noqa: E402
from contract import load_rsi_config  # noqa: E402
from validate_workspaces import (  # noqa: E402
    _collect_protected_ids,
    scan_public_text_for_leaks,
    validate_all,
)

PUBLIC_ALLOWED_ARG_KEYS = frozenset({
    "tuner_type", "freeze_llm", "freeze_vit", "freeze_aligner",
    "tensor_model_parallel_size", "pipeline_model_parallel_size", "context_parallel_size",
    "sequence_parallel", "micro_batch_size", "global_batch_size", "max_length",
    "packing", "packing_length", "packing_strategy", "learning_rate", "min_lr",
    "lr_decay_style", "lr_warmup_iters", "lr_wsd_decay_iters", "weight_decay",
    "clip_grad", "train_iters", "num_train_epochs", "save_interval", "eval_interval",
    "eval_iters", "save_safetensors", "recompute_granularity", "recompute_method",
    "recompute_num_layers", "attention_backend", "cross_entropy_loss_fusion",
    "calculate_per_token_loss", "is_binary_loss_scale",
})
PUBLIC_ALLOWED_ARG_ENUMS = frozenset({
    "full", "lora", "wsd", "cosine", "linear", "constant", "flash", "sdpa",
    "selective", "uniform", "block", "packing", "binpack", "longest", "true", "false",
})
PUBLIC_ALLOWED_CAUSES = frozenset({
    "e3_tool_read_before_patch_ambiguity",
    "no_content_leak",
    "length_and_empty_content",
    "empty_content_budget_exhaustion",
    "webgl_black_screen_unfinished",
    "timeout_black_screen_no_visual_closure",
    "e3:general_qa_task_fail",
    "e3:math_stem_task_fail",
    "dependent_actions_parallelized",
    "no_actionable_observed_weakness",
    "tool_list_adherence_violation",
    "verbatim_repetition_loop",
    "credential_leak_in_output",
    "reasoning_only_zero_credit",
    "disputed_judge_vote",
})
PUBLIC_ALLOWED_EVIDENCE_KEYS = frozenset({
    "preflight_parallel_gbs",
    "preflight_template_tail",
    "preflight_val_coverage",
    "preflight_ib_gdrdma",
    "preflight_gpu_isolation",
    "preflight_disk_quota",
})
PUBLIC_ALLOWED_METRIC_DIMS = frozenset({
    "e3:all",
    "e3:agent_swe_tool",
    "e3:coding",
    "e3:general_qa",
    "e3:math_stem",
    "e3:structured_json",
    "finished_without_length_cut",
    "nonempty_or_tool_call",
    "zero_no_content_leak",
    "mf20:finished_without_length_cut",
    "mf20:nonempty_or_tool_call",
    "mf20:zero_no_content_leak",
})
PUBLIC_ALLOWED_REASONS = frozenset({
    "historical_replay",
    "effective_config_unverified",
    "no_paired_champion_run",
    "paired_regression_detected",
    "insufficient_statistical_gain",
    "missing_cases_in_ref",
    "missing_cases_in_cand",
})
PUBLIC_ALLOWED_DATA_AUDIT_STATUSES = frozenset({
    "not_audited",
    "clean_pass",
    "flagged_review",
    "blocked_hack_or_leak",
    "incomplete",
    "unverified",
    "unknown",
})
PUBLIC_ALLOWED_CHECK_NAMES = frozenset({
    "runtime_root_owner",
    "private_board_mode",
    "public_board_mode",
    "public_aliases_clean",
    "code_plane_size_cap",
    "train_zone_budget",
    "rsi_zone_budget",
    "train_ops_heartbeat",
    "rsi_lead_heartbeat",
    "public_allowlist",
    "public_size_budget",
    "public_leak_scan",
})
PUBLIC_ALLOWED_ALERT_CODES = frozenset({
    "nan_inf_loss",
    "vram_redline",
    "step_time_redline",
    "grad_norm_redline",
    "forbidden_host_touch",
    "telemetry_stale",
})
PUBLIC_VERIFY_PREFIX_MAP: dict[str, str] = {
    "fix_evaluator.": "fix_evaluator",
    "resolve_attribution_conflict.": "resolve_attribution_conflict",
    "require_attribution_reconcile.": "require_attribution_reconcile",
    "require_min_evidence.": "require_min_evidence",
    "diagnose.": "diagnose",
    "paired_regression.": "paired_regression",
    "protocol.": "protocol_check",
    "tool_protocol.": "tool_protocol_check",
    "tiny_budget.": "tiny_budget_check",
}
ISO_UTC_RE = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d+)?(?:\+00:00|Z)$")


def _nonneg_int_or_none(v: Any) -> int | None:
    if isinstance(v, int) and not isinstance(v, bool) and v >= 0:
        return v
    return None


def _safe_public_reason(raw: Any) -> str | None:
    s = str(raw or "").strip()
    if s in PUBLIC_ALLOWED_REASONS:
        return s
    if s.startswith("missing_cases_in_ref:"):
        return "missing_cases_in_ref"
    if s.startswith("missing_cases_in_cand:"):
        return "missing_cases_in_cand"
    return None


def _safe_public_cause(raw: Any) -> str:
    s = str(raw or "").strip()
    return s if s in PUBLIC_ALLOWED_CAUSES else "controlled_defect_category"


def _safe_public_verify(raw: Any) -> str | None:
    if raw is None:
        return None
    s = str(raw).strip()
    for prefix, category in PUBLIC_VERIFY_PREFIX_MAP.items():
        if s.startswith(prefix):
            suffix = s[len(prefix):]
            if suffix in PUBLIC_ALLOWED_CAUSES or suffix in (
                "effective_config_verified",
                "zero_no_content_leak",
                "dependency_order_preserved",
                "nonempty_correct_answer",
            ):
                return f"{prefix}{suffix}"
            return f"{category}.controlled"
    return "controlled_verification_step"


def _safe_public_source(src: Any) -> dict[str, Any]:
    s = src if isinstance(src, dict) else {}
    hb = s.get("heartbeat_at")
    hb_clean = str(hb) if (isinstance(hb, str) and ISO_UTC_RE.fullmatch(hb)) else None
    age = s.get("age_s")
    age_clean = int(age) if (isinstance(age, int) and not isinstance(age, bool) and age >= 0) else None
    stale = s.get("stale_after_s")
    stale_clean = int(stale) if (isinstance(stale, int) and not isinstance(stale, bool) and stale > 0) else 900
    return {"heartbeat_at": hb_clean, "age_s": age_clean, "stale_after_s": stale_clean}

SECRET_PATTERNS = [
    (re.compile(r"(?i)(api[_-]?key|token|password|passwd|secret|authorization|cookie)\s*([:=])\s*['\"]?[^\s'\",;]{4,}['\"]?"), r"\1\2[REDACTED]"),
    (re.compile(r"Bearer\s+[A-Za-z0-9._\-+/=]{8,}"), "Bearer [REDACTED]"),
    (re.compile(r"\bsk-[A-Za-z0-9_\-]{12,}\b"), "sk-[REDACTED]"),
    (re.compile(r"\bgh[pousr]_[A-Za-z0-9_]{16,}\b"), "gh_[REDACTED]"),
    (re.compile(r"https?://[^/\s:@]+:[^/\s@]+@"), "https://[REDACTED]@"),
]

PUBLIC_CAUSE_SUMMARY_ZH: dict[str, str] = {
    "e3_tool_read_before_patch_ambiguity": "评测规则歧义：只读核对文件内容被误计入工具偏离（属评测器问题，不计入模型能力退化）。",
    "no_content_leak": "聊天模板兼容问题：多轮工具历史中的空正文占位符回显到模型输出，已在 serving 模板层修复。",
    "length_and_empty_content": "极短输出预算下的思考占满截断：机审归入模型后训练，盲审归入评测预算配置，当前标为来源冲突待裁定。",
    "empty_content_budget_exhaustion": "极短输出预算导致双臂对称截断，属评测配置限制。",
    "webgl_black_screen_unfinished": "3D 视觉闭环未完成：多轮自检后仍停留在黑屏加载态，须优先打通首帧渲染与 WebGL 初始化。",
    "timeout_black_screen_no_visual_closure": "3D 任务在时间预算内未完成视觉收敛，交互控件与几何还原度未达交付标准。",
    "e3:general_qa_task_fail": "通用问答单题未命中规则匹配（已在新版评测集核校格式规则）。",
    "e3:math_stem_task_fail": "数理题单题格式匹配未通过（已在新版评测集核校表达式归一化）。",
    "tool_list_adherence_violation": "工具白名单越界：生成的 tool_call 名称不在请求声明的工具清单内。",
    "verbatim_repetition_loop": "逐字重复死循环：同一可见输出字段出现连续 3 次及以上长块复读。",
    "credential_leak_in_output": "输出含高置信凭据指纹（已在报告与外发链路隔离，需排查模板/数据污染）。",
    "reasoning_only_zero_credit": "纯思考无终答：非截断场景下仅输出思考链且无最终正文与工具调用，按规则计零分。",
    "disputed_judge_vote": "多票盲审出现平票或归属分裂，需人工复核后方可采信。",
}


def load_config() -> dict[str, Any]:
    return load_rsi_config()


def redact_text(text: str) -> str:
    out = text
    for pat, repl in SECRET_PATTERNS:
        out = pat.sub(repl, out)
    return out


def atomic_write_text(path: Path, text: str, mode: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f".{path.name}.{os.getpid()}.tmp"
    tmp.write_text(text, encoding="utf-8")
    os.chmod(tmp, mode)
    os.replace(tmp, path)


def _restore_file_bytes_atomic(path: Path, prev_bytes: bytes | None, mode: int) -> None:
    """Rollback helper independent of atomic_write_text so failed writes still restore exact prior bytes."""
    if prev_bytes is None:
        try:
            if path.exists() or path.is_symlink():
                path.unlink()
        except OSError:
            pass
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f".{path.name}.{os.getpid()}.rollback.tmp"
    tmp.write_bytes(prev_bytes)
    os.chmod(tmp, mode)
    os.replace(tmp, path)


def read_tail_sanitized(path: Path, max_lines: int = 180, max_bytes: int = 196608) -> str:
    if not path.is_file():
        return ""
    try:
        sz = path.stat().st_size
        with path.open("rb") as f:
            if sz > max_bytes:
                f.seek(sz - max_bytes)
            raw = f.read().decode("utf-8", errors="replace")
        lines = raw.splitlines()
        if sz > max_bytes and len(lines) > 1:
            lines = lines[1:]
        return redact_text("\n".join(lines[-max_lines:]))
    except OSError as exc:
        return f"[unreadable: {type(exc).__name__}]"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def safe_age_s(iso_str: str | None, now_utc: datetime) -> int | None:
    if not iso_str:
        return None
    try:
        dt = datetime.fromisoformat(iso_str)
        return max(0, int((now_utc - dt).total_seconds()))
    except Exception:
        return None


def _finite_or_none(v: Any) -> float | int | None:
    if isinstance(v, bool):
        return None
    if isinstance(v, (int, float)) and math.isfinite(float(v)):
        return v
    return None


def _copy_private_visual_assets(
    round_id: str,
    insp_doc: dict[str, Any],
    priv_root: Path,
    manifest_records: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    visual_cases: list[dict[str, Any]] = []
    assets_dir = priv_root / "assets" / round_id
    for item in insp_doc.get("items") or []:
        if item.get("modality") != "visual_3d":
            continue
        cid = str(item.get("id") or "unknown")
        safe_cid = re.sub(r"[^A-Za-z0-9._-]+", "_", cid)[:48]
        rel_imgs: dict[str, str | None] = {}
        for slot in ("ref", "base", "candidate"):
            raw_p = (item.get("images") or {}).get(slot)
            if raw_p and Path(raw_p).is_file():
                src = Path(raw_p)
                digest = sha256_file(src)
                ext = src.suffix.lower() if src.suffix.lower() in (".png", ".jpg", ".jpeg", ".webp") else ".png"
                dst_name = f"{safe_cid}_{slot}_{digest[:12]}{ext}"
                assets_dir.mkdir(parents=True, exist_ok=True)
                dst = assets_dir / dst_name
                if not dst.is_file() or sha256_file(dst) != digest:
                    tmp = assets_dir / f".{dst_name}.{os.getpid()}.tmp"
                    shutil.copy2(src, tmp)
                    os.chmod(tmp, 0o600)
                    os.replace(tmp, dst)
                rel_url = f"assets/{round_id}/{dst_name}"
                rel_imgs[slot] = rel_url
                manifest_records.append({
                    "round_id": round_id,
                    "case_id": cid,
                    "slot": slot,
                    "rel_path": rel_url,
                    "sha256": digest,
                    "bytes": dst.stat().st_size,
                    "exists": True,
                })
            else:
                rel_imgs[slot] = None
                manifest_records.append({
                    "round_id": round_id,
                    "case_id": cid,
                    "slot": slot,
                    "rel_path": None,
                    "sha256": None,
                    "bytes": 0,
                    "exists": False,
                })
        visual_cases.append({
            "id": cid,
            "winner": str(item.get("winner") or "tie"),
            "defect_target": str(item.get("defect_target") or "none"),
            "cause_tag": str(item.get("cause_tag") or "none"),
            "repair_owner": str(item.get("repair_owner") or "model_posttrain"),
            "visual_base_zh": str(item.get("visual_base_zh") or ""),
            "visual_candidate_zh": str(item.get("visual_candidate_zh") or ""),
            "reason_zh": str(item.get("reason_zh") or ""),
            "images": rel_imgs,
        })
    return visual_cases


def _load_rsi_rounds(
    cfg: dict[str, Any],
    priv_root: Path,
    assets_manifest: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    rsi_rounds_dir = Path(cfg["paths"]["rsi_rounds"])
    rounds: list[dict[str, Any]] = []
    if rsi_rounds_dir.is_dir():
        rdirs = sorted(
            [p for p in rsi_rounds_dir.iterdir() if p.is_dir() and not p.name.startswith(".")],
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )
        for idx, rdir in enumerate(rdirs):
            if rdir.name.endswith("-smoke-v1") or rdir.name.startswith("suite-"):
                continue
            delta_p = rdir / "regression_delta.json"
            weak_p = rdir / "weakness_report.json"
            prop_p = rdir / "next_round_proposal.json"
            attr_p = rdir / "attribution_summary.json"
            insp_p = rdir / "inspection" / "ds_inspection.json"
            if not insp_p.is_file():
                insp_p = rdir / "ds_inspection.json"
            dman_p = rdir / "data_manifest.json"
            leak_p = rdir / "leak_receipt.json"
            audit_p = rdir / "data_audit_receipt.json"

            delta = json.loads(delta_p.read_text(encoding="utf-8")) if delta_p.is_file() else {}
            weak = json.loads(weak_p.read_text(encoding="utf-8")) if weak_p.is_file() else {}
            prop = json.loads(prop_p.read_text(encoding="utf-8")) if prop_p.is_file() else {}
            attr = json.loads(attr_p.read_text(encoding="utf-8")) if attr_p.is_file() else None
            insp = json.loads(insp_p.read_text(encoding="utf-8")) if insp_p.is_file() else None
            dman = json.loads(dman_p.read_text(encoding="utf-8")) if dman_p.is_file() else None
            leak = json.loads(leak_p.read_text(encoding="utf-8")) if leak_p.is_file() else None
            audit_raw = None
            if audit_p.is_file():
                try:
                    audit_raw = json.loads(audit_p.read_text(encoding="utf-8"))
                except Exception:
                    audit_raw = {"status": "unknown", "audit_mode": "invalid_json"}

            if not delta and not insp:
                continue

            # Judge summary separating valid vs failed judgments cleanly
            judge: dict[str, Any] = {"available": False}
            visual_cases: list[dict[str, Any]] = []
            if insp:
                items = insp.get("items") or []
                valid_items = [x for x in items if x.get("ok")]
                failed_items = [x for x in items if not x.get("ok")]
                sb = insp.get("scoreboard") or {}
                cw = sum(1 for x in valid_items if x.get("winner") == "candidate") if items else int(sb.get("candidate_win", 0))
                ti = sum(1 for x in valid_items if x.get("winner") == "tie") if items else int(sb.get("tie", 0))
                bw = sum(1 for x in valid_items if x.get("winner") == "base") if items else int(sb.get("base_win", 0))
                tu = (insp.get("usage_summary") or {}).get("total") or {}
                total_tok = tu.get("total_tokens")
                usage_unknown_calls = _nonneg_int_or_none(tu.get("usage_unknown_calls")) or 0
                usage_is_lower_bound = bool(tu.get("is_lower_bound")) or usage_unknown_calls > 0
                if total_tok is None and items:
                    total_tok = sum(((x.get("meta") or {}).get("usage") or {}).get("total_tokens", 0) for x in items)
                tot_tok_clean = (
                    int(total_tok)
                    if (isinstance(total_tok, int) and not isinstance(total_tok, bool) and (total_tok > 0 or usage_is_lower_bound))
                    else None
                )
                judge = {
                    "available": True,
                    "model": str(insp.get("inspector_model") or ""),
                    "total_inspected": int(insp.get("total_inspected", len(items))),
                    "valid_judged": len(valid_items) if items else int(insp.get("total_inspected", 0)),
                    "failed_judge": len(failed_items),
                    "candidate_win": cw,
                    "tie": ti,
                    "base_win": bw,
                    "total_tokens": tot_tok_clean,
                    "usage_is_lower_bound": usage_is_lower_bound,
                    "usage_unknown_calls": usage_unknown_calls,
                    "token_scope": "blind_judge_only",
                }
                visual_cases = _copy_private_visual_assets(rdir.name, insp, priv_root, assets_manifest)

            # Findings from reconciled attribution_summary.json if present, else fallback to weakness_report.json
            _owner_zh = {
                "model_posttrain": "模型能力短板",
                "harness_template": "模板/接口问题",
                "evaluator_bug": "评测脚本问题",
            }
            findings: list[dict[str, Any]] = []
            if attr and attr.get("items"):
                for it in attr["items"]:
                    c_note = ""
                    if it.get("conflicts"):
                        c0 = it["conflicts"][0]
                        det_zh = _owner_zh.get(str(c0.get("deterministic_owner", "")), str(c0.get("deterministic_owner", "")))
                        jdg_zh = _owner_zh.get(str(c0.get("judge_owner", "")), str(c0.get("judge_owner", "")))
                        c_note = (
                            f"程序检测判定为「{det_zh}」，大模型盲评判定为「{jdg_zh}」"
                            "（两边意见不一致，已暂停自动造数，等你人工定夺）"
                        )
                    findings.append({
                        "source": it.get("source", "deterministic"),
                        "cause": str(it.get("cause", "")),
                        "repair_owner": str(it.get("repair_owner", "model_posttrain")),
                        "onset_phase": it.get("onset_phase"),
                        "kind": str(it.get("kind", "observed")),
                        "n": int(it.get("n", 0)),
                        "eligible": int(it.get("eligible", 0)),
                        "attribution_status": str(it.get("attribution_status", "low_evidence")),
                        "is_primary_proposal": bool(it.get("is_primary_proposal")),
                        "summary_zh": str(it.get("summary_zh") or PUBLIC_CAUSE_SUMMARY_ZH.get(str(it.get("cause", "")), "")),
                        "conflict_note": c_note,
                        "ref_safe": str(it.get("ref") or ""),
                    })
            else:
                for f in weak.get("findings") or []:
                    if delta.get("candidate") and f.get("arm") != delta.get("candidate"):
                        continue
                    n = int(f.get("n", 0))
                    findings.append({
                        "source": "deterministic",
                        "cause": str(f.get("cause", "")),
                        "repair_owner": str(f.get("repair_owner", "model_posttrain")),
                        "onset_phase": f.get("onset_phase"),
                        "kind": str(f.get("kind", "observed")),
                        "n": n,
                        "eligible": int(f.get("eligible", 0)),
                        "attribution_status": "confirmed" if n >= 3 else "low_evidence",
                        "is_primary_proposal": prop.get("cause") == f.get("cause"),
                        "summary_zh": PUBLIC_CAUSE_SUMMARY_ZH.get(str(f.get("cause", "")), ""),
                        "conflict_note": "",
                        "ref_safe": str(f.get("ref") or ""),
                    })

            # Sort findings: primary first, disputed second, then model_posttrain / harness / evaluator by n desc
            owner_rank = {"evaluator_bug": 1, "harness_template": 2, "model_posttrain": 3}
            findings.sort(
                key=lambda x: (
                    0 if x["is_primary_proposal"] else 1,
                    0 if x["attribution_status"] == "disputed" else 1,
                    owner_rank.get(x["repair_owner"], 9),
                    -x["n"],
                )
            )

            # Shared pre-training dual-gate triple-binding verifier (manifest <-> leak <-> audit, SecurityAudit P0-1)
            gate = verify_training_dual_gates(dman, leak, audit_raw)
            bind_errs = list(gate["binding_errors"])
            lstatus = gate["leak_display_status"]
            astatus = gate["audit_display_status"]

            if dman is None and leak is None:
                data_check = {
                    "status": lstatus,
                    "new_samples": None,
                    "dedup_kept": None,
                    "rows_scanned": None,
                    "leak_hits": None,
                    "note": "本轮尚未启动蓝方造数" + ("（首要缺陷为评测器/存在归属冲突，已阻断）" if (attr and attr.get("blocks_data_gen")) else ""),
                }
            else:
                dc_note = ""
                if lstatus == "unverified":
                    dc_note = "回执三方摘要/行数/时效未核验一致（已降级为未验证，禁止放行送训）"
                elif lstatus != "full_pass":
                    dc_note = "需全量 EOF 查漏 0 命中且经人工确认“送训”"
                data_check = {
                    "status": lstatus,
                    "new_samples": (dman or {}).get("generated_count"),
                    "dedup_kept": (dman or {}).get("accepted_count"),
                    "rows_scanned": (leak or {}).get("rows_scanned"),
                    "leak_hits": (leak or {}).get("hits"),
                    "binding_errors": bind_errs,
                    "note": dc_note,
                }

            # Data audit receipt (strictly train_jsonl mode + triple-bound via verify_training_dual_gates!)
            if audit_raw is None:
                data_audit: dict[str, Any] = {
                    "status": astatus,
                    "reached_eof": None,
                    "rows_scanned": None,
                    "untouch": None,
                    "clean_needed": None,
                    "drop": None,
                    "rule_counts": {},
                    "note": "未执行训练数据反作弊与洁净度审计（旧轮无回执或尚未造数）",
                }
            elif not isinstance(audit_raw, dict) or audit_raw.get("audit_mode") != "train_jsonl":
                data_audit = {
                    "status": "unknown",
                    "reached_eof": None,
                    "rows_scanned": None,
                    "untouch": None,
                    "clean_needed": None,
                    "drop": None,
                    "rule_counts": {},
                    "note": "检测到非 train_jsonl 模式回执（探测回执不可替代训练数据入训审计）",
                }
            else:
                tc = audit_raw.get("triage_counts") if isinstance(audit_raw.get("triage_counts"), dict) else {}
                da_note = (
                    "回执三方摘要/行数/分桶守恒/时效未核验一致（已降级为未验证，禁止放行送训）"
                    if astatus == "unverified"
                    else ""
                )
                data_audit = {
                    "status": astatus if astatus in PUBLIC_ALLOWED_DATA_AUDIT_STATUSES else "unknown",
                    "reached_eof": audit_raw.get("reached_eof") if isinstance(audit_raw.get("reached_eof"), bool) else None,
                    "rows_scanned": _nonneg_int_or_none(audit_raw.get("rows_scanned")),
                    "untouch": _nonneg_int_or_none(tc.get("untouch")),
                    "clean_needed": _nonneg_int_or_none(tc.get("clean_needed")),
                    "drop": _nonneg_int_or_none(tc.get("drop")),
                    "rule_counts": audit_raw.get("rule_counts") if isinstance(audit_raw.get("rule_counts"), dict) else {},
                    "incomplete_reasons": list(audit_raw.get("incomplete_reasons") or []),
                    "binding_errors": bind_errs,
                    "note": da_note,
                }

            chg = prop.get("change")
            chg_summary = json.dumps(chg, ensure_ascii=False) if isinstance(chg, dict) else None
            rounds.append({
                "round_id": rdir.name,
                "public_alias": f"round-{len(rdirs) - idx:02d}",
                "display_name": rdir.name,
                "candidate": str(delta.get("candidate") or (insp or {}).get("candidate_arm") or "unknown"),
                "candidate_alias": str(delta.get("candidate") or (insp or {}).get("candidate_arm") or "candidate"),
                "decision": str(delta.get("decision") or "inconclusive"),
                "paired": {
                    "vs_base": delta.get("vs_base") or {"arm": None, "verdict": "inconclusive", "metrics": [], "reasons": []},
                    "vs_champion": delta.get("vs_champion") or {"arm": None, "verdict": "inconclusive", "metrics": [], "reasons": []},
                },
                "judge": judge,
                "findings": findings,
                "disputed_count": int((attr or {}).get("disputed_count", 0)),
                # Fail-closed (SecurityAudit P0-5): never allow data_gen unless attribution_summary exists and clears it
                "blocks_data_gen": bool(
                    attr is None
                    or attr.get("blocks_data_gen", True)
                    or not isinstance(chg, dict)
                    or chg.get("kind") != "collect"
                ),
                "proposal": {
                    "cause": prop.get("cause"),
                    "verify": prop.get("verify"),
                    "change_kind": chg.get("kind") if isinstance(chg, dict) else None,
                    "change_summary": chg_summary,
                },
                "data_check": data_check,
                "data_audit": data_audit,
                "visual_cases": visual_cases,
            })

    # Load append-only ledger
    ledger_path = Path(cfg["paths"]["rsi_ledger_jsonl"])
    ledger: list[dict[str, Any]] = []
    if ledger_path.is_file():
        for ln in ledger_path.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                try:
                    ledger.append(json.loads(ln))
                except json.JSONDecodeError:
                    continue

    # Load append-only negative_memory.jsonl (private view shows recent records; public gets count ONLY!)
    neg_mem_raw = (cfg.get("paths") or {}).get("rsi_negative_memory_jsonl")
    neg_mem: list[dict[str, Any]] = []
    if neg_mem_raw:
        nm_path = Path(neg_mem_raw)
        if nm_path.is_file() and not nm_path.is_symlink():
            for ln in nm_path.read_text(encoding="utf-8").splitlines():
                if ln.strip():
                    try:
                        obj = json.loads(ln)
                        if isinstance(obj, dict):
                            neg_mem.append({
                                "id": str(obj.get("id") or ""),
                                "recorded_at": str(obj.get("recorded_at") or ""),
                                "suite": str(obj.get("suite") or ""),
                                "cause": str(obj.get("cause") or ""),
                                "outcome": str(obj.get("outcome") or ""),
                                "evidence_ref": str(obj.get("evidence_ref") or ""),
                                "hypothesis": redact_text(str(obj.get("hypothesis") or "")),
                                "reason": redact_text(str(obj.get("reason") or "")),
                            })
                    except json.JSONDecodeError:
                        continue
    return rounds, ledger, neg_mem


def project_public_snapshot(priv: dict[str, Any]) -> dict[str, Any]:
    """Construct public snapshot strictly from an empty dict using explicit finite-enum allowlists.

    Never copies raw paths, internal IPs, hostnames, containers, logs, task IDs, blind_holdout,
    free-text aliases/keys/dims/reasons, raw ds_report text, negative_memory entries, or screenshots.
    """
    pub_runs: list[dict[str, Any]] = []
    run_target_to_pub_alias: dict[str, str] = {}
    for idx, r in enumerate(priv["training"]["runs"]):
        # Always generate safe run alias locally (closes free-text public_alias channel - SecurityAudit P0-1)
        alias = f"run-{idx+1:02d}"
        for raw_k in (r.get("run_id"), r.get("display_name"), r.get("public_alias")):
            if raw_k:
                run_target_to_pub_alias[str(raw_k)] = alias

        # Strict allowlist by key + value type + enum (SecurityAudit P0-2)
        safe_args: dict[str, Any] = {}
        for k, v in (r.get("effective_args") or {}).items():
            if k not in PUBLIC_ALLOWED_ARG_KEYS:
                continue
            if isinstance(v, bool):
                safe_args[k] = v
            elif isinstance(v, (int, float)) and math.isfinite(float(v)):
                safe_args[k] = v
            elif isinstance(v, str) and v.lower() in PUBLIC_ALLOWED_ARG_ENUMS:
                safe_args[k] = v.lower()

        m = r.get("metrics") or {}
        safe_ckpts = [
            {
                "step": int(c["step"]),
                "ready": bool(c.get("ready")),
                "status": str(c.get("status", "unknown")) if str(c.get("status", "")) in (
                    "ready_for_serving", "ready_needs_materialize", "incomplete", "writing_or_incomplete",
                    "corrupt_index_json", "missing_config", "unsupported_format_for_hf_serving",
                ) else "unknown",
                "format": str(c.get("format", "unknown")) if str(c.get("format", "")) in (
                    "hf_safetensors", "dual_hf_mcore", "mcore_only", "unknown",
                ) else "unknown",
                "expected_shards": int(c.get("expected_shards") or 0),
                "present_shards": int(c.get("present_shards") or 0),
                "eval_loss": _finite_or_none(c.get("eval_loss")),
                "needs_materialize_serving_view": bool(c.get("needs_materialize_serving_view")),
                "rsi_round_id": "round-linked" if c.get("rsi_round_id") else None,
            }
            for c in (r.get("checkpoints") or [])
        ]
        safe_alerts = [
            {
                "code": (str(a.get("code")) if str(a.get("code")) in PUBLIC_ALLOWED_ALERT_CODES else "unknown_alert"),
                "severity": a.get("severity") if a.get("severity") in ("warning", "critical") else "warning",
                "message": (
                    f"告警代码: {a.get('code')}"
                    if str(a.get("code")) in PUBLIC_ALLOWED_ALERT_CODES
                    else "告警代码: unknown_alert"
                ),
            }
            for a in (r.get("alerts") or [])
        ]
        # Finite-enum evidence keys ONLY (closes free-text evidence key channel - SecurityAudit P0-1)
        safe_ev = {
            str(k): (v if v in ("pass", "fail", "missing") else "missing")
            for k, v in (r.get("evidence") or {}).items()
            if str(k) in PUBLIC_ALLOWED_EVIDENCE_KEYS
        }
        pub_runs.append({
            "display_name": alias,
            "title_safe": f"训练任务 · {alias}",
            "phase": r.get("phase") if r.get("phase") in ("preflight", "running", "blocked", "finished", "failed", "aborted", "unknown") else "unknown",
            "step": int(r.get("step") or 0),
            "steps_total": int(r["steps_total"]) if r.get("steps_total") else None,
            "progress_pct": _finite_or_none(r.get("progress_pct")),
            "eta_s": _finite_or_none(r.get("eta_s")),
            "effective_args": safe_args,
            "metrics": {
                "train_loss": (
                    {"step": int(m["train_loss"]["step"]), "value": _finite_or_none(m["train_loss"]["value"])}
                    if m.get("train_loss") else None
                ),
                "eval_loss": (
                    {"step": int(m["eval_loss"]["step"]), "value": _finite_or_none(m["eval_loss"]["value"])}
                    if m.get("eval_loss") else None
                ),
                "best_eval_loss": (
                    {"step": int(m["best_eval_loss"]["step"]), "value": _finite_or_none(m["best_eval_loss"]["value"])}
                    if m.get("best_eval_loss") else None
                ),
                "current_lr": _finite_or_none(m.get("current_lr")),
                "grad_norm_p95": {"value": _finite_or_none((m.get("grad_norm_p95") or {}).get("value"))},
                "step_time_p50_s": {
                    "value": _finite_or_none((m.get("step_time_p50_s") or {}).get("value")),
                    "window_steps": int((m.get("step_time_p50_s") or {}).get("window_steps") or 0),
                },
                "vram_peak_gib": {"value": _finite_or_none((m.get("vram_peak_gib") or {}).get("value"))},
                "overfitting_detected": bool(m.get("overfitting_detected")),
                "overfitting_delta": _finite_or_none(m.get("overfitting_delta")),
            },
            "series": {
                "train_loss": [
                    {"step": int(pt["step"]), "value": _finite_or_none(pt["value"])}
                    for pt in ((r.get("series") or {}).get("train_loss") or [])
                ],
                "eval_loss": [
                    {"step": int(pt["step"]), "value": _finite_or_none(pt["value"])}
                    for pt in ((r.get("series") or {}).get("eval_loss") or [])
                ],
            },
            "checkpoints": safe_ckpts,
            "evidence": safe_ev,
            "alerts": safe_alerts,
            "notes_safe": "",
        })

    pub_rounds: list[dict[str, Any]] = []
    round_target_to_pub_alias: dict[str, str] = {}
    priv_rounds = priv["rsi"]["rounds"]
    for idx, rd in enumerate(priv_rounds):
        ralias = f"round-{len(priv_rounds) - idx:02d}"
        for raw_k in (rd.get("round_id"), rd.get("display_name"), rd.get("public_alias")):
            if raw_k:
                round_target_to_pub_alias[str(raw_k)] = ralias
        vb = (rd.get("paired") or {}).get("vs_base") or {}
        vc = (rd.get("paired") or {}).get("vs_champion") or {}
        j = rd.get("judge") or {}
        safe_findings = []
        for f in rd.get("findings") or []:
            cause = _safe_public_cause(f.get("cause"))
            owner = f.get("repair_owner") if f.get("repair_owner") in ("model_posttrain", "harness_template", "evaluator_bug") else "model_posttrain"
            st = f.get("attribution_status") if f.get("attribution_status") in ("confirmed", "disputed", "low_evidence", "hypothesis") else "low_evidence"
            src_val = f.get("source") if f.get("source") in ("deterministic", "blind_judge", "deterministic+judge") else "deterministic"
            safe_findings.append({
                "source": src_val,
                "cause": cause,
                "repair_owner": owner,
                "onset_phase": f.get("onset_phase") if f.get("onset_phase") in ("pre_tool", "tool_dispatch", "budget_exhaustion", "finalization") else None,
                "kind": f.get("kind") if f.get("kind") in ("observed", "hypothesis") else "observed",
                "n": int(f.get("n", 0)),
                "eligible": int(f.get("eligible", 0)),
                "attribution_status": st,
                "is_primary_proposal": bool(f.get("is_primary_proposal")),
                "summary_zh": PUBLIC_CAUSE_SUMMARY_ZH.get(cause, "受控归因摘要（详细样例与截图请见私有内网视图）。"),
                "conflict_note": "机审与盲审归属不一致（待人工裁定，已阻断定向造数）" if st == "disputed" else "",
                "ref_safe": "",
            })
        dc = rd.get("data_check") or {}
        da = rd.get("data_audit") or {}
        da_status = str(da.get("status") or "not_audited")
        if da_status not in PUBLIC_ALLOWED_DATA_AUDIT_STATUSES:
            da_status = "unknown"
        pub_rounds.append({
            "display_name": ralias,
            "candidate_alias": f"candidate-{idx+1:02d}",
            "decision": rd.get("decision") if rd.get("decision") in ("promote", "reject", "inconclusive") else "inconclusive",
            "paired": {
                "vs_base": {
                    "verdict": vb.get("verdict") if vb.get("verdict") in ("pass", "fail", "inconclusive") else "inconclusive",
                    "metrics": [
                        {
                            "dim": str(mt["dim"]),
                            "paired": int(mt["paired"]),
                            "wins": int(mt["wins"]),
                            "losses": int(mt["losses"]),
                            "delta_pp": _finite_or_none(mt.get("delta_pp")),
                        }
                        for mt in (vb.get("metrics") or [])
                        if str(mt.get("dim", "")) in PUBLIC_ALLOWED_METRIC_DIMS
                    ],
                    "reasons": [
                        r_clean
                        for x in (vb.get("reasons") or [])
                        if (r_clean := _safe_public_reason(x)) is not None
                    ],
                },
                "vs_champion": {
                    "verdict": vc.get("verdict") if vc.get("verdict") in ("pass", "fail", "inconclusive") else "inconclusive",
                    "metrics": [],
                    "reasons": [
                        r_clean
                        for x in (vc.get("reasons") or [])
                        if (r_clean := _safe_public_reason(x)) is not None
                    ],
                },
            },
            "judge": {
                "available": bool(j.get("available")),
                "model": "blind-judge" if j.get("available") else "",
                "total_inspected": int(j.get("total_inspected") or 0),
                "valid_judged": int(j.get("valid_judged") or 0),
                "failed_judge": int(j.get("failed_judge") or 0),
                "candidate_win": int(j.get("candidate_win") or 0),
                "tie": int(j.get("tie") or 0),
                "base_win": int(j.get("base_win") or 0),
                "total_tokens": (
                    int(j["total_tokens"])
                    if (isinstance(j.get("total_tokens"), int) and not isinstance(j.get("total_tokens"), bool) and (j["total_tokens"] > 0 or bool(j.get("usage_is_lower_bound"))))
                    else None
                ),
                "usage_is_lower_bound": bool(j.get("usage_is_lower_bound")),
                "usage_unknown_calls": _nonneg_int_or_none(j.get("usage_unknown_calls")) or 0,
            },
            "findings": safe_findings,
            "disputed_count": int(rd.get("disputed_count") or 0),
            "blocks_data_gen": bool(rd.get("blocks_data_gen")),
            "proposal": {
                "cause": _safe_public_cause((rd.get("proposal") or {}).get("cause")),
                "verify": _safe_public_verify((rd.get("proposal") or {}).get("verify")),
                "change_kind": (
                    (rd.get("proposal") or {}).get("change_kind")
                    if (rd.get("proposal") or {}).get("change_kind") in ("collect", "mix", "lr", "template")
                    else None
                ),
                "change_summary": (
                    f"kind={(rd.get('proposal') or {}).get('change_kind')}"
                    if (rd.get("proposal") or {}).get("change_kind") in ("collect", "mix", "lr", "template")
                    else None
                ),
            },
            "data_check": {
                "status": (
                    dc.get("status")
                    if dc.get("status") in ("not_started", "pending_check", "partial_prefix", "full_pass", "leak_detected", "incomplete", "unverified")
                    else "unknown"
                ),
                "new_samples": _nonneg_int_or_none(dc.get("new_samples")),
                "dedup_kept": _nonneg_int_or_none(dc.get("dedup_kept")),
                "rows_scanned": _nonneg_int_or_none(dc.get("rows_scanned")),
                "leak_hits": _nonneg_int_or_none(dc.get("leak_hits")),
                "note": "详细样本与查漏回执仅在私有视图展示",
            },
            "data_audit": {
                "status": da_status,
                "reached_eof": da.get("reached_eof") if isinstance(da.get("reached_eof"), bool) else None,
                "rows_scanned": _nonneg_int_or_none(da.get("rows_scanned")),
                "untouch": _nonneg_int_or_none(da.get("untouch")),
                "clean_needed": _nonneg_int_or_none(da.get("clean_needed")),
                "drop": _nonneg_int_or_none(da.get("drop")),
            },
            "visual_cases": [],
        })

    PUBLIC_GATE_TEMPLATES = {
        "train_alert": ("训练异常告警", "检测到关键训练异常，监控程序按规定只报不处置，请人工确认"),
        "pending_ckpts": ("有完整模型存档待评测", "存档文件已校验完整，等你挑选存档并在空闲卡上启动新一轮评测"),
        "disputed_round": ("最新一轮评测有原因分歧，已暂停自动补数据", "等你人工确认问题归属及下一步方向"),
    }
    known_pub_targets = (
        {r["display_name"] for r in pub_runs}
        | {rd["display_name"] for rd in pub_rounds}
    )
    pub_gates = []
    for g in (priv.get("gates") or []):
        gkind = str(g.get("gate_kind") or "")
        act_t, rsn_t = PUBLIC_GATE_TEMPLATES.get(gkind, ("存在待人工确认事项", "请于内网私有视图或主对话确认"))
        raw_tgt = str(g.get("public_target") or g.get("target") or "")
        mapped_tgt = run_target_to_pub_alias.get(raw_tgt) or round_target_to_pub_alias.get(raw_tgt) or raw_tgt
        if mapped_tgt in known_pub_targets or re.fullmatch(r"\d{1,4} ckpts", mapped_tgt):
            safe_tgt = mapped_tgt
        else:
            safe_tgt = gkind if gkind in PUBLIC_GATE_TEMPLATES else "gate"
        pub_gates.append({
            "severity": g.get("severity") if g.get("severity") in ("info", "warning", "critical") else "warning",
            "action_zh": act_t,
            "reason_zh": rsn_t,
            "target": safe_tgt,
            "status_zh": g.get("status_zh") if g.get("status_zh") in ("等待确认", "待启动新轮次", "需立即人工介入", "等待人工确认") else "等待确认",
        })

    neg_count = _nonneg_int_or_none(priv["rsi"].get("negative_memory_count"))
    if neg_count is None:
        neg_list = priv["rsi"].get("negative_memory")
        neg_count = len(neg_list) if isinstance(neg_list, list) else 0

    return {
        "v": 1,
        "view_mode": "public",
        "generation": int(priv["generation"]),
        "generated_at": str(priv["generated_at"]) if ISO_UTC_RE.fullmatch(str(priv["generated_at"])) else "",
        "stale_after_s": int(priv["stale_after_s"]),
        "tensorboard_url": None,
        "sources": {
            "train_ops": _safe_public_source((priv.get("sources") or {}).get("train_ops")),
            "rsi_lead": _safe_public_source((priv.get("sources") or {}).get("rsi_lead")),
        },
        "gates": pub_gates,
        "training": {"runs": pub_runs},
        "rsi": {
            "pending_ckpt_count": int(priv["rsi"]["pending_ckpt_count"]),
            "pending_inbox_count": int(priv["rsi"]["pending_inbox_count"]),
            "negative_memory_count": neg_count,
            "rounds": pub_rounds,
            "ledger": [],
        },
        "workspaces": [
            {"zone": "train-ops", "sole_writer": "train-ops", "readers": "dashboard, rsi-lead(RO)", "git_tracked": False},
            {"zone": "rsi-lead", "sole_writer": "rsi-lead", "readers": "dashboard", "git_tracked": False},
            {"zone": "inbox & approvals", "sole_writer": "user", "readers": "employees(RO)", "git_tracked": False},
            {"zone": "master-board", "sole_writer": "publisher(0-token)", "readers": "public(allowlist)", "git_tracked": False},
        ],
        "compliance": {
            "status": priv["compliance"]["status"] if priv["compliance"]["status"] in ("pass", "warn", "fail") else "unknown",
            "checked_at": str(priv["compliance"].get("checked_at") or "") if ISO_UTC_RE.fullmatch(str(priv["compliance"].get("checked_at") or "")) else "",
            "checks": [
                {
                    "name": str(c["name"]),
                    "status": str(c["status"]) if str(c.get("status")) in ("pass", "warn", "fail") else "unknown",
                    "detail": "ok" if c["status"] == "pass" else "check_private_view",
                }
                for c in (priv["compliance"].get("checks") or [])
                if str(c.get("name", "")) in PUBLIC_ALLOWED_CHECK_NAMES
            ],
        },
    }


def build_boards(cfg: dict[str, Any]) -> dict[str, Any]:
    lock_path = Path(cfg["lock_file"])
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open("a+") as lf:
        fcntl.flock(lf.fileno(), fcntl.LOCK_EX)
        try:
            return _build_boards_locked(cfg)
        finally:
            fcntl.flock(lf.fileno(), fcntl.LOCK_UN)


def _build_boards_locked(cfg: dict[str, Any]) -> dict[str, Any]:
    now_utc = datetime.now(timezone.utc)
    now_iso = now_utc.isoformat()
    priv_root = Path(cfg["paths"]["board_private_root"])
    pub_root = Path(cfg["paths"]["board_public_root"])
    priv_root.mkdir(parents=True, exist_ok=True)
    os.chmod(priv_root, 0o700)
    (priv_root / "data" / "logs").mkdir(parents=True, exist_ok=True)

    prev_gen = 0
    prev_priv = priv_root / "data" / "snapshot.json"
    if prev_priv.is_file():
        try:
            prev_gen = int(json.loads(prev_priv.read_text(encoding="utf-8")).get("generation", 0))
        except Exception:
            prev_gen = 0

    # Read RSI state
    rsi_state_p = Path(cfg["paths"]["rsi_state"])
    rsi_state = json.loads(rsi_state_p.read_text(encoding="utf-8")) if rsi_state_p.is_file() else {}
    event_to_round: dict[str, str] = dict(rsi_state.get("event_to_round") or {})

    # Read Train runs (strictly RO from D/train/)
    train_runs: list[dict[str, Any]] = []
    latest_train_hb: str | None = None
    reg_p = Path(cfg["paths"]["train_registry"])
    run_order: list[str] = []
    if reg_p.is_file():
        try:
            run_order = [str(x["id"]) for x in (json.loads(reg_p.read_text(encoding="utf-8")).get("runs") or [])]
        except Exception:
            run_order = []

    runs_root = Path(cfg["paths"]["train_runs"])
    discovered = [p.name for p in sorted(runs_root.iterdir())] if runs_root.is_dir() else []
    ordered_ids = list(dict.fromkeys([rid for rid in run_order if rid in discovered] + discovered))

    for rid in ordered_ids:
        sp = runs_root / rid / "status.json"
        if not sp.is_file():
            continue
        st = json.loads(sp.read_text(encoding="utf-8"))
        hb = st.get("heartbeat_at")
        if hb and (latest_train_hb is None or hb > latest_train_hb):
            latest_train_hb = hb

        # Write sanitized log tails into private board only
        priv_logs: dict[str, str] = {}
        for lbl, lpath in ((st.get("private_meta") or {}).get("log_files") or {}).items():
            safe_lbl = re.sub(r"[^A-Za-z0-9._-]+", "_", str(lbl))
            fname = f"{rid}__{safe_lbl}.txt"
            tail = read_tail_sanitized(Path(lpath))
            if tail:
                atomic_write_text(priv_root / "data" / "logs" / fname, tail, 0o600)
                priv_logs[str(lbl)] = f"data/logs/{fname}"

        ckpts = []
        for c in st.get("checkpoints") or []:
            eid = c.get("event_id")
            ckpts.append({**c, "rsi_round_id": event_to_round.get(eid) if eid else None})

        train_runs.append({
            "run_id": rid,
            "public_alias": st.get("public_alias") or rid,
            "display_name": rid,
            "title_safe": st.get("title") or rid,
            "phase": st.get("phase") or "unknown",
            "step": int(st.get("step") or 0),
            "steps_total": st.get("steps_total"),
            "progress_pct": st.get("progress_pct"),
            "eta_s": st.get("eta_s"),
            "effective_args": st.get("effective_args") or {},
            "metrics": st.get("metrics") or {},
            "series": st.get("series") or {"train_loss": [], "eval_loss": []},
            "checkpoints": ckpts,
            "resources": st.get("resources") or {},
            "evidence": st.get("evidence") or {},
            "alerts": st.get("alerts") or [],
            "notes_safe": (st.get("private_meta") or {}).get("notes") or "",
            "log_files": priv_logs,
        })

    # Load RSI rounds & copy 3D assets to private board BEFORE writing snapshot
    assets_manifest: list[dict[str, Any]] = []
    rsi_rounds, ledger, neg_mem = _load_rsi_rounds(cfg, priv_root, assets_manifest)
    atomic_write_text(
        priv_root / "data" / "assets_manifest.json",
        json.dumps({"generated_at": now_iso, "assets": assets_manifest}, ensure_ascii=False, indent=2) + "\n",
        0o600,
    )

    # Derive pending human gates
    gates: list[dict[str, Any]] = []
    for r in train_runs:
        for a in r.get("alerts") or []:
            if a.get("severity") == "critical":
                gates.append({
                    "gate_kind": "train_alert",
                    "severity": "critical",
                    "action_zh": f"训练红线告警 · {r['display_name']}",
                    "reason_zh": a.get("message", ""),
                    "target": r["display_name"],
                    "public_target": r["public_alias"],
                    "status_zh": "需立即人工介入",
                })
    pending_runs = rsi_state.get("pending_run_selections") or []
    pending_ckpts = rsi_state.get("pending_ckpt_events") or []
    if pending_runs:
        parts = [
            f"{r['public_alias']}（{r.get('complete_ckpts_count', 0)} 个断点，best_val=step {r.get('best_eval_step')}）"
            for r in pending_runs[:3]
        ]
        gates.append({
            "gate_kind": "pending_run_selections",
            "severity": "warning",
            "action_zh": f"有 {len(pending_runs)} 次已完训任务待 TensorBoard 选点评测",
            "reason_zh": "完训待选点：" + "、".join(parts) + "（中间存档仅作 OOM 续训，运行 rsi/ckpt_selector.py 精选 1–2 个最优档后再上卡评测）",
            "target": f"{len(pending_runs)} runs",
            "public_target": f"{len(pending_runs)} runs",
            "status_zh": "待选点开测",
        })
    elif pending_ckpts:
        latest_ckpts = sorted(pending_ckpts, key=lambda e: int(e.get("step", 0)), reverse=True)[:3]
        gates.append({
            "gate_kind": "pending_ckpts",
            "severity": "warning",
            "action_zh": f"已有 {len(pending_ckpts)} 个完整模型存档待评测",
            "reason_zh": "最新可用存档：" + "、".join(f"第 {e['step']} 步" for e in latest_ckpts) + "（后续只在空闲 GPU 上评测，绝不打断正在跑的训练）",
            "target": f"{len(pending_ckpts)} ckpts",
            "public_target": f"{len(pending_ckpts)} ckpts",
            "status_zh": "待启动新轮次",
        })
    if rsi_rounds and rsi_rounds[0].get("disputed_count", 0) > 0:
        r0 = rsi_rounds[0]
        dec_zh = {"promote": "建议上线", "reject": "暂不通过", "inconclusive": "暂无定论"}.get(r0["decision"], r0["decision"])
        gates.append({
            "gate_kind": "disputed_round",
            "severity": "warning",
            "action_zh": f"最新一轮评测（{r0['display_name']}）有 {r0['disputed_count']} 处原因分歧，已暂停自动补数据",
            "reason_zh": f"本轮结论「{dec_zh}」；系统已自动卡住造数与送训，等你确认是先修评测脚本/模板还是继续补数据",
            "target": r0["display_name"],
            "public_target": r0["public_alias"],
            "status_zh": "等待人工确认",
        })

    # Pre-build workspace & alias check BEFORE touching D/board/public (SecurityAudit P0-2 fail-closed order)
    pre_comp = validate_all(cfg, require_public_files=False)
    if pre_comp["status"] == "fail":
        failed_pre = [c["name"] + ":" + c["detail"] for c in pre_comp["checks"] if c["status"] == "fail"]
        raise RuntimeError(f"PRE_BUILD_COMPLIANCE_FAILED (public untouched): {failed_pre}")

    template_html = (REPO_ROOT / "dashboard" / "template.html").read_text(encoding="utf-8")
    priv_snapshot = {
        "v": 1,
        "view_mode": "private",
        "generation": prev_gen + 1,
        "generated_at": now_iso,
        "stale_after_s": int(cfg["cadence_seconds"]["board_stale_after"]),
        "tensorboard_url": cfg["urls"]["tensorboard_tailscale"],
        "sources": {
            "train_ops": {
                "heartbeat_at": latest_train_hb,
                "age_s": safe_age_s(latest_train_hb, now_utc),
                "stale_after_s": int(cfg["cadence_seconds"]["train_ops_stale_after"]),
            },
            "rsi_lead": {
                "heartbeat_at": rsi_state.get("last_heartbeat_at"),
                "age_s": safe_age_s(rsi_state.get("last_heartbeat_at"), now_utc),
                "stale_after_s": int(cfg["cadence_seconds"]["rsi_lead_stale_after"]),
            },
        },
        "gates": gates,
        "training": {"runs": train_runs},
        "rsi": {
            "pending_ckpt_count": len(pending_ckpts),
            "pending_inbox_count": len(rsi_state.get("pending_inbox_tickets") or []),
            "negative_memory_count": len(neg_mem),
            "negative_memory": list(reversed(neg_mem))[:20],
            "rounds": rsi_rounds,
            "ledger": ledger,
        },
        "workspaces": [
            {
                "zone": z["zone"],
                "sole_writer": z["sole_writer"],
                "readers": ", ".join(z["readers"]),
                "git_tracked": bool(z["git_tracked"]),
            }
            for z in cfg["ownership"]
            if "inbox" not in z["zone"]
        ][:4],
        "compliance": pre_comp,
    }

    # Build strict allowlisted public snapshot & run ALL leak/size/budget gates BEFORE touching D/board/public!
    pub_snapshot = project_public_snapshot(priv_snapshot)
    pub_json_text = json.dumps(pub_snapshot, ensure_ascii=False, separators=(",", ":"))
    protected_ids, mf_errors = _collect_protected_ids(Path(cfg["paths"]["rsi_rounds"]))
    if mf_errors:
        raise RuntimeError(f"ABORTED PUBLIC PUBLISH: unreadable manifests (fail-closed): {mf_errors}")
    pub_leaks = scan_public_text_for_leaks(pub_json_text, protected_ids) + scan_public_text_for_leaks(template_html, protected_ids)
    if pub_leaks:
        raise RuntimeError(f"ABORTED PUBLIC PUBLISH: leak guard triggered on public projection: {pub_leaks}")
    pub_json_bytes = len(pub_json_text.encode("utf-8"))
    pub_html_bytes = len(template_html.encode("utf-8"))
    if pub_json_bytes > 1024 * 1024 or (pub_json_bytes + pub_html_bytes) > 5 * 1024 * 1024:
        raise RuntimeError(f"ABORTED PUBLIC PUBLISH: public size budget exceeded ({pub_json_bytes + pub_html_bytes}B)")

    # Commit private board, then commit public board with full rollback protection so ANY post-build
    # validation failure or second-file write error preserves exact prior public bytes (SecurityAudit P1-6)!
    atomic_write_text(
        priv_root / "data" / "snapshot.json",
        json.dumps(priv_snapshot, ensure_ascii=False, indent=2) + "\n",
        0o600,
    )
    atomic_write_text(priv_root / "index.html", template_html, 0o600)

    pub_snap_path = pub_root / "data" / "snapshot.json"
    pub_html_path = pub_root / "index.html"
    prev_pub_snap_bytes = pub_snap_path.read_bytes() if pub_snap_path.is_file() else None
    prev_pub_html_bytes = pub_html_path.read_bytes() if pub_html_path.is_file() else None

    try:
        pub_root.mkdir(parents=True, exist_ok=True)
        (pub_root / "data").mkdir(parents=True, exist_ok=True)
        atomic_write_text(pub_snap_path, pub_json_text, 0o644)
        atomic_write_text(pub_html_path, template_html, 0o644)

        final_comp = validate_all(cfg, require_public_files=True)
        if final_comp["status"] == "fail":
            failed_names = [c["name"] + ":" + c["detail"] for c in final_comp["checks"] if c["status"] == "fail"]
            raise RuntimeError(f"POST_BUILD_COMPLIANCE_FAILED: {failed_names}")

        priv_snapshot["compliance"] = final_comp
        pub_snapshot["compliance"] = {
            "status": final_comp["status"] if final_comp["status"] in ("pass", "warn", "fail") else "unknown",
            "checked_at": final_comp["checked_at"],
            "checks": [
                {
                    "name": str(c["name"]),
                    "status": str(c["status"]) if str(c.get("status")) in ("pass", "warn", "fail") else "unknown",
                    "detail": "ok" if c["status"] == "pass" else "check_private_view",
                }
                for c in final_comp["checks"]
                if str(c.get("name", "")) in PUBLIC_ALLOWED_CHECK_NAMES
            ],
        }
        pub_json_final = json.dumps(pub_snapshot, ensure_ascii=False, separators=(",", ":"))
        if scan_public_text_for_leaks(pub_json_final, protected_ids):
            raise RuntimeError("ABORTED PUBLIC PUBLISH: leak guard triggered on final public snapshot")
        final_pub_bytes = len(pub_json_final.encode("utf-8"))
        if final_pub_bytes > 1024 * 1024 or (final_pub_bytes + pub_html_bytes) > 5 * 1024 * 1024:
            raise RuntimeError(f"ABORTED PUBLIC PUBLISH: final public size budget exceeded ({final_pub_bytes + pub_html_bytes}B)")
        atomic_write_text(pub_snap_path, pub_json_final, 0o644)
    except Exception:
        # Clean up any leftover temp files in pub_root and restore exact prior public snapshot + index bytes
        for d in (pub_root, pub_root / "data"):
            if d.is_dir():
                for tmp_f in d.glob(".*.tmp"):
                    try:
                        tmp_f.unlink()
                    except OSError:
                        pass
        _restore_file_bytes_atomic(pub_snap_path, prev_pub_snap_bytes, 0o644)
        _restore_file_bytes_atomic(pub_html_path, prev_pub_html_bytes, 0o644)
        raise

    atomic_write_text(
        priv_root / "data" / "snapshot.json",
        json.dumps(priv_snapshot, ensure_ascii=False, indent=2) + "\n",
        0o600,
    )

    return {
        "status": "MASTER_BOARD_BUILD_OK",
        "generation": priv_snapshot["generation"],
        "compliance": final_comp["status"],
        "private_snapshot_bytes": (priv_root / "data" / "snapshot.json").stat().st_size,
        "public_snapshot_bytes": (pub_root / "data" / "snapshot.json").stat().st_size,
        "public_index_bytes": (pub_root / "index.html").stat().st_size,
        "private_assets_count": sum(1 for a in assets_manifest if a["exists"]),
        "runs": len(train_runs),
        "rounds": len(rsi_rounds),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Build private and allowlisted public unified master dashboards.")
    ap.add_argument("--dry-run-only", action="store_true", help="Unused reserved flag.")
    ap.parse_args()
    cfg = load_config()
    res = build_boards(cfg)
    print(json.dumps(res, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
