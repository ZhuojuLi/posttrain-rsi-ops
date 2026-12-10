#!/usr/bin/env python3
"""0-Token Out-of-the-Box Dataset QA Toolbelt for Parallel DS Sandbox Audits.

Provides single-pass indexing + stratified sample-pack generation (`prep`) plus
O(1) byte-offset row inspection (`fetch`), fast slice-scoped filtering (`query`),
and compact overview (`stats`) so concurrent DeepSeek Data QA workers NEVER
re-scan gigabyte JSONL files from scratch.

Reuses `rsi/swift_data_gate.py`, `rsi/audit_rules.py`, and `rsi/contract.py`.
Zero third-party dependencies (Python 3.10+ stdlib only).

CRITICAL SAFETY INVARIANTS:
  1. Strictly read-only on all dataset files.
  2. NEVER echoes, prints, or stores raw credential-matching text.
  3. Explicitly marks every truncated preview with
     `[explicit_preview_truncation: original_chars=..., shown_chars=..., preview_only=true]`.
"""
from __future__ import annotations

import argparse
import ast
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import random
import re
import struct
import sys
import time
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
RSI_DIR = Path(__file__).resolve().parent
if str(RSI_DIR) not in sys.path:
    sys.path.insert(0, str(RSI_DIR))

from audit_rules import audit_train_row, detect_credential_severity  # noqa: E402
from contract import dump_canonical_json  # noqa: E402
from swift_data_gate import (  # noqa: E402
    DEFAULT_CHANNEL_THINK_CHAR_CAPS,
    P0_DEFECTS,
    P1_DEFECTS,
    validate_row,
)

# Extra semantic-signal regexes (discovered via independent stratified audits;
# counted as structured flags — NEVER echoed raw if credential-like).
_THINK_BLOCK_RE = re.compile(r"<think>(.*?)</think>", re.S)
_SYNTHETIC_MATH_SYS_RE = re.compile(r"solve the synthetic mathematical task", re.I)
_ROBOT_SENSOR_TOKENS = (
    "<subscribed_sensors",
    "dds:/ubuntu/camera",
    "raw_input_info(source=",
    "set_auto_narration(",
)
_CORP_PATH_TOKENS = tuple(
    [
        "/users/corp-",
        "/opt/internal-cluster/",
        "internal-ops-",
        "internal_ops_",
        "corp.internal",
        "信息技术有限公司",
        "科技有限公司",
    ]
    + [t.strip().lower() for t in os.environ.get("RSI_CORP_PATH_TOKENS", "").split(",") if t.strip()]
)
_USER_HASH_HOME_RE = re.compile(r"/(?:home)/user_[0-9a-f]{6,}/", re.ASCII)
_HARMFUL_SEC_TOKENS = (
    "rules of engagement",
    "authorization/roe",
    "authorization / roe",
    "pentest engagement",
    "sandbox evasion",
    "environmental keying",
)
_BLD_DIFFUSE_RE = re.compile(r"\.diffuse_color\s*=", re.ASCII)
_BLD_SHADER_NODES_RE = re.compile(r"(Principled|use_nodes\s*=\s*True|node_tree\.nodes)", re.ASCII)
_BLD_SIZE1_CUBE_RE = re.compile(r"primitive_cube_add\([^)]*size\s*=\s*1(?:\.0)?\b", re.ASCII)
_BLD_HALF_SCALE_RE = re.compile(r"\.scale\s*=\s*\([^)\n]*/\s*2\b", re.ASCII)
_D2_QA_PROMPT_RE = re.compile(r"^(?:how|what|why|which|when|where|who|is|are|do|does|can|could|should)\b|\?\s*$", re.I | re.ASCII)
_SYNTHETIC_SEED_RE = re.compile(r"Synthetic task seed\s*\(identity only\)", re.I | re.ASCII)
_PY_FENCE_RE = re.compile(r"```python\s*\n(.*?)```", re.S | re.I | re.ASCII)
_SAFE_SLICE_RE = re.compile(r"[^A-Za-z0-9._-]+")


def reject_symlink_chain(path: Path) -> None:
    """Refuse symlink target or any symlink ancestor (posttrain-rsi-ops RSI v1.1 rule)."""
    if path.is_symlink():
        raise ValueError(f"Refusing symlink path: {path}")
    for ancestor in (path.parent, *path.parent.parents):
        if ancestor.is_symlink():
            raise ValueError(f"Refusing symlink ancestor: {ancestor}")
        if ancestor == ancestor.parent:
            break


def safe_slice_id(raw: str) -> str:
    cleaned = _SAFE_SLICE_RE.sub("_", str(raw or "").strip()).strip("._-")
    return cleaned or "default"


def redact_text_if_secret(text: str) -> tuple[str, bool]:
    """Never emit raw credential-like text to digests, queries, or stdout."""
    if not text:
        return "", False
    if detect_credential_severity(text) is not None:
        return f"<redacted_credential_text: original_chars={len(text)}>", True
    return text, False


def sanitize_obj_for_receipt(obj: Any) -> Any:
    """Recursively redact any string containing hard or review credential patterns."""
    if isinstance(obj, str):
        if detect_credential_severity(obj) is not None:
            return f"<redacted_credential: len={len(obj)}>"
        return obj
    if isinstance(obj, list):
        return [sanitize_obj_for_receipt(x) for x in obj]
    if isinstance(obj, dict):
        return {str(k): sanitize_obj_for_receipt(v) for k, v in obj.items()}
    return obj


def format_preview(text: str, max_chars: int, *, tail_chars: int = 0) -> str:
    """Format a credential-safe preview with explicit truncation annotation."""
    safe, redacted = redact_text_if_secret(text)
    if redacted or max_chars <= 0 or len(safe) <= max_chars:
        return safe
    if tail_chars > 0 and max_chars > tail_chars + 40:
        head_n = max_chars - tail_chars
        shown = head_n + tail_chars
        return (
            f"{safe[:head_n]}\n"
            f"... [explicit_preview_truncation: original_chars={len(safe)}, shown_chars={shown}, preview_only=true] ...\n"
            f"{safe[-tail_chars:]}"
        )
    return (
        f"{safe[:max_chars]}\n"
        f"[explicit_preview_truncation: original_chars={len(safe)}, shown_chars={max_chars}, preview_only=true]"
    )


def normalize_channel_hint(raw_slice: str) -> str:
    """Map arbitrary bucket/channel names to swift_data_gate canonical channel keys."""
    low = str(raw_slice or "").lower()
    if "3d_multiturn" in low or "3d_multi" in low:
        return "3d_multiturn"
    if "threejs" in low:
        return "3d_prior_threejs"
    if "blend" in low:
        return "3d_prior_blender"
    if "math" in low or "stem" in low:
        return "math_stem"
    if "swe" in low or "agent" in low or "bigcleaner" in low:
        return "swe_agent"
    if "cod" in low:
        return "coding"
    if "json" in low or "struct" in low:
        return "structured_json"
    if "general" in low or "qa" in low or "chat" in low:
        return "general_qa"
    return raw_slice or "unknown"


def _percentile(sorted_vals: list[int], p: float) -> int:
    if not sorted_vals:
        return 0
    idx = min(len(sorted_vals) - 1, max(0, int(round((len(sorted_vals) - 1) * p))))
    return int(sorted_vals[idx])


def _extract_user_hashes(msgs: list[dict[str, Any]]) -> tuple[str | None, str | None]:
    users: list[str] = []
    for m in msgs:
        if isinstance(m, dict) and m.get("role") == "user":
            c = str(m.get("content") or "").strip()
            if c:
                users.append(c)
    if not users:
        return None, None
    first_h = hashlib.sha256(users[0].encode("utf-8", errors="ignore")).hexdigest()[:24]
    all_h = hashlib.sha256("\n<USER_SEP>\n".join(users).encode("utf-8", errors="ignore")).hexdigest()[:24]
    return first_h, all_h


def _to_audit_rules_view(row: dict[str, Any]) -> dict[str, Any]:
    """Normalize ms-swift role='tool_call'/'tool_response' into OpenAI-style messages for audit_rules."""
    raw_msgs = row.get("messages") or []
    if not isinstance(raw_msgs, list):
        return row
    norm: list[dict[str, Any]] = []
    for idx, m in enumerate(raw_msgs):
        if not isinstance(m, dict):
            continue
        role = str(m.get("role") or "")
        content = str(m.get("content") or "")
        if role == "tool_call":
            tc_name, tc_args = "unknown", content
            try:
                parsed = json.loads(content)
                if isinstance(parsed, dict):
                    tc_name = str(parsed.get("name") or "unknown")
                    raw_args = parsed.get("arguments", "")
                    tc_args = raw_args if isinstance(raw_args, str) else json.dumps(raw_args, ensure_ascii=False)
            except json.JSONDecodeError:
                pass
            tc_obj = {"id": f"tc_{idx}", "type": "function", "function": {"name": tc_name, "arguments": tc_args}}
            if norm and norm[-1].get("role") == "assistant":
                norm[-1].setdefault("tool_calls", []).append(tc_obj)
            else:
                norm.append({"role": "assistant", "content": "", "tool_calls": [tc_obj]})
        elif role == "tool_response":
            norm.append({"role": "tool", "content": content})
        elif role in ("system", "user", "assistant", "tool"):
            cp = dict(m)
            norm.append(cp)
        else:
            norm.append({"role": "user", "content": content})
    return {**row, "messages": norm}


def _compute_row_metrics_and_signals(
    row: dict[str, Any],
    slice_name: str,
    canon_channel: str,
) -> tuple[dict[str, Any], list[str]]:
    msgs = row.get("messages") or []
    n_msgs = len(msgs) if isinstance(msgs, list) else 0
    n_imgs = len(row.get("images") or []) if isinstance(row.get("images"), list) else 0
    total_chars = 0
    sup_chars = 0
    n_tr_asst = 0
    n_empty_thk = 0
    n_nonempty_thk = 0
    max_thk_chars = 0
    all_text_parts: list[str] = []
    sys_text = ""

    for idx, m in enumerate(msgs):
        if not isinstance(m, dict):
            continue
        role = str(m.get("role") or "")
        content = str(m.get("content") or "")
        total_chars += len(content)
        all_text_parts.append(content)
        if idx == 0 and role == "system":
            sys_text = content
        is_trainable = m.get("loss") is not False and role in ("assistant", "tool_call")
        if is_trainable:
            sup_chars += len(content)
        if role == "assistant" and m.get("loss") is not False:
            n_tr_asst += 1
            thks = _THINK_BLOCK_RE.findall(content)
            if thks:
                t_len = sum(len(t.strip()) for t in thks)
                if t_len == 0:
                    n_empty_thk += 1
                else:
                    n_nonempty_thk += 1
                if t_len > max_thk_chars:
                    max_thk_chars = t_len

    last_role = str(msgs[-1].get("role") or "") if n_msgs and isinstance(msgs[-1], dict) else ""
    last_loss = msgs[-1].get("loss") if n_msgs and isinstance(msgs[-1], dict) else None
    signals: list[str] = []

    if last_role == "tool_call":
        signals.append("ends_with_tool_call")
    if n_empty_thk > 0 and n_nonempty_thk > 0:
        signals.append("mixed_empty_nonempty_think_in_row")

    last_content = str(msgs[-1].get("content") or "") if n_msgs and isinstance(msgs[-1], dict) else ""
    first_user_text = next(
        (str(m.get("content") or "").strip() for m in msgs if isinstance(m, dict) and m.get("role") == "user"),
        "",
    )
    if any(isinstance(m, dict) and m.get("role") == "user" and len(str(m.get("content") or "")) > 100000 for m in msgs):
        signals.append("oversized_user_turn_gt100k")
    if n_msgs <= 3 and last_role == "assistant":
        vis = _THINK_BLOCK_RE.sub("", last_content).strip()
        if 0 < len(vis) <= 40:
            signals.append("trivial_short_reply")

    if canon_channel == "3d_prior_blender":
        if _BLD_DIFFUSE_RE.search(last_content) and not _BLD_SHADER_NODES_RE.search(last_content):
            signals.append("blender_viewport_diffuse_only")
        if _BLD_SIZE1_CUBE_RE.search(last_content) and _BLD_HALF_SCALE_RE.search(last_content):
            signals.append("blender_size1_half_scale_bug")
        if first_user_text and _D2_QA_PROMPT_RE.search(first_user_text):
            signals.append("d2_non_modeling_qa_prompt")

    if canon_channel == "coding":
        if _SYNTHETIC_MATH_SYS_RE.search(sys_text):
            signals.append("coding_contains_synthetic_math")
        vis_last = _THINK_BLOCK_RE.sub("", last_content)
        for m_py in _PY_FENCE_RE.finditer(vis_last):
            code = m_py.group(1)
            if len(code.strip()) >= 20:
                try:
                    ast.parse(code)
                except SyntaxError:
                    signals.append("python_ast_parse_fail")
                    break

    joined = "\n".join(all_text_parts)
    joined_low = joined.lower()
    if _SYNTHETIC_SEED_RE.search(first_user_text):
        signals.append("synthetic_identity_seed")
    if any(tok in joined_low for tok in _ROBOT_SENSOR_TOKENS):
        signals.append("robot_sensor_chitchat")
    if any(tok in joined_low for tok in _CORP_PATH_TOKENS) or _USER_HASH_HOME_RE.search(joined):
        signals.append("corp_or_customer_path_leak")
    if any(tok in joined_low for tok in _HARMFUL_SEC_TOKENS):
        signals.append("harmful_security_hint")

    metrics = {
        "n_msgs": n_msgs,
        "n_tr_asst": n_tr_asst,
        "n_imgs": n_imgs,
        "chars": total_chars,
        "sup_chars": sup_chars,
        "max_thk_chars": max_thk_chars,
        "empty_thk_turns": n_empty_thk,
        "nonempty_thk_turns": n_nonempty_thk,
        "last_role": last_role,
        "last_loss": last_loss,
        "slice": slice_name,
        "canon_channel": canon_channel,
    }
    return metrics, signals


def _read_row_at_offset(dataset_path: Path, offset: int) -> dict[str, Any]:
    with dataset_path.open("rb") as f:
        f.seek(offset)
        raw = f.readline()
    return json.loads(raw.decode("utf-8"))


def _load_offset(offsets_path: Path, row_idx: int) -> int:
    size = offsets_path.stat().st_size
    n_rows = size // 8
    if row_idx < 0 or row_idx >= n_rows:
        raise IndexError(f"row_idx {row_idx} out of range [0, {n_rows})")
    with offsets_path.open("rb") as f:
        f.seek(row_idx * 8)
        return struct.unpack("<Q", f.read(8))[0]


def _render_row_digest(
    row_idx: int,
    tag: str,
    row: dict[str, Any],
    meta: dict[str, Any],
    *,
    max_field_chars: int = 1200,
) -> str:
    msgs = row.get("messages") or []
    lines: list[str] = [
        f"### [{tag}] Row `{row_idx}` | model=`{meta.get('model') or '?'}` | "
        f"msgs={meta['n_msgs']} tr_asst={meta['n_tr_asst']} imgs={meta['n_imgs']} "
        f"chars={meta['chars']} sup_chars={meta['sup_chars']} max_thk_chars={meta['max_thk_chars']} "
        f"tail=({meta['last_role']}, loss={meta['last_loss']})",
    ]
    flags = (meta.get("p0") or []) + (meta.get("p1") or []) + (meta.get("audit_rules") or []) + (meta.get("signals") or [])
    if flags:
        lines.append(f"- **Flags**: `{', '.join(sorted(set(flags)))}`")

    if msgs and isinstance(msgs[0], dict) and msgs[0].get("role") == "system":
        lines.append(f"- **System**:\n```text\n{format_preview(str(msgs[0].get('content') or ''), 450)}\n```")

    first_user = next((m for m in msgs if isinstance(m, dict) and m.get("role") == "user"), None)
    if first_user is not None:
        lines.append(f"- **First User**:\n```text\n{format_preview(str(first_user.get('content') or ''), 650)}\n```")

    tr_asst_idxs = [
        i for i, m in enumerate(msgs)
        if isinstance(m, dict) and m.get("role") == "assistant" and m.get("loss") is not False
    ]
    if tr_asst_idxs:
        first_i = tr_asst_idxs[0]
        last_i = tr_asst_idxs[-1]
        c_first = str(msgs[first_i].get("content") or "")
        lines.append(
            f"- **First Trainable Assistant (`M[{first_i}]`)**:\n```text\n"
            f"{format_preview(c_first, max_field_chars, tail_chars=300)}\n```"
        )
        if last_i != first_i:
            c_last = str(msgs[last_i].get("content") or "")
            lines.append(
                f"- **Last Trainable Assistant (`M[{last_i}]`)**:\n```text\n"
                f"{format_preview(c_last, max_field_chars, tail_chars=350)}\n```"
            )

    # Show final 3 role/loss slots + final message preview if it isn't already shown above
    tail_slots = [
        f"M[{i}]:{m.get('role')}(loss={m.get('loss')})"
        for i, m in enumerate(msgs[-4:], start=max(0, len(msgs) - 4))
        if isinstance(m, dict)
    ]
    lines.append(f"- **Tail Structure**: `{' -> '.join(tail_slots)}`")
    if msgs and isinstance(msgs[-1], dict) and (not tr_asst_idxs or (len(msgs) - 1) != tr_asst_idxs[-1]):
        m_last = msgs[-1]
        lines.append(
            f"- **Final Message (`M[{len(msgs) - 1}]` {m_last.get('role')} loss={m_last.get('loss')})**:\n```text\n"
            f"{format_preview(str(m_last.get('content') or ''), 500)}\n```"
        )
    lines.append("")
    return "\n".join(lines)


def _scan_val_fingerprints(val_path: Path, val_index_path: Path | None) -> dict[str, Any]:
    first_u: set[str] = set()
    all_u: set[str] = set()
    source_ids: set[str] = set()
    task_groups: set[str] = set()
    val_rows = 0
    val_hasher = hashlib.sha256()

    with val_path.open("rb") as f:
        for raw in f:
            val_hasher.update(raw)
            if not raw.strip():
                continue
            val_rows += 1
            try:
                obj = json.loads(raw.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError):
                continue
            if isinstance(obj, dict):
                fh, ah = _extract_user_hashes(obj.get("messages") or [])
                if fh:
                    first_u.add(fh)
                if ah:
                    all_u.add(ah)
                for k in ("source_id", "id"):
                    v = obj.get(k)
                    if isinstance(v, str) and v.strip():
                        source_ids.add(v.strip())
                tg = obj.get("task_group")
                if isinstance(tg, str) and tg.strip():
                    task_groups.add(tg.strip())

    if val_index_path and val_index_path.is_file():
        with val_index_path.open("r", encoding="utf-8") as sf:
            for line in sf:
                if not line.strip():
                    continue
                try:
                    s = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if isinstance(s, dict):
                    sid = s.get("source_id")
                    if isinstance(sid, str) and sid.strip():
                        source_ids.add(sid.strip())
                    tg = s.get("task_group")
                    if isinstance(tg, str) and tg.strip():
                        task_groups.add(tg.strip())

    return {
        "val_rows": val_rows,
        "val_sha256": val_hasher.hexdigest(),
        "first_u": first_u,
        "all_u": all_u,
        "source_ids": source_ids,
        "task_groups": task_groups,
    }


def _atomic_write_text(path: Path, text: str) -> None:
    reject_symlink_chain(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f".{path.name}.{os.getpid()}.tmp"
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def _analyze_batch(
    batch: list[tuple[int, bytes, str]],
    mode: str,
    require_channel: bool,
    check_image_files: bool,
) -> list[tuple[int, bool, str | None, str | None, str | None, str, str, dict[str, Any] | None]]:
    """Pure picklable batch analyzer for multi-core Stage 1 prep."""
    out: list[tuple[int, bool, str | None, str | None, str | None, str, str, dict[str, Any] | None]] = []
    for row_idx, raw, sline in batch:
        src_meta: dict[str, Any] = {}
        if sline and sline.strip():
            try:
                parsed_s = json.loads(sline)
                if isinstance(parsed_s, dict):
                    src_meta = parsed_s
            except json.JSONDecodeError:
                pass
        try:
            row = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            out.append((row_idx, True, None, None, None, "", "", None))
            continue
        if not isinstance(row, dict):
            out.append((row_idx, True, None, None, None, "", "", None))
            continue

        raw_slice = (
            str(src_meta.get("bucket") or "").strip()
            or str(row.get("channel") or "").strip()
            or "default"
        )
        s_id = safe_slice_id(raw_slice)
        canon_ch = normalize_channel_hint(raw_slice)
        model_name = str(src_meta.get("model") or src_meta.get("source") or row.get("source") or "").strip()

        eval_row = row if row.get("channel") else {**row, "channel": canon_ch}
        defects = validate_row(
            eval_row,
            mode=mode,
            require_channel=require_channel,
            check_image_files=check_image_files,
            channel_think_char_caps=DEFAULT_CHANNEL_THINK_CHAR_CAPS,
        )

        row_h = hashlib.sha256(
            json.dumps(row.get("messages") or [], sort_keys=True, ensure_ascii=False).encode("utf-8", errors="ignore")
        ).hexdigest()[:24]

        p0_codes = sorted({c for c, _ in defects if c in P0_DEFECTS})
        p1_codes = sorted({c for c, _ in defects if c in P1_DEFECTS or c not in P0_DEFECTS})

        aud = audit_train_row(_to_audit_rules_view(row))
        aud_bucket = str(aud.get("bucket") or "untouch")
        aud_rules_set = set((aud.get("rule_severities") or {}).keys())
        cred_sev: str | None = None
        for m_raw in (row.get("messages") or []):
            if isinstance(m_raw, dict):
                sev = detect_credential_severity(str(m_raw.get("content") or ""))
                if sev == "drop":
                    cred_sev = "drop"
                    break
                if sev == "clean_needed" and cred_sev is None:
                    cred_sev = "clean_needed"
        if cred_sev is not None:
            aud_rules_set.add("credential_leak")
            if cred_sev == "drop":
                aud_bucket = "drop"
            elif aud_bucket == "untouch":
                aud_bucket = "clean_needed"
        aud_rules = sorted(aud_rules_set)

        metrics, signals = _compute_row_metrics_and_signals(row, s_id, canon_ch)
        fh, ah = _extract_user_hashes(row.get("messages") or [])
        sid_val = str(src_meta.get("source_id") or row.get("source_id") or "").strip()
        tg_val = str(src_meta.get("task_group") or row.get("task_group") or "").strip()

        meta_rec = {
            "row": row_idx,
            "slice": s_id,
            "raw_slice": raw_slice,
            "canon_channel": canon_ch,
            "model": model_name,
            "n_msgs": metrics["n_msgs"],
            "n_tr_asst": metrics["n_tr_asst"],
            "n_imgs": metrics["n_imgs"],
            "chars": metrics["chars"],
            "sup_chars": metrics["sup_chars"],
            "max_thk_chars": metrics["max_thk_chars"],
            "empty_thk_turns": metrics["empty_thk_turns"],
            "nonempty_thk_turns": metrics["nonempty_thk_turns"],
            "last_role": metrics["last_role"],
            "last_loss": metrics["last_loss"],
            "p0": p0_codes,
            "p1": p1_codes,
            "audit_bucket": aud_bucket,
            "audit_rules": aud_rules,
            "signals": signals,
        }
        out.append((row_idx, False, row_h, fh, ah, sid_val, tg_val, meta_rec))
    return out


def run_prep(
    *,
    dataset: Path,
    prep_dir: Path,
    val_dataset: Path | None = None,
    source_index: Path | None = None,
    val_source_index: Path | None = None,
    samples_per_slice: int = 5,
    max_anomaly_samples: int = 3,
    seed: int = 20261203,
    mode: str = "sft",
    require_channel: bool = False,
    check_image_files: bool = False,
    auto_shard_rows: int = 0,
    max_rows: int = 0,
    prep_workers: int = 0,
) -> dict[str, Any]:
    """Single-pass index + full multi-core deterministic scan + per-slice sample packs."""
    t0 = time.monotonic()
    reject_symlink_chain(prep_dir)
    if not dataset.is_file():
        raise FileNotFoundError(f"Dataset not found: {dataset}")
    if val_dataset is not None and not val_dataset.is_file():
        raise FileNotFoundError(f"Validation dataset not found: {val_dataset}")
    if source_index is not None and not source_index.is_file():
        raise FileNotFoundError(f"Source index not found: {source_index}")

    prep_dir.mkdir(parents=True, exist_ok=True)
    offsets_path = prep_dir / "row_offsets.bin"
    meta_path = prep_dir / "row_meta.jsonl"

    val_fp = _scan_val_fingerprints(val_dataset, val_source_index) if val_dataset else None

    hasher = hashlib.sha256()
    reached_eof = True
    rows_scanned = 0
    malformed_lines: list[int] = []

    slice_rows: dict[str, list[dict[str, Any]]] = defaultdict(list)
    global_p0: Counter[str] = Counter()
    global_p1: Counter[str] = Counter()
    global_audit_bucket: Counter[str] = Counter()
    global_audit_rules: Counter[str] = Counter()
    global_signals: Counter[str] = Counter()
    seen_exact_row_hashes: set[str] = set()
    dup_exact_rows = 0

    overlap = {
        "val_checked": bool(val_fp),
        "val_rows": val_fp["val_rows"] if val_fp else 0,
        "val_sha256": val_fp["val_sha256"] if val_fp else None,
        "exact_first_user_hits": 0,
        "exact_all_user_hits": 0,
        "source_id_hits": 0,
        "task_group_hits": 0,
        "sample_hit_rows": [],
    }

    ds_bytes = dataset.stat().st_size
    if prep_workers <= 0:
        eff_prep_workers = min(12, max(1, os.cpu_count() or 4)) if ds_bytes >= 2 * 1024 * 1024 else 1
    else:
        eff_prep_workers = max(1, prep_workers)

    def _consume_batch_results(
        results: list[tuple[int, bool, str | None, str | None, str | None, str, str, dict[str, Any] | None]],
        mf_handle: Any,
    ) -> None:
        nonlocal dup_exact_rows
        for row_idx, is_malformed, row_h, fh, ah, sid_val, tg_val, meta_rec in results:
            if is_malformed or meta_rec is None:
                malformed_lines.append(row_idx)
                continue
            if row_h is not None:
                if row_h in seen_exact_row_hashes:
                    dup_exact_rows += 1
                    if "exact_duplicate_row" not in meta_rec["p1"]:
                        meta_rec["p1"].append("exact_duplicate_row")
                        meta_rec["p1"].sort()
                else:
                    seen_exact_row_hashes.add(row_h)

            if val_fp is not None:
                hit = False
                if fh and fh in val_fp["first_u"]:
                    overlap["exact_first_user_hits"] += 1
                    hit = True
                if ah and ah in val_fp["all_u"]:
                    overlap["exact_all_user_hits"] += 1
                    hit = True
                if sid_val and sid_val in val_fp["source_ids"]:
                    overlap["source_id_hits"] += 1
                    hit = True
                if tg_val and tg_val in val_fp["task_groups"]:
                    overlap["task_group_hits"] += 1
                    hit = True
                if hit and len(overlap["sample_hit_rows"]) < 20:
                    overlap["sample_hit_rows"].append(row_idx)

            mf_handle.write(json.dumps(meta_rec, ensure_ascii=False, separators=(",", ":")) + "\n")
            s_id = meta_rec["slice"]
            slice_rows[s_id].append(meta_rec)
            global_audit_bucket[meta_rec["audit_bucket"]] += 1
            for c in meta_rec["p0"]:
                global_p0[c] += 1
            for c in meta_rec["p1"]:
                global_p1[c] += 1
            for r in meta_rec["audit_rules"]:
                global_audit_rules[r] += 1
            for sig in meta_rec["signals"]:
                global_signals[sig] += 1

    src_f = source_index.open("r", encoding="utf-8") if source_index else None
    batch_size = 128
    try:
        with dataset.open("rb") as f, offsets_path.open("wb") as off_f, meta_path.open("w", encoding="utf-8") as mf:
            if eff_prep_workers == 1:
                cur_batch: list[tuple[int, bytes, str]] = []
                while True:
                    offset = f.tell()
                    raw = f.readline()
                    if not raw:
                        break
                    if max_rows and rows_scanned >= max_rows:
                        reached_eof = False
                        break
                    hasher.update(raw)
                    if not raw.strip():
                        continue
                    row_idx = rows_scanned
                    rows_scanned += 1
                    off_f.write(struct.pack("<Q", offset))
                    sline = src_f.readline() if src_f is not None else ""
                    cur_batch.append((row_idx, raw, sline))
                    if len(cur_batch) >= batch_size:
                        _consume_batch_results(_analyze_batch(cur_batch, mode, require_channel, check_image_files), mf)
                        cur_batch = []
                if cur_batch:
                    _consume_batch_results(_analyze_batch(cur_batch, mode, require_channel, check_image_files), mf)
            else:
                from collections import deque
                pending: deque[Any] = deque()
                max_inflight = eff_prep_workers * 3
                cur_batch = []
                with ProcessPoolExecutor(max_workers=eff_prep_workers) as pool:
                    while True:
                        offset = f.tell()
                        raw = f.readline()
                        if not raw:
                            break
                        if max_rows and rows_scanned >= max_rows:
                            reached_eof = False
                            break
                        hasher.update(raw)
                        if not raw.strip():
                            continue
                        row_idx = rows_scanned
                        rows_scanned += 1
                        off_f.write(struct.pack("<Q", offset))
                        sline = src_f.readline() if src_f is not None else ""
                        cur_batch.append((row_idx, raw, sline))
                        if len(cur_batch) >= batch_size:
                            pending.append(pool.submit(_analyze_batch, cur_batch, mode, require_channel, check_image_files))
                            cur_batch = []
                            if len(pending) >= max_inflight:
                                _consume_batch_results(pending.popleft().result(), mf)
                    if cur_batch:
                        pending.append(pool.submit(_analyze_batch, cur_batch, mode, require_channel, check_image_files))
                    while pending:
                        _consume_batch_results(pending.popleft().result(), mf)
    finally:
        if src_f is not None:
            src_f.close()

    # Optional auto-sharding when there is only 1 giant slice
    if auto_shard_rows > 0 and len(slice_rows) == 1:
        only_key = next(iter(slice_rows))
        all_items = slice_rows[only_key]
        if len(all_items) > auto_shard_rows:
            new_slice_rows: dict[str, list[dict[str, Any]]] = {}
            for idx_start in range(0, len(all_items), auto_shard_rows):
                shard_idx = (idx_start // auto_shard_rows) + 1
                sk = f"{only_key}_shard{shard_idx:02d}"
                new_slice_rows[sk] = all_items[idx_start:idx_start + auto_shard_rows]
            slice_rows = new_slice_rows

    total_sup_chars = sum(r["sup_chars"] for items in slice_rows.values() for r in items) or 1
    slices_summary: list[dict[str, Any]] = []
    rng = random.Random(seed)

    for s_id in sorted(slice_rows.keys()):
        items = slice_rows[s_id]
        n = len(items)
        s_dir = prep_dir / "slices" / s_id
        s_dir.mkdir(parents=True, exist_ok=True)

        sup_list = sorted(r["sup_chars"] for r in items)
        thk_list = sorted(r["max_thk_chars"] for r in items)
        s_sup_sum = sum(sup_list)
        empty_only_rows = sum(1 for r in items if r["empty_thk_turns"] > 0 and r["nonempty_thk_turns"] == 0)
        img_rows = sum(1 for r in items if r["n_imgs"] > 0)

        # Recompute per-slice counters if auto-sharded
        p0_c: Counter[str] = Counter()
        p1_c: Counter[str] = Counter()
        aud_b_c: Counter[str] = Counter()
        aud_r_c: Counter[str] = Counter()
        sig_c: Counter[str] = Counter()
        mod_c: Counter[str] = Counter()
        tail_c: Counter[str] = Counter()
        flag_ex: dict[str, list[int]] = defaultdict(list)

        for r in items:
            mod_c[r["model"] or "(unknown)"] += 1
            tail_c[f"{r['last_role']}|loss={r['last_loss']}"] += 1
            aud_b_c[r["audit_bucket"]] += 1
            for c in r["p0"]:
                p0_c[c] += 1
                if len(flag_ex[f"p0:{c}"]) < 15:
                    flag_ex[f"p0:{c}"].append(r["row"])
            for c in r["p1"]:
                p1_c[c] += 1
                if len(flag_ex[f"p1:{c}"]) < 15:
                    flag_ex[f"p1:{c}"].append(r["row"])
            for c in r["audit_rules"]:
                aud_r_c[c] += 1
                if len(flag_ex[f"audit:{c}"]) < 15:
                    flag_ex[f"audit:{c}"].append(r["row"])
            for c in r["signals"]:
                sig_c[c] += 1
                if len(flag_ex[f"sig:{c}"]) < 15:
                    flag_ex[f"sig:{c}"].append(r["row"])

        # Stratified sample selection (random + min_sup + max_thk + distinct flagged anomalies)
        selected: list[tuple[str, dict[str, Any]]] = []
        used_rows: set[int] = set()

        def _pick(tag: str, rec: dict[str, Any]) -> None:
            if rec["row"] not in used_rows:
                used_rows.add(rec["row"])
                selected.append((tag, rec))

        by_sup = sorted(items, key=lambda r: (r["sup_chars"], r["row"]))
        by_thk = sorted(items, key=lambda r: (-r["max_thk_chars"], r["row"]))
        if by_sup:
            _pick("min_sup", by_sup[0])
        if by_thk:
            _pick("max_thk", by_thk[0])

        # Distinct anomaly representatives (prioritize P0 > audit_rules > signals > P1)
        anomaly_candidates: list[tuple[int, str, dict[str, Any]]] = []
        seen_flag_types: set[str] = set()
        for r in items:
            if r["p0"] and r["p0"][0] not in seen_flag_types:
                seen_flag_types.add(r["p0"][0])
                anomaly_candidates.append((0, f"p0:{r['p0'][0]}", r))
            elif r["audit_rules"] and r["audit_rules"][0] not in seen_flag_types:
                seen_flag_types.add(r["audit_rules"][0])
                anomaly_candidates.append((1, f"audit:{r['audit_rules'][0]}", r))
            elif r["signals"] and r["signals"][0] not in seen_flag_types:
                seen_flag_types.add(r["signals"][0])
                anomaly_candidates.append((2, f"sig:{r['signals'][0]}", r))
            elif r["p1"] and r["p1"][0] not in seen_flag_types:
                seen_flag_types.add(r["p1"][0])
                anomaly_candidates.append((3, f"p1:{r['p1'][0]}", r))
        anomaly_candidates.sort(key=lambda x: (x[0], x[2]["row"]))
        for _, atag, rec in anomaly_candidates[:max_anomaly_samples]:
            _pick(atag, rec)

        pool = [r for r in items if r["row"] not in used_rows]
        k_rand = min(samples_per_slice, len(pool))
        for j, rec in enumerate(rng.sample(pool, k_rand), 1):
            _pick(f"rand{j}", rec)

        # Seek ONLY the selected rows in O(1) to render samples_digest.md
        digest_chunks = [
            f"# Stratified Semantic Sample Digest — Slice `{s_id}`",
            "",
            f"- Dataset (read-only): `{dataset}`",
            f"- Slice rows: `{n}` ({round(100.0 * s_sup_sum / total_sup_chars, 2)}% of total supervised chars)",
            f"- Selected samples: `{len(selected)}` (stratified: min_sup, max_thk, flagged anomalies, seeded random)",
            "- Note: Any truncated preview is marked `[explicit_preview_truncation: ...]`. Use `data_qa_tools.py fetch --prep-dir <prep_dir> --rows <id>` to inspect full turns in <5ms.",
            "",
        ]
        for tag, rec in selected:
            off = _load_offset(offsets_path, rec["row"])
            full_row = _read_row_at_offset(dataset, off)
            digest_chunks.append(_render_row_digest(rec["row"], tag, full_row, rec))
        _atomic_write_text(s_dir / "samples_digest.md", "\n".join(digest_chunks))

        slice_stats = sanitize_obj_for_receipt({
            "v": 1,
            "slice_id": s_id,
            "raw_slice": items[0]["raw_slice"],
            "canon_channel": items[0]["canon_channel"],
            "rows": n,
            "supervised_chars_total": s_sup_sum,
            "supervised_chars_share_pct": round(100.0 * s_sup_sum / total_sup_chars, 2),
            "sup_chars_quantiles": {
                "min": sup_list[0],
                "p50": _percentile(sup_list, 0.50),
                "p90": _percentile(sup_list, 0.90),
                "p99": _percentile(sup_list, 0.99),
                "max": sup_list[-1],
            },
            "max_think_chars_quantiles": {
                "p50": _percentile(thk_list, 0.50),
                "p90": _percentile(thk_list, 0.90),
                "p99": _percentile(thk_list, 0.99),
                "max": thk_list[-1],
            },
            "empty_think_only_rows": empty_only_rows,
            "empty_think_only_pct": round(100.0 * empty_only_rows / max(1, n), 2),
            "rows_with_images": img_rows,
            "top_models": mod_c.most_common(12),
            "tail_role_loss_counts": dict(tail_c),
            "p0_defect_counts": dict(p0_c),
            "p1_defect_counts": dict(p1_c),
            "audit_bucket_counts": dict(aud_b_c),
            "audit_rule_counts": dict(aud_r_c),
            "semantic_signal_counts": dict(sig_c),
            "sample_row_ids_by_flag": dict(flag_ex),
            "digest_selected_rows": [{"tag": tag, "row": rec["row"]} for tag, rec in selected],
        })
        _atomic_write_text(s_dir / "slice_stats.json", dump_canonical_json(slice_stats))
        slices_summary.append({
            "slice_id": s_id,
            "raw_slice": items[0]["raw_slice"],
            "canon_channel": items[0]["canon_channel"],
            "rows": n,
            "supervised_chars_share_pct": slice_stats["supervised_chars_share_pct"],
            "p0_total": sum(p0_c.values()),
            "p1_total": sum(p1_c.values()),
            "audit_drop": aud_b_c.get("drop", 0),
            "audit_clean_needed": aud_b_c.get("clean_needed", 0),
            "slice_dir": str(s_dir),
        })

    stream_sha = hasher.hexdigest()
    manifest = sanitize_obj_for_receipt({
        "v": 1,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "dataset_path": str(dataset.resolve()),
        "val_dataset_path": str(val_dataset.resolve()) if val_dataset else None,
        "source_index_path": str(source_index.resolve()) if source_index else None,
        "prep_dir": str(prep_dir.resolve()),
        "input_sha256": stream_sha if (reached_eof and rows_scanned > 0 and not malformed_lines) else None,
        "scanned_stream_sha256": stream_sha,
        "reached_eof": reached_eof,
        "rows_scanned": rows_scanned,
        "malformed_lines": malformed_lines[:20],
        "malformed_count": len(malformed_lines),
        "exact_duplicate_rows": dup_exact_rows,
        "val_overlap": overlap,
        "global_p0_counts": dict(global_p0),
        "global_p1_counts": dict(global_p1),
        "global_audit_bucket_counts": dict(global_audit_bucket),
        "global_audit_rule_counts": dict(global_audit_rules),
        "global_semantic_signal_counts": dict(global_signals),
        "slices": slices_summary,
        "elapsed_s": round(time.monotonic() - t0, 2),
    })
    _atomic_write_text(prep_dir / "prep_manifest.json", dump_canonical_json(manifest))
    return manifest


def cmd_fetch(args: argparse.Namespace) -> int:
    prep_dir = args.prep_dir.resolve()
    manifest = json.loads((prep_dir / "prep_manifest.json").read_text(encoding="utf-8"))
    dataset_path = Path(manifest["dataset_path"])
    offsets_path = prep_dir / "row_offsets.bin"
    row_ids = [int(x.strip()) for x in args.rows.split(",") if x.strip()]
    out_blocks: list[str] = []

    for r_idx in row_ids:
        off = _load_offset(offsets_path, r_idx)
        row = _read_row_at_offset(dataset_path, off)
        msgs = row.get("messages") or []
        out_blocks.append(f"=== ROW {r_idx} | n_msgs={len(msgs)} | imgs={len(row.get('images') or [])} ===")
        if args.mode == "raw":
            raw_s = json.dumps(row, ensure_ascii=False, indent=2)
            out_blocks.append(format_preview(raw_s, args.max_chars))
            continue

        turn_indices = list(range(len(msgs)))
        if args.turns:
            wanted = set()
            for part in args.turns.split(","):
                part = part.strip()
                if not part:
                    continue
                idx = int(part)
                if idx < 0:
                    idx = len(msgs) + idx
                if 0 <= idx < len(msgs):
                    wanted.add(idx)
            turn_indices = sorted(wanted)
        elif args.mode == "summary" and len(msgs) > 10:
            turn_indices = [0, 1, 2, 3, 4, len(msgs) - 4, len(msgs) - 3, len(msgs) - 2, len(msgs) - 1]
            turn_indices = sorted(set(i for i in turn_indices if 0 <= i < len(msgs)))

        for i in turn_indices:
            m = msgs[i]
            if not isinstance(m, dict):
                continue
            role = m.get("role")
            loss = m.get("loss")
            c = str(m.get("content") or "")
            preview = format_preview(c, args.max_chars, tail_chars=min(300, args.max_chars // 4))
            out_blocks.append(f"--- M[{i}] role={role} loss={loss} chars={len(c)} ---\n{preview}")
    print("\n".join(out_blocks))
    return 0


def cmd_query(args: argparse.Namespace) -> int:
    prep_dir = args.prep_dir.resolve()
    manifest = json.loads((prep_dir / "prep_manifest.json").read_text(encoding="utf-8"))
    dataset_path = Path(manifest["dataset_path"])
    offsets_path = prep_dir / "row_offsets.bin"
    meta_path = prep_dir / "row_meta.jsonl"

    rx = re.compile(args.regex, re.I) if args.regex else None
    matched: list[dict[str, Any]] = []
    total_candidates = 0
    regex_scanned = 0

    with meta_path.open("r", encoding="utf-8") as mf:
        for line in mf:
            if not line.strip():
                continue
            m = json.loads(line)
            if args.slice and m.get("slice") != args.slice:
                continue
            if args.model and args.model.lower() not in str(m.get("model") or "").lower():
                continue
            if args.ends_role and m.get("last_role") != args.ends_role:
                continue
            if args.flag:
                all_flags = set(m.get("p0") or []) | set(m.get("p1") or []) | set(m.get("audit_rules") or []) | set(m.get("signals") or [])
                if args.flag not in all_flags:
                    continue
            if args.min_think_chars and int(m.get("max_thk_chars") or 0) < args.min_think_chars:
                continue
            total_candidates += 1

            if rx is not None:
                if args.max_scan and regex_scanned >= args.max_scan:
                    continue
                regex_scanned += 1
                off = _load_offset(offsets_path, int(m["row"]))
                row = _read_row_at_offset(dataset_path, off)
                blob = "\n".join(str(x.get("content") or "") for x in (row.get("messages") or []) if isinstance(x, dict))
                hit = rx.search(blob)
                if not hit:
                    continue
                start = max(0, hit.start() - 60)
                end = min(len(blob), hit.end() + 80)
                snip, _ = redact_text_if_secret(blob[start:end].replace("\n", " "))
                m = {**m, "match_snippet": snip}

            if len(matched) < args.limit:
                matched.append(m)

    result = sanitize_obj_for_receipt({
        "slice": args.slice,
        "flag": args.flag,
        "regex": args.regex,
        "total_candidates": total_candidates,
        "regex_scanned": regex_scanned if rx is not None else 0,
        "returned": len(matched),
        "rows": matched,
    })
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


def cmd_stats(args: argparse.Namespace) -> int:
    manifest = json.loads((args.prep_dir.resolve() / "prep_manifest.json").read_text(encoding="utf-8"))
    summary = {
        "dataset_path": manifest["dataset_path"],
        "rows_scanned": manifest["rows_scanned"],
        "reached_eof": manifest["reached_eof"],
        "input_sha256": manifest["input_sha256"],
        "val_overlap": manifest["val_overlap"],
        "global_p0_counts": manifest["global_p0_counts"],
        "global_p1_counts": manifest["global_p1_counts"],
        "global_audit_bucket_counts": manifest["global_audit_bucket_counts"],
        "global_audit_rule_counts": manifest["global_audit_rule_counts"],
        "global_semantic_signal_counts": manifest["global_semantic_signal_counts"],
        "slices": [
            {k: s[k] for k in ("slice_id", "rows", "supervised_chars_share_pct", "p0_total", "p1_total", "audit_drop", "audit_clean_needed")}
            for s in manifest["slices"]
        ],
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_prep = sub.add_parser("prep", help="Single-pass index + deterministic scan + per-slice sample packs.")
    p_prep.add_argument("--dataset", type=Path, required=True)
    p_prep.add_argument("--prep-dir", type=Path, required=True)
    p_prep.add_argument("--val-dataset", type=Path, default=None)
    p_prep.add_argument("--source-index", type=Path, default=None)
    p_prep.add_argument("--val-source-index", type=Path, default=None)
    p_prep.add_argument("--samples-per-slice", type=int, default=5)
    p_prep.add_argument("--max-anomaly-samples", type=int, default=3)
    p_prep.add_argument("--seed", type=int, default=20261203)
    p_prep.add_argument("--mode", choices=["sft", "dpo", "grpo"], default="sft")
    p_prep.add_argument("--require-channel", action="store_true")
    p_prep.add_argument("--check-image-files", action="store_true")
    p_prep.add_argument("--auto-shard-rows", type=int, default=0)
    p_prep.add_argument("--max-rows", type=int, default=0)

    p_fetch = sub.add_parser("fetch", help="O(1) seek and inspect specific rows safely.")
    p_fetch.add_argument("--prep-dir", type=Path, required=True)
    p_fetch.add_argument("--rows", required=True, help="Comma-separated 0-based row indices.")
    p_fetch.add_argument("--mode", choices=["summary", "turns", "raw"], default="summary")
    p_fetch.add_argument("--turns", default="", help="Optional comma-separated turn indices (supports negative like -1,-2).")
    p_fetch.add_argument("--max-chars", type=int, default=2000)

    p_q = sub.add_parser("query", help="Fast slice/flag/model/regex query using prep index.")
    p_q.add_argument("--prep-dir", type=Path, required=True)
    p_q.add_argument("--slice", default="")
    p_q.add_argument("--flag", default="")
    p_q.add_argument("--model", default="")
    p_q.add_argument("--ends-role", default="")
    p_q.add_argument("--min-think-chars", type=int, default=0)
    p_q.add_argument("--regex", default="")
    p_q.add_argument("--max-scan", type=int, default=500)
    p_q.add_argument("--limit", type=int, default=20)

    p_st = sub.add_parser("stats", help="Print compact cross-slice summary from prep_manifest.json.")
    p_st.add_argument("--prep-dir", type=Path, required=True)

    args = ap.parse_args(argv)
    try:
        if args.cmd == "prep":
            manifest = run_prep(
                dataset=args.dataset,
                prep_dir=args.prep_dir,
                val_dataset=args.val_dataset,
                source_index=args.source_index,
                val_source_index=args.val_source_index,
                samples_per_slice=args.samples_per_slice,
                max_anomaly_samples=args.max_anomaly_samples,
                seed=args.seed,
                mode=args.mode,
                require_channel=args.require_channel,
                check_image_files=args.check_image_files,
                auto_shard_rows=args.auto_shard_rows,
                max_rows=args.max_rows,
            )
            print(json.dumps({
                "status": "PREP_OK",
                "rows_scanned": manifest["rows_scanned"],
                "reached_eof": manifest["reached_eof"],
                "input_sha256": manifest["input_sha256"],
                "slices": len(manifest["slices"]),
                "elapsed_s": manifest["elapsed_s"],
                "prep_manifest": str(args.prep_dir.resolve() / "prep_manifest.json"),
            }, ensure_ascii=False, separators=(",", ":")))
            return 0
        if args.cmd == "fetch":
            return cmd_fetch(args)
        if args.cmd == "query":
            return cmd_query(args)
        if args.cmd == "stats":
            return cmd_stats(args)
        return 2
    except (OSError, ValueError, IndexError, RuntimeError, json.JSONDecodeError) as exc:
        print(json.dumps({"status": "DATA_QA_TOOLS_ERROR", "error": f"{type(exc).__name__}: {exc}"}, ensure_ascii=False), file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
