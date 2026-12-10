#!/usr/bin/env python3
"""Eval-Platform Returned-Sample Deep Audit & Targeted Data-Spec Module (RSI v1.1).

Turns any eval-platform returned JSONL (typically 20 real evaluation rows with
3-arm SSE streams: ours / submit_top / sota + dual 5-dimension judge verdicts)
into a reusable two-stage diagnostic:

  Stage 1 (0-token, deterministic):
    - Dual-protocol parser (OpenAI /v1/chat/completions + Anthropic /v1/messages)
    - Serving & training health radar (errors, truncations, `(no content)` leaks,
      empty / reasoning-only replies, repetition loops, undeclared tools, bad JSON)
    - Exact `is_reverse`-corrected 5-dimension judge matrices (vs submit_top & vs SOTA)
    - Per-channel x protocol x SOTA-model breakdowns + parallel-tool & reasoning stats
    - Zero-leakage canonical task fingerprints (`forbidden_keys.json`, do_not_train=true)
    - Sanitized 3-arm forensic dossier (`case_dossiers.md`, headers/credentials stripped)

  Stage 2 (optional `--deep-review deepseek|kimi|codex`, isolated sandbox):
    - Dispatches a read-only/isolated reviewer worker
      over ONLY the sanitized dossier + JSON summary (never raw transport headers)
    - Outputs `deep_review.json` + `DEEP_REVIEW.md` with per-case win/loss autopsy,
      `strengths_to_preserve`, training/serving verdict, and benchmark-clean
      `targeted_data_specs` (`do_not_copy_benchmark_prompt: true`).

Zero third-party dependencies (Python 3.10+ stdlib only).
Exit codes: 0 ok, 2 invalid input or hard serving error, 3 incomplete/review failed,
            4 flagged_review (serving/health warnings), 5 timeout.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import shutil
import statistics
import sys
import time
from typing import Any

RSI_DIR = Path(__file__).resolve().parent
REPO_ROOT = RSI_DIR.parent
if str(RSI_DIR) not in sys.path:
    sys.path.insert(0, str(RSI_DIR))

from audit_rules import (  # noqa: E402
    detect_credential_severity,
    detect_verbatim_repetition,
    parse_declared_tool_names,
)
from contract import (  # noqa: E402
    canonical_task_keys,
    dump_canonical_json,
    sha256_file,
)
from data_qa_harness import (  # noqa: E402
    PROVIDER_DEFAULTS,
    _parse_claude_session_output,
    _run_subprocess_bounded,
    run_provider_preflight,
)
from data_qa_tools import (  # noqa: E402
    redact_text_if_secret,
    reject_symlink_chain,
    sanitize_obj_for_receipt,
)

DEFAULT_CODEX_LAUNCHER = Path(
    os.environ.get("RETURN_AUDIT_ALT_LAUNCHER", str(REPO_ROOT / "scripts" / "alt-reviewer"))
)
DEFAULT_CEPH_LOGS_ROOT = Path(
    os.environ.get("POSTTRAIN_RETURN_LOGS_ROOT", str(REPO_ROOT / "runtime" / "return_logs"))
)
JUDGE_DIMS: tuple[str, ...] = (
    "correctness",
    "completeness",
    "helpfulness",
    "instruction_following",
    "context_coherence",
)
_WINDOWS_PATH_RE = re.compile(r"(?:[A-Za-z]:\\|win32|C:/Users/)")
_TRANSIENT_ERR_MARKERS = (
    "socket connection was closed unexpectedly",
    "econnreset",
    "etimedout",
    "502 bad gateway",
    "503 service",
    "504 gateway",
    "api error: 500",
    "api error: 502",
    "api error: 503",
    "api error: 504",
    "overloaded_error",
)


def _atomic_write_text(path: Path, text: str) -> None:
    reject_symlink_chain(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f".{path.name}.{os.getpid()}.tmp"
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def _write_immutable_receipt(path: Path, doc: dict[str, Any]) -> None:
    reject_symlink_chain(path)
    text = dump_canonical_json(sanitize_obj_for_receipt(doc))
    if path.exists():
        if path.read_text(encoding="utf-8") == text:
            return
        raise RuntimeError(f"Refusing to overwrite different return_audit receipt: {path}")
    _atomic_write_text(path, text)


def _safe_str_id(raw_id: Any, idx: int) -> tuple[str, bool]:
    s = str(raw_id or f"row_{idx:03d}")
    if detect_credential_severity(s) is not None:
        return f"redacted_case_{idx:04d}", True
    return s, False


def _redact(text: str) -> str:
    res = redact_text_if_secret(text or "")
    return res[0] if isinstance(res, tuple) else str(res)


def _bounded_preview(text: str, max_chars: int) -> str:
    clean = _redact(text)
    if len(clean) <= max_chars:
        return clean
    return (
        clean[:max_chars].rstrip()
        + f"\n[explicit_preview_truncation: original_chars={len(clean)}, shown_chars={max_chars}, preview_only=true]"
    )


# ---------------------------------------------------------------------------
# 1. Unified Dual-Protocol SSE / JSON Response Parser (OpenAI + Anthropic)
# ---------------------------------------------------------------------------


def parse_stream_response(
    resp_obj: Any,
    *,
    declared_tools: set[str] | None = None,
) -> dict[str, Any]:
    """Parse OpenAI /v1/chat/completions OR Anthropic /v1/messages SSE/JSON payloads."""
    empty: dict[str, Any] = {
        "present": False,
        "protocol": "absent",
        "models": [],
        "finish_reason": None,
        "error": None,
        "elapsed_s": None,
        "usage": {},
        "reasoning_chars": 0,
        "content_chars": 0,
        "tool_calls_count": 0,
        "tool_calls": [],
        "tool_call_names": [],
        "is_error": False,
        "is_length_cut": False,
        "is_empty_response": False,
        "is_reasoning_only_zero_credit": False,
        "has_no_content_leak": False,
        "has_repetition_loop": False,
        "repetition_detail": None,
        "undeclared_tools": [],
        "invalid_tool_json_count": 0,
        "is_parallel_tool_call": False,
        "reasoning_text": "",
        "content_text": "",
    }
    if not resp_obj:
        return empty

    obj_in = resp_obj
    if isinstance(obj_in, str):
        stripped = obj_in.strip()
        if not stripped:
            return empty
        try:
            obj_in = json.loads(stripped)
        except json.JSONDecodeError:
            obj_in = [stripped]

    top_error = obj_in.get("error") if isinstance(obj_in, dict) else None
    elapsed = obj_in.get("elapsed") if isinstance(obj_in, dict) else None
    chunks = obj_in.get("response") if isinstance(obj_in, dict) and "response" in obj_in else obj_in
    if isinstance(chunks, str):
        try:
            chunks = json.loads(chunks)
        except json.JSONDecodeError:
            chunks = [chunks]
    if isinstance(chunks, dict):
        chunks = [json.dumps(chunks, ensure_ascii=False)]
    if not isinstance(chunks, list):
        res = dict(empty)
        res["present"] = True
        res["error"] = str(top_error or f"unexpected_response_type:{type(chunks).__name__}")
        res["is_error"] = True
        return res

    protocol = "unknown"
    models: Counter[str] = Counter()
    r_parts: list[str] = []
    c_parts: list[str] = []
    # OpenAI tool_calls keyed by index; Anthropic tool_use blocks keyed by block index
    oai_tcs: dict[int, dict[str, Any]] = {}
    ant_blocks: dict[int, dict[str, Any]] = {}
    nonstream_tcs: list[dict[str, Any]] = []
    finish_reason: str | None = None
    usage: dict[str, Any] = {}
    stream_errors: list[str] = []

    for raw in chunks:
        if isinstance(raw, dict):
            lines = [json.dumps(raw, ensure_ascii=False)]
        elif isinstance(raw, str):
            lines = raw.splitlines()
        else:
            continue
        for sub in lines:
            s = sub.strip()
            if not s or s.startswith("event:"):
                continue
            if s.startswith("data:"):
                s = s[5:].strip()
            if not s or s == "[DONE]":
                continue
            try:
                ev = json.loads(s)
            except json.JSONDecodeError:
                continue
            if not isinstance(ev, dict):
                continue

            if ev.get("error") and "choices" not in ev and ev.get("type") != "message_start":
                stream_errors.append(str(ev["error"])[:240])
                continue

            # --- OpenAI /v1/chat/completions ---
            if "choices" in ev or ev.get("object") in ("chat.completion", "chat.completion.chunk"):
                protocol = "openai"
                if ev.get("model"):
                    models[str(ev["model"])] += 1
                if isinstance(ev.get("usage"), dict) and ev["usage"]:
                    usage = dict(ev["usage"])
                for ch in ev.get("choices") or []:
                    if not isinstance(ch, dict):
                        continue
                    if ch.get("finish_reason"):
                        finish_reason = str(ch["finish_reason"])
                    d = ch.get("delta") if isinstance(ch.get("delta"), dict) else ch.get("message")
                    if not isinstance(d, dict):
                        continue
                    if d.get("reasoning") is not None:
                        r_parts.append(str(d["reasoning"]))
                    if d.get("reasoning_content") is not None:
                        r_parts.append(str(d["reasoning_content"]))
                    if d.get("content") is not None:
                        c_parts.append(str(d["content"]))
                    for tc in d.get("tool_calls") or []:
                        if not isinstance(tc, dict):
                            continue
                        idx = int(tc.get("index", len(oai_tcs)))
                        cur = oai_tcs.setdefault(idx, {"id": "", "name": "", "args_parts": []})
                        if tc.get("id"):
                            cur["id"] = str(tc["id"])
                        fn = tc.get("function") or {}
                        if isinstance(fn, dict):
                            if fn.get("name"):
                                cur["name"] += str(fn["name"])
                            if fn.get("arguments") is not None:
                                cur["args_parts"].append(str(fn["arguments"]))
                continue

            # --- Anthropic /v1/messages SSE ---
            ev_type = ev.get("type")
            if ev_type == "message_start":
                protocol = "anthropic"
                msg = ev.get("message") or {}
                if isinstance(msg, dict):
                    if msg.get("model"):
                        models[str(msg["model"])] += 1
                    if isinstance(msg.get("usage"), dict):
                        usage.update(msg["usage"])
            elif ev_type == "content_block_start":
                protocol = "anthropic"
                bidx = int(ev.get("index", len(ant_blocks)))
                cb = ev.get("content_block") or {}
                if isinstance(cb, dict):
                    btype = cb.get("type")
                    if btype == "tool_use":
                        ant_blocks[bidx] = {
                            "type": "tool_use",
                            "id": str(cb.get("id") or ""),
                            "name": str(cb.get("name") or ""),
                            "input_obj": cb.get("input") if isinstance(cb.get("input"), dict) and cb.get("input") else None,
                            "args_parts": [],
                        }
                    elif btype == "thinking" and cb.get("thinking"):
                        r_parts.append(str(cb["thinking"]))
                    elif btype == "text" and cb.get("text"):
                        c_parts.append(str(cb["text"]))
            elif ev_type == "content_block_delta":
                protocol = "anthropic"
                bidx = int(ev.get("index", 0))
                d = ev.get("delta") or {}
                if isinstance(d, dict):
                    dtype = d.get("type")
                    if dtype == "thinking_delta" and d.get("thinking"):
                        r_parts.append(str(d["thinking"]))
                    elif dtype == "text_delta" and d.get("text"):
                        c_parts.append(str(d["text"]))
                    elif dtype == "input_json_delta" and d.get("partial_json") is not None:
                        blk = ant_blocks.setdefault(bidx, {"type": "tool_use", "id": "", "name": "", "input_obj": None, "args_parts": []})
                        blk["args_parts"].append(str(d["partial_json"]))
            elif ev_type == "message_delta":
                protocol = "anthropic"
                d = ev.get("delta") or {}
                if isinstance(d, dict) and d.get("stop_reason"):
                    finish_reason = str(d["stop_reason"])
                if isinstance(ev.get("usage"), dict):
                    usage.update(ev["usage"])
            elif ev_type == "error":
                protocol = "anthropic"
                stream_errors.append(str(ev.get("error") or ev)[:240])
            # --- Non-streaming Anthropic message object ---
            elif ev.get("role") == "assistant" and isinstance(ev.get("content"), list):
                protocol = "anthropic"
                if ev.get("model"):
                    models[str(ev["model"])] += 1
                if ev.get("stop_reason"):
                    finish_reason = str(ev["stop_reason"])
                if isinstance(ev.get("usage"), dict):
                    usage.update(ev["usage"])
                for blk in ev["content"]:
                    if not isinstance(blk, dict):
                        continue
                    bt = blk.get("type")
                    if bt == "thinking" and blk.get("thinking"):
                        r_parts.append(str(blk["thinking"]))
                    elif bt == "text" and blk.get("text"):
                        c_parts.append(str(blk["text"]))
                    elif bt == "tool_use":
                        nonstream_tcs.append({
                            "id": str(blk.get("id") or ""),
                            "name": str(blk.get("name") or ""),
                            "args_raw": json.dumps(blk.get("input") or {}, ensure_ascii=False),
                        })

    # Assemble tool calls cleanly
    assembled_tcs: list[dict[str, Any]] = []
    for _, v in sorted(oai_tcs.items()):
        assembled_tcs.append({"id": v["id"], "name": v["name"], "args_raw": "".join(v["args_parts"])})
    for _, v in sorted(ant_blocks.items()):
        if v.get("type") == "tool_use":
            raw_args = "".join(v["args_parts"])
            if not raw_args and v.get("input_obj") is not None:
                raw_args = json.dumps(v["input_obj"], ensure_ascii=False)
            elif not raw_args:
                raw_args = "{}"
            assembled_tcs.append({"id": v["id"], "name": v["name"], "args_raw": raw_args})
    assembled_tcs.extend(nonstream_tcs)

    tool_calls_out: list[dict[str, Any]] = []
    invalid_json_count = 0
    undeclared_tools: list[str] = []
    for tc in assembled_tcs:
        name = tc["name"].strip()
        raw_args = tc["args_raw"]
        args_valid = True
        if raw_args.strip():
            try:
                parsed_args = json.loads(raw_args)
                if not isinstance(parsed_args, dict):
                    args_valid = False
            except json.JSONDecodeError:
                args_valid = False
        else:
            # Empty string arguments on OpenAI tool_calls can be valid only if tool takes no params; treat empty string as {}
            args_valid = True
        if not args_valid:
            invalid_json_count += 1
        if declared_tools is not None and name and name not in declared_tools and name not in undeclared_tools:
            undeclared_tools.append(name)
        tool_calls_out.append({
            "name": name,
            "args_chars": len(raw_args),
            "args_valid_json": args_valid,
            "args_preview": _bounded_preview(raw_args, 600),
        })

    r_txt = "".join(r_parts)
    c_txt = "".join(c_parts)
    err_str = str(top_error) if top_error else ("; ".join(stream_errors) if stream_errors else None)
    is_err = bool(err_str) or (not chunks) or (protocol == "unknown" and not r_txt and not c_txt and not tool_calls_out)
    is_length_cut = finish_reason in ("length", "max_tokens")
    is_empty = (not is_err) and len(c_txt.strip()) == 0 and len(tool_calls_out) == 0
    is_reasoning_only = is_empty and len(r_txt.strip()) > 0
    has_no_content = ("(no content)" in c_txt) or ("(no content)" in r_txt)

    rep_r = bool(detect_verbatim_repetition(r_txt)) if r_txt else False
    rep_c = bool(detect_verbatim_repetition(c_txt)) if c_txt else False
    rep_detail = (
        "both" if (rep_r and rep_c) else ("reasoning" if rep_r else ("content" if rep_c else None))
    )

    return {
        "present": True,
        "protocol": protocol,
        "models": sorted(models.keys()),
        "finish_reason": finish_reason,
        "error": _redact(err_str) if err_str else None,
        "elapsed_s": round(float(elapsed), 3) if isinstance(elapsed, (int, float)) else None,
        "usage": usage,
        "reasoning_chars": len(r_txt),
        "content_chars": len(c_txt),
        "tool_calls_count": len(tool_calls_out),
        "tool_calls": tool_calls_out,
        "tool_call_names": [t["name"] for t in tool_calls_out],
        "is_error": is_err,
        "is_length_cut": is_length_cut,
        "is_empty_response": is_empty,
        "is_reasoning_only_zero_credit": is_reasoning_only,
        "has_no_content_leak": has_no_content,
        "has_repetition_loop": rep_r or rep_c,
        "repetition_detail": rep_detail,
        "undeclared_tools": undeclared_tools,
        "invalid_tool_json_count": invalid_json_count,
        "is_parallel_tool_call": len(tool_calls_out) >= 2,
        "reasoning_text": r_txt,
        "content_text": c_txt,
    }


def parse_judge_detail(gsb_obj: Any) -> dict[str, Any]:
    """Parse platform GSB judge object with exact `is_reverse` polarity restoration."""
    if not isinstance(gsb_obj, dict):
        return {"present": False, "verdict": None, "is_reverse": None, "dimensions": {}, "rationale_preview": ""}
    verdict = gsb_obj.get("result")
    verdict_str = str(verdict).strip().upper() if verdict in ("G", "S", "B", "g", "s", "b") else None
    is_rev = bool(gsb_obj.get("is_reverse"))
    raw_resp = gsb_obj.get("response")
    txt = "".join(str(x) for x in raw_resp) if isinstance(raw_resp, list) else str(raw_resp or "")

    dims: dict[str, str] = {}
    m = re.search(r"\{[^{}]*\}", txt, re.S)
    if m:
        try:
            parsed = json.loads(m.group(0))
            if isinstance(parsed, dict):
                for dim in JUDGE_DIMS:
                    val = parsed.get(dim)
                    if not isinstance(val, str):
                        continue
                    v = val.strip()
                    if v == "Equally_Good":
                        dims[dim] = "S"
                    elif (v == "Response_1" and not is_rev) or (v == "Response_2" and is_rev):
                        dims[dim] = "G"
                    elif (v == "Response_2" and not is_rev) or (v == "Response_1" and is_rev):
                        dims[dim] = "B"
        except json.JSONDecodeError:
            pass

    # Extract any explanation text outside the JSON block
    rationale = re.sub(r"```(?:json)?\s*\{[^{}]*\}\s*```", "", txt, flags=re.S).strip()
    if rationale == txt.strip() and m:
        rationale = (txt[: m.start()] + " " + txt[m.end() :]).strip()

    return {
        "present": True,
        "verdict": verdict_str,
        "is_reverse": is_rev,
        "dimensions": dims,
        "rationale_preview": _bounded_preview(rationale, 400) if rationale else "",
    }


def _extract_msg_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for p in content:
            if isinstance(p, str):
                parts.append(p)
            elif isinstance(p, dict):
                ptype = p.get("type")
                if ptype == "text" or "text" in p:
                    parts.append(str(p.get("text") or ""))
                elif ptype == "tool_use":
                    parts.append(f"[tool_use:{p.get('name')} args={json.dumps(p.get('input') or {}, ensure_ascii=False)[:240]}]")
                elif ptype == "tool_result":
                    parts.append(f"[tool_result:{str(p.get('content') or '')[:240]}]")
                elif ptype in ("image", "image_url") or "image_url" in p:
                    parts.append("<image>")
        return "\n".join(x for x in parts if x)
    return json.dumps(content, ensure_ascii=False)


def _profile_request(req: dict[str, Any]) -> dict[str, Any]:
    msgs = req.get("messages") if isinstance(req.get("messages"), list) else []
    tools = req.get("tools") if isinstance(req.get("tools"), list) else []
    system_top = req.get("system")
    role_counts: Counter[str] = Counter()
    approx_chars = len(json.dumps(system_top, ensure_ascii=False)) if system_top else 0
    has_images = False
    has_mid_system = False
    has_tool_search = False
    has_windows_path = False
    has_history_no_content = False

    # Inspect system + tools
    sys_texts: list[str] = []
    if isinstance(system_top, str):
        sys_texts.append(system_top)
    elif isinstance(system_top, list):
        sys_texts.append(_extract_msg_text(system_top))

    declared_list, tools_schema_err = parse_declared_tool_names(req.get("tools"))
    declared_tools_sorted = sorted(set(declared_list)) if declared_list is not None else []
    if "ToolSearch" in declared_tools_sorted:
        has_tool_search = True

    last_user_text = ""
    tail_turns: list[dict[str, str]] = []
    for idx, m in enumerate(msgs):
        if not isinstance(m, dict):
            continue
        role = str(m.get("role") or "unknown").lower()
        role_counts[role] += 1
        txt = _extract_msg_text(m.get("content", ""))
        approx_chars += len(txt)
        if idx > 0 and role == "system":
            has_mid_system = True
        if role == "system" and idx == 0:
            sys_texts.append(txt)
        if role == "assistant" and "(no content)" in txt:
            has_history_no_content = True
        if "<image>" in txt or "image_url" in json.dumps(m.get("content", ""), ensure_ascii=False):
            has_images = True
        if "ToolSearch" in txt:
            has_tool_search = True
        if _WINDOWS_PATH_RE.search(txt):
            has_windows_path = True
        if role == "user" and txt.strip():
            last_user_text = txt
        if idx >= max(0, len(msgs) - 4):
            tcs_summary = ""
            if m.get("tool_calls"):
                tc_names = [
                    str(((tc.get("function") or {}).get("name") or ""))
                    for tc in (m.get("tool_calls") or [])
                    if isinstance(tc, dict)
                ]
                tcs_summary = f" [tool_calls={tc_names}]"
            tail_turns.append({
                "turn_idx": str(idx),
                "role": role,
                "preview": _bounded_preview(txt + tcs_summary, 700),
            })

    if any(_WINDOWS_PATH_RE.search(st) for st in sys_texts):
        has_windows_path = True
    if any("ToolSearch" in st for st in sys_texts):
        has_tool_search = True

    max_tok = req.get("max_tokens") or req.get("max_completion_tokens")
    eff = req.get("reasoning_effort") or (
        req.get("chat_template_kwargs").get("reasoning_effort")
        if isinstance(req.get("chat_template_kwargs"), dict)
        else None
    )

    return {
        "msg_count": len(msgs),
        "role_counts": dict(role_counts),
        "tools_count": len(tools),
        "tools_declared_explicitly": declared_list is not None,
        "tools_schema_error": tools_schema_err,
        "declared_tool_names": declared_tools_sorted,
        "has_images": has_images,
        "max_tokens": max_tok,
        "reasoning_effort": eff,
        "approx_chars": approx_chars,
        "has_mid_system": has_mid_system,
        "has_tool_search": has_tool_search,
        "has_windows_path": has_windows_path,
        "has_history_no_content": has_history_no_content,
        "system_preview": _bounded_preview("\n".join(sys_texts), 500) if sys_texts else "",
        "last_user_preview": _bounded_preview(last_user_text, 900),
        "tail_turns": tail_turns,
    }


def _stat_summary(vals: list[int]) -> dict[str, Any]:
    if not vals:
        return {"n": 0, "mean": 0.0, "p50": 0, "p90": 0, "max": 0}
    sv = sorted(vals)
    p90_idx = min(len(sv) - 1, int(round(0.9 * (len(sv) - 1))))
    return {
        "n": len(sv),
        "mean": round(sum(sv) / len(sv), 1),
        "p50": int(statistics.median(sv)),
        "p90": sv[p90_idx],
        "max": sv[-1],
    }


def _strip_raw_texts(arm: dict[str, Any]) -> dict[str, Any]:
    """Return JSON-safe compact arm telemetry without bloating return_audit.json."""
    out = {k: v for k, v in arm.items() if k not in ("reasoning_text", "content_text")}
    out["reasoning_preview"] = _bounded_preview(arm.get("reasoning_text", ""), 500)
    out["content_preview"] = _bounded_preview(arm.get("content_text", ""), 700)
    return out


# ---------------------------------------------------------------------------
# 2. Stage 1: 0-Token Forensic Audit of Returned Eval-Platform JSONL
# ---------------------------------------------------------------------------


def resolve_ceph_jsonl(submit_id: str, ceph_logs_root: Path = DEFAULT_CEPH_LOGS_ROOT) -> Path:
    sub_dir = ceph_logs_root / str(submit_id)
    if not sub_dir.is_dir():
        raise FileNotFoundError(f"Ceph submit directory not found: {sub_dir}")
    candidates = sorted(sub_dir.glob("*.jsonl"))
    if not candidates:
        raise FileNotFoundError(f"No *.jsonl returned log found under {sub_dir}")
    return candidates[0]


def _scan_sibling_overlaps(
    ceph_path: Path,
    cur_submit_id: str,
    cur_ids: set[str],
    compare_paths: list[Path] | None = None,
) -> dict[str, int]:
    overlaps: dict[str, int] = {}
    targets: list[tuple[str, Path]] = []
    if compare_paths:
        for cp in compare_paths:
            if cp.is_file() and cp.resolve() != ceph_path.resolve():
                targets.append((cp.parent.name, cp))
    elif ceph_path.parent.parent.is_dir():
        for sib in sorted(ceph_path.parent.parent.iterdir()):
            if not sib.is_dir() or sib.name == cur_submit_id or not sib.name.isdigit():
                continue
            jls = sorted(sib.glob("*.jsonl"))
            if jls:
                targets.append((sib.name, jls[0]))

    for label, path in targets:
        try:
            sib_ids: set[str] = set()
            with path.open("r", encoding="utf-8", errors="ignore") as f:
                for ln in f:
                    if not ln.strip():
                        continue
                    try:
                        sib_ids.add(str(json.loads(ln).get("id") or ""))
                    except json.JSONDecodeError:
                        continue
            sib_ids.discard("")
            overlaps[label] = len(cur_ids & sib_ids)
        except OSError:
            continue
    return overlaps


def audit_return_jsonl(
    *,
    ceph_jsonl: Path,
    submit_id: str,
    out_dir: Path,
    platform_metrics: dict[str, Any] | None = None,
    compare_paths: list[Path] | None = None,
) -> dict[str, Any]:
    """Run Stage-1 0-token forensic audit and write JSON + dossiers + Markdown report."""
    reject_symlink_chain(out_dir)
    if not ceph_jsonl.is_file():
        raise FileNotFoundError(f"Returned Ceph JSONL not found: {ceph_jsonl}")

    input_sha256 = sha256_file(ceph_jsonl)
    raw_rows: list[dict[str, Any]] = []
    invalid_lines: list[int] = []
    seen_ids: set[str] = set()
    duplicate_ids: list[str] = []

    with ceph_jsonl.open("r", encoding="utf-8", errors="replace") as f:
        for lineno, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                invalid_lines.append(lineno)
                continue
            if not isinstance(obj, dict):
                invalid_lines.append(lineno)
                continue
            raw_id = str(obj.get("id") or f"line_{lineno}")
            if raw_id in seen_ids:
                duplicate_ids.append(raw_id)
            seen_ids.add(raw_id)
            raw_rows.append(obj)

    if not raw_rows:
        raise ValueError(f"No valid JSONL rows in {ceph_jsonl}")

    overlaps = _scan_sibling_overlaps(ceph_jsonl, submit_id, seen_ids, compare_paths=compare_paths)

    cases_json: list[dict[str, Any]] = []
    dossier_rows: list[dict[str, Any]] = []
    forbidden_entries: list[dict[str, Any]] = []

    # Aggregate counters
    channels: Counter[str] = Counter()
    eval_methods: Counter[str] = Counter()
    sota_models: Counter[str] = Counter()
    gsb_top_counts: Counter[str] = Counter()
    gsb_sota_counts: Counter[str] = Counter()
    dim_top: dict[str, Counter[str]] = {d: Counter() for d in JUDGE_DIMS}
    dim_sota: dict[str, Counter[str]] = {d: Counter() for d in JUDGE_DIMS}
    by_channel: dict[str, dict[str, Any]] = {}

    arm_stats: dict[str, dict[str, Any]] = {
        arm: {
            "present": 0,
            "errors": 0,
            "length_cuts": 0,
            "empty_responses": 0,
            "reasoning_only": 0,
            "no_content_leaks": 0,
            "repetition_loops": 0,
            "undeclared_tool_cases": 0,
            "invalid_tool_json_cases": 0,
            "parallel_tool_cases": 0,
            "total_tool_calls": 0,
            "finish_reasons": Counter(),
            "reasoning_chars": [],
            "content_chars": [],
        }
        for arm in ("ours", "submit_top", "sota")
    }

    req_flags: Counter[str] = Counter()
    redacted_id_count = 0

    for idx, row in enumerate(raw_rows, 1):
        safe_id, was_red = _safe_str_id(row.get("id"), idx)
        if was_red:
            redacted_id_count += 1
        ch_id = str(row.get("channel_id") if row.get("channel_id") is not None else "unknown")
        ev_method = str(row.get("eval_method") or "unknown")
        channels[ch_id] += 1
        eval_methods[ev_method] += 1

        req_raw = row.get("data")
        if isinstance(req_raw, str):
            try:
                req = json.loads(req_raw)
            except json.JSONDecodeError:
                req = {}
        elif isinstance(req_raw, dict):
            req = req_raw
        else:
            req = {}

        req_prof = _profile_request(req)
        declared = set(req_prof["declared_tool_names"]) if req_prof["tools_declared_explicitly"] else None
        for flag in ("has_images", "has_mid_system", "has_tool_search", "has_windows_path", "has_history_no_content"):
            if req_prof[flag]:
                req_flags[flag] += 1
        if isinstance(req_prof["max_tokens"], int) and req_prof["max_tokens"] <= 64:
            req_flags["tiny_budget_le64"] += 1

        # Zero-leakage keys from original messages & tools
        raw_msgs = req.get("messages") if isinstance(req.get("messages"), list) else []
        raw_tools = req.get("tools") if isinstance(req.get("tools"), list) else None
        task_keys = canonical_task_keys(raw_msgs, raw_tools) if raw_msgs else []
        forbidden_entries.append({
            "case_idx": idx,
            "id": safe_id,
            "channel_id": ch_id,
            "eval_method": ev_method,
            "keys": task_keys,
        })

        ours_full = parse_stream_response(row.get("result"), declared_tools=declared)
        top_full = parse_stream_response(row.get("submit_top_result"), declared_tools=declared)
        sota_full = parse_stream_response(row.get("sota_resp"), declared_tools=declared)

        for sm in sota_full["models"]:
            sota_models[sm] += 1

        for arm_key, arm_obj in (("ours", ours_full), ("submit_top", top_full), ("sota", sota_full)):
            st = arm_stats[arm_key]
            if not arm_obj["present"]:
                continue
            st["present"] += 1
            st["errors"] += int(arm_obj["is_error"])
            st["length_cuts"] += int(arm_obj["is_length_cut"])
            st["empty_responses"] += int(arm_obj["is_empty_response"])
            st["reasoning_only"] += int(arm_obj["is_reasoning_only_zero_credit"])
            st["no_content_leaks"] += int(arm_obj["has_no_content_leak"])
            st["repetition_loops"] += int(arm_obj["has_repetition_loop"])
            st["undeclared_tool_cases"] += int(bool(arm_obj["undeclared_tools"]))
            st["invalid_tool_json_cases"] += int(arm_obj["invalid_tool_json_count"] > 0)
            st["parallel_tool_cases"] += int(arm_obj["is_parallel_tool_call"])
            st["total_tool_calls"] += arm_obj["tool_calls_count"]
            st["finish_reasons"][str(arm_obj["finish_reason"])] += 1
            st["reasoning_chars"].append(arm_obj["reasoning_chars"])
            st["content_chars"].append(arm_obj["content_chars"])

        judge_top = parse_judge_detail(row.get("gsb_detail_submit_top"))
        judge_sota = parse_judge_detail(row.get("gsb_detail_sota"))
        vt = judge_top["verdict"]
        vs = judge_sota["verdict"]
        if vt:
            gsb_top_counts[vt] += 1
        if vs:
            gsb_sota_counts[vs] += 1
        for d, dv in judge_top["dimensions"].items():
            dim_top[d][dv] += 1
        for d, dv in judge_sota["dimensions"].items():
            dim_sota[d][dv] += 1

        ch_bucket_key = f"ch={ch_id} ({ev_method})"
        cb = by_channel.setdefault(
            ch_bucket_key,
            {
                "channel_id": ch_id,
                "eval_method": ev_method,
                "cases": 0,
                "sota_models": Counter(),
                "vs_submit_top": Counter(),
                "vs_sota": Counter(),
                "ours_parallel_cases": 0,
                "top_parallel_cases": 0,
                "sota_parallel_cases": 0,
                "ours_mean_r": [],
                "top_mean_r": [],
                "sota_mean_r": [],
            },
        )
        cb["cases"] += 1
        for sm in sota_full["models"]:
            cb["sota_models"][sm] += 1
        if vt:
            cb["vs_submit_top"][vt] += 1
        if vs:
            cb["vs_sota"][vs] += 1
        cb["ours_parallel_cases"] += int(ours_full["is_parallel_tool_call"])
        cb["top_parallel_cases"] += int(top_full["is_parallel_tool_call"])
        cb["sota_parallel_cases"] += int(sota_full["is_parallel_tool_call"])
        cb["ours_mean_r"].append(ours_full["reasoning_chars"])
        if top_full["present"]:
            cb["top_mean_r"].append(top_full["reasoning_chars"])
        if sota_full["present"]:
            cb["sota_mean_r"].append(sota_full["reasoning_chars"])

        # Deterministic case-level diagnostic tags
        diag_tags: list[str] = []
        if ours_full["is_error"]:
            diag_tags.append("serving_error")
        if ours_full["is_length_cut"]:
            diag_tags.append("length_cut")
        if ours_full["has_no_content_leak"]:
            diag_tags.append("no_content_leak")
        if ours_full["is_reasoning_only_zero_credit"]:
            diag_tags.append("reasoning_only_zero_credit")
        if ours_full["has_repetition_loop"]:
            diag_tags.append("repetition_loop")
        if ours_full["undeclared_tools"]:
            diag_tags.append("undeclared_tool")
        if ours_full["invalid_tool_json_count"] > 0:
            diag_tags.append("invalid_tool_json")
        if sota_full["present"] and sota_full["tool_calls_count"] >= ours_full["tool_calls_count"] + 2:
            diag_tags.append("lower_tool_parallelism_vs_sota")
        if top_full["present"] and top_full["tool_calls_count"] >= ours_full["tool_calls_count"] + 2:
            diag_tags.append("lower_tool_parallelism_vs_top")
        if top_full["present"] and ours_full["reasoning_chars"] >= max(2000, int(top_full["reasoning_chars"] * 2.5)):
            diag_tags.append("reasoning_bloat_vs_top")
        if top_full["present"] and top_full["reasoning_chars"] >= max(3000, int(ours_full["reasoning_chars"] * 2.5)):
            diag_tags.append("concise_thinking_win_vs_top")
        if ours_full["finish_reason"] in ("stop", "end_turn") and (
            top_full["tool_calls_count"] > 0 or sota_full["tool_calls_count"] > 0
        ) and (vt == "G" or vs == "G"):
            diag_tags.append("clean_stop_win")

        case_entry = {
            "idx": idx,
            "id": safe_id,
            "channel_id": ch_id,
            "eval_method": ev_method,
            "request": {k: v for k, v in req_prof.items() if k != "tail_turns"},
            "verdict_vs_submit_top": vt,
            "verdict_vs_sota": vs,
            "judge_vs_submit_top": judge_top,
            "judge_vs_sota": judge_sota,
            "ours": _strip_raw_texts(ours_full),
            "submit_top": _strip_raw_texts(top_full),
            "sota": _strip_raw_texts(sota_full),
            "diagnostic_tags": diag_tags,
        }
        cases_json.append(case_entry)
        dossier_rows.append({
            "case": case_entry,
            "tail_turns": req_prof["tail_turns"],
            "ours_r": _bounded_preview(ours_full["reasoning_text"], 1400),
            "ours_c": _bounded_preview(ours_full["content_text"], 1200),
            "top_r": _bounded_preview(top_full["reasoning_text"], 1000),
            "top_c": _bounded_preview(top_full["content_text"], 1000),
            "sota_r": _bounded_preview(sota_full["reasoning_text"], 1000),
            "sota_c": _bounded_preview(sota_full["content_text"], 1000),
        })

    # Finalize arm macro summaries
    arm_macro: dict[str, Any] = {}
    for arm_key, st in arm_stats.items():
        arm_macro[arm_key] = {
            "present": st["present"],
            "errors": st["errors"],
            "length_cuts": st["length_cuts"],
            "empty_responses": st["empty_responses"],
            "reasoning_only": st["reasoning_only"],
            "no_content_leaks": st["no_content_leaks"],
            "repetition_loops": st["repetition_loops"],
            "undeclared_tool_cases": st["undeclared_tool_cases"],
            "invalid_tool_json_cases": st["invalid_tool_json_cases"],
            "parallel_tool_cases": st["parallel_tool_cases"],
            "total_tool_calls": st["total_tool_calls"],
            "finish_reasons": dict(st["finish_reasons"]),
            "reasoning_chars": _stat_summary(st["reasoning_chars"]),
            "content_chars": _stat_summary(st["content_chars"]),
        }

    # Finalize channel summary
    channel_summary: list[dict[str, Any]] = []
    for key in sorted(by_channel):
        cb = by_channel[key]
        vt_c = cb["vs_submit_top"]
        vs_c = cb["vs_sota"]
        channel_summary.append({
            "channel_key": key,
            "channel_id": cb["channel_id"],
            "eval_method": cb["eval_method"],
            "cases": cb["cases"],
            "sota_models": dict(cb["sota_models"]),
            "vs_submit_top": {"G": vt_c["G"], "S": vt_c["S"], "B": vt_c["B"]},
            "vs_sota": {"G": vs_c["G"], "S": vs_c["S"], "B": vs_c["B"]},
            "parallel_tool_cases": {
                "ours": cb["ours_parallel_cases"],
                "submit_top": cb["top_parallel_cases"],
                "sota": cb["sota_parallel_cases"],
            },
            "mean_reasoning_chars": {
                "ours": round(sum(cb["ours_mean_r"]) / len(cb["ours_mean_r"]), 1) if cb["ours_mean_r"] else 0.0,
                "submit_top": round(sum(cb["top_mean_r"]) / len(cb["top_mean_r"]), 1) if cb["top_mean_r"] else 0.0,
                "sota": round(sum(cb["sota_mean_r"]) / len(cb["sota_mean_r"]), 1) if cb["sota_mean_r"] else 0.0,
            },
        })

    # Finalize 5-dim matrices
    def _pack_dim_matrix(dm: dict[str, Counter[str]]) -> dict[str, dict[str, int]]:
        return {
            d: {
                "G": dm[d]["G"],
                "S": dm[d]["S"],
                "B": dm[d]["B"],
                "net": dm[d]["G"] - dm[d]["B"],
            }
            for d in JUDGE_DIMS
        }

    dim_matrix_top = _pack_dim_matrix(dim_top)
    dim_matrix_sota = _pack_dim_matrix(dim_sota)

    # Deterministic health & triage findings
    o_st = arm_macro["ours"]
    serving_hard_fails: list[str] = []
    serving_warnings: list[str] = []
    if o_st["errors"] > 0:
        serving_hard_fails.append(f"api_errors={o_st['errors']}")
    if invalid_lines:
        serving_hard_fails.append(f"invalid_jsonl_lines={len(invalid_lines)}")
    if o_st["undeclared_tool_cases"] > 0:
        serving_warnings.append(f"undeclared_tool_cases={o_st['undeclared_tool_cases']}")
    if o_st["invalid_tool_json_cases"] > 0:
        serving_warnings.append(f"invalid_tool_json_cases={o_st['invalid_tool_json_cases']}")
    if o_st["length_cuts"] > 0:
        serving_warnings.append(f"length_cuts={o_st['length_cuts']}")
    if o_st["no_content_leaks"] > 0:
        serving_warnings.append(f"no_content_leaks={o_st['no_content_leaks']}")
    if o_st["reasoning_only"] > 0:
        serving_warnings.append(f"reasoning_only_zero_credit={o_st['reasoning_only']}")
    if o_st["repetition_loops"] > 0:
        serving_warnings.append(f"repetition_loops={o_st['repetition_loops']}")

    health_status = "fail" if serving_hard_fails else ("warn" if serving_warnings else "pass")

    # Deterministic strengths & model post-training signals
    strengths_det: list[str] = []
    posttrain_signals: list[str] = []
    if health_status == "pass":
        strengths_det.append(
            f"工程与协议 100% 干净：{len(raw_rows)}/{len(raw_rows)} 题 0 报错、0 截断、0 `(no content)` 泄漏、0 复读循环、0 非法工具调用。"
        )
    if arm_macro["submit_top"]["no_content_leaks"] > o_st["no_content_leaks"]:
        strengths_det.append(
            f"`(no content)` 模板清洗实测立功：我方 {o_st['no_content_leaks']} 例 vs 前榜一 {arm_macro['submit_top']['no_content_leaks']} 例。"
        )
    for d, v in dim_matrix_top.items():
        if v["net"] >= 2:
            strengths_det.append(f"对前榜一在 `{d}` 维度显著占优（{v['G']}胜/{v['S']}平/{v['B']}负，净胜 {v['net']:+d}）。")
        elif v["net"] <= -2:
            posttrain_signals.append(f"对前榜一在 `{d}` 维度偏弱（{v['G']}胜/{v['S']}平/{v['B']}负，净胜 {v['net']:+d}）。")
    for d, v in dim_matrix_sota.items():
        if v["G"] + v["S"] + v["B"] == 0:
            continue
        if v["net"] >= 1:
            strengths_det.append(f"对外部竞品在 `{d}` 维度反超（{v['G']}胜/{v['S']}平/{v['B']}负，净胜 {v['net']:+d}）。")
        elif v["net"] <= -2:
            posttrain_signals.append(f"对外部竞品在 `{d}` 维度明显落后（{v['G']}胜/{v['S']}平/{v['B']}负，净胜 {v['net']:+d}）。")
    for ch in channel_summary:
        vs_s = ch["vs_sota"]
        if vs_s["B"] >= 3 and vs_s["G"] == 0:
            posttrain_signals.append(
                f"渠道 `{ch['channel_key']}` 对竞品全败或零胜（{vs_s['G']}胜/{vs_s['S']}平/{vs_s['B']}负）；"
                f"单轮并行工具题数：我方 {ch['parallel_tool_cases']['ours']} vs 竞品 {ch['parallel_tool_cases']['sota']}。"
            )
        elif vs_s["G"] + vs_s["S"] >= 5 and vs_s["B"] <= 1:
            strengths_det.append(
                f"渠道 `{ch['channel_key']}` 对竞品 {list(ch['sota_models'].keys())} 达高不败率（{vs_s['G']}胜/{vs_s['S']}平/{vs_s['B']}负）。"
            )

    low_par_cases = [c["idx"] for c in cases_json if "lower_tool_parallelism_vs_sota" in c["diagnostic_tags"]]
    if low_par_cases:
        posttrain_signals.append(f"多工具单轮并行度偏保守（命中题号：{low_par_cases}，竞品同题单轮多发 >=2 个工具调用）。")

    audit_doc: dict[str, Any] = {
        "v": 2,
        "schema": "eval-platform-return-audit-v2",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "submit_id": str(submit_id),
        "input_ceph_jsonl": str(ceph_jsonl),
        "input_sha256": input_sha256,
        "platform_metrics": platform_metrics or {},
        "summary": {
            "submit_id": str(submit_id),
            "sample_count": len(raw_rows),
            "invalid_lines": invalid_lines,
            "duplicate_ids": duplicate_ids,
            "redacted_id_count": redacted_id_count,
            "channels": dict(channels),
            "eval_methods": dict(eval_methods),
            "sota_models": dict(sota_models),
            "overlap_with_sibling_submits": overlaps,
            "request_flags": dict(req_flags),
            "gsb_20_counts": {"G": gsb_top_counts["G"], "S": gsb_top_counts["S"], "B": gsb_top_counts["B"]},
            "gsb_20_sota_counts": {"G": gsb_sota_counts["G"], "S": gsb_sota_counts["S"], "B": gsb_sota_counts["B"]},
            "dimension_vs_submit_top": dim_matrix_top,
            "dimension_vs_sota": dim_matrix_sota,
            "by_channel": channel_summary,
            "arm_macro": arm_macro,
            "health_status": health_status,
            "serving_hard_fails": serving_hard_fails,
            "serving_warnings": serving_warnings,
            "deterministic_strengths": strengths_det,
            "deterministic_posttrain_signals": posttrain_signals,
        },
        "cases": cases_json,
    }
    audit_doc = sanitize_obj_for_receipt(audit_doc)

    out_dir.mkdir(parents=True, exist_ok=True)
    _atomic_write_text(out_dir / "return_audit.json", dump_canonical_json(audit_doc))

    forbidden_doc = {
        "v": 1,
        "submit_id": str(submit_id),
        "input_sha256": input_sha256,
        "do_not_train": True,
        "policy": "Zero-leakage index of returned benchmark cases; NEVER include or lightly paraphrase these prompts in training data.",
        "case_count": len(forbidden_entries),
        "unique_key_count": len({k for e in forbidden_entries for k in e["keys"]}),
        "cases": forbidden_entries,
    }
    _atomic_write_text(out_dir / "forbidden_keys.json", dump_canonical_json(forbidden_doc))

    dossiers_md = render_case_dossiers_md(audit_doc, dossier_rows)
    _atomic_write_text(out_dir / "case_dossiers.md", dossiers_md)

    report_md = render_return_audit_report_md(audit_doc, deep_review=None)
    _atomic_write_text(out_dir / "RETURN_AUDIT_REPORT.md", report_md)

    return audit_doc


# ---------------------------------------------------------------------------
# 3. Markdown Rendering (Dossiers + Executive Report)
# ---------------------------------------------------------------------------


def _case_sort_priority(item: dict[str, Any]) -> tuple[int, int]:
    c = item["case"]
    vt, vs = c["verdict_vs_submit_top"], c["verdict_vs_sota"]
    # Losses first (0), then wins (1), then pure ties (2)
    if vt == "B" or vs == "B":
        return (0, c["idx"])
    if vt == "G" or vs == "G":
        return (1, c["idx"])
    return (2, c["idx"])


def render_case_dossiers_md(audit_doc: dict[str, Any], dossier_rows: list[dict[str, Any]]) -> str:
    s = audit_doc["summary"]
    lines = [
        f"# 评测平台回传 20 题脱敏三方对照案卷（Submit `{audit_doc['submit_id']}`）",
        "",
        f"- **总题数**：`{s['sample_count']}`（`headers / token_name` 已剥离，敏感凭据已脱敏；严禁将原题直接复制入训练集）",
        f"- **抽样 GSB**：vs 前榜一 `G={s['gsb_20_counts']['G']} / S={s['gsb_20_counts']['S']} / B={s['gsb_20_counts']['B']}` ｜ vs 竞品 `G={s['gsb_20_sota_counts']['G']} / S={s['gsb_20_sota_counts']['S']} / B={s['gsb_20_sota_counts']['B']}`",
        "- **排列顺序**：负题（`B`）优先 → 胜题（`G`）其次 → 全平题（`S`）收尾。",
        "",
    ]

    for item in sorted(dossier_rows, key=_case_sort_priority):
        c = item["case"]
        vt = c["verdict_vs_submit_top"] or "-"
        vs = c["verdict_vs_sota"] or "-"
        req = c["request"]
        sota_m = ",".join(c["sota"].get("models") or []) or "N/A"
        lines.extend([
            f"## Case #{c['idx']:02d} (`{c['id']}`) | ch=`{c['channel_id']}` ({c['eval_method']}) | vs榜首=`{vt}` · vs竞品(`{sota_m}`)=`{vs}`",
            f"- **请求画像**：`msgs={req['msg_count']}` · `tools={req['tools_count']}` · `max_tokens={req['max_tokens']}` · `effort={req['reasoning_effort']}` · `img={req['has_images']}` · `mid_sys={req['has_mid_system']}` · `ToolSearch={req['has_tool_search']}` · `win_path={req['has_windows_path']}`",
            f"- **确定性标签**：`{c['diagnostic_tags']}`",
            f"- **五维裁判 vs 榜首**：`{c['judge_vs_submit_top'].get('dimensions')}`",
            f"- **五维裁判 vs 竞品**：`{c['judge_vs_sota'].get('dimensions')}`",
            "",
            "### 请求尾部上下文（脱敏截断预览）",
        ])
        if req.get("system_preview"):
            lines.append(f"- **system**: `{req['system_preview'][:320].replace(chr(10), ' ')}`")
        for tt in item["tail_turns"]:
            lines.append(f"- **turn[{tt['turn_idx']}] ({tt['role']})**:")
            lines.append("```text")
            lines.append(tt["preview"])
            lines.append("```")

        def _fmt_arm(title: str, arm: dict[str, Any], r_prev: str, c_prev: str) -> None:
            if not arm.get("present"):
                lines.append(f"### {title}（缺失/未运行）")
                return
            lines.append(
                f"### {title} | `finish={arm['finish_reason']}` · `r={arm['reasoning_chars']}c` · "
                f"`c={arm['content_chars']}c` · `tc={arm['tool_calls_count']}{arm['tool_call_names']}` · "
                f"`leak={arm['has_no_content_leak']}` · `err={arm['is_error']}`"
            )
            if r_prev:
                lines.extend(["- **思考摘要**：", "```text", r_prev, "```"])
            if c_prev:
                lines.extend(["- **可见正文**：", "```text", c_prev, "```"])
            if arm.get("tool_calls"):
                lines.append("- **工具调用**：")
                for tc in arm["tool_calls"]:
                    lines.append(f"  - `{tc['name']}` (valid_json={tc['args_valid_json']}, len={tc['args_chars']}): `{tc['args_preview'][:360].replace(chr(10), ' ')}`")

        _fmt_arm("我方模型 (ours)", c["ours"], item["ours_r"], item["ours_c"])
        _fmt_arm("前榜一基线 (submit_top)", c["submit_top"], item["top_r"], item["top_c"])
        _fmt_arm(f"外部竞品 (sota: {sota_m})", c["sota"], item["sota_r"], item["sota_c"])
        lines.append("")

    return "\n".join(lines) + "\n"


def render_return_audit_report_md(
    audit_doc: dict[str, Any],
    deep_review: dict[str, Any] | None = None,
) -> str:
    s = audit_doc["summary"]
    pm = audit_doc.get("platform_metrics") or {}
    o_st = s["arm_macro"]["ours"]
    t_st = s["arm_macro"]["submit_top"]
    s_st = s["arm_macro"]["sota"]

    lines = [
        f"# 评测平台回传 20 题深度拆解报告（Submit `{audit_doc['submit_id']}`）",
        "",
        f"- **生成时间**：`{audit_doc['generated_at']}`",
        f"- **回传日志 SHA-256**：`{audit_doc['input_sha256'][:16]}...`（有效行 `{s['sample_count']}`，损坏行 `{len(s['invalid_lines'])}`）",
        f"- **工程与训练健康门禁**：**`{s['health_status'].upper()}`**（硬故障 `{s['serving_hard_fails'] or '无'}` ｜ 告警 `{s['serving_warnings'] or '无'}`）",
        f"- **20 题抽样战绩**：vs 前榜一 **`G={s['gsb_20_counts']['G']} : S={s['gsb_20_counts']['S']} : B={s['gsb_20_counts']['B']}`** ｜ vs 外部竞品 `{s['sota_models']}` **`G={s['gsb_20_sota_counts']['G']} : S={s['gsb_20_sota_counts']['S']} : B={s['gsb_20_sota_counts']['B']}`**",
    ]
    if pm.get("gsb"):
        lines.append(
            f"- **全量 300 题官方成绩**：排名 `{pm.get('rank', '-')}` · 对战 `{pm.get('baseline_submit_id', '-')}` "
            f"`GSB={pm.get('gsb')}`（净胜 `{pm.get('net_win_rate', '-')}` / 不败 `{pm.get('not_loss_rate', '-')}`）"
            + (
                f" · 对竞品 `GSB={pm.get('gsb_sota')}`（净胜 `{pm.get('net_win_rate_sota')}` / 不败 `{pm.get('not_loss_rate_sota')}`）"
                if pm.get("gsb_sota") and pm.get("gsb_sota") != "N/A"
                else ""
            )
        )
    if s["overlap_with_sibling_submits"]:
        ov_str = ", ".join(f"`{k}`: {v}/{s['sample_count']}" for k, v in sorted(s["overlap_with_sibling_submits"].items()))
        lines.append(f"- **与历史提榜回传重合度**：{ov_str}")

    lines.extend([
        "",
        "## 一、训练与部署排障体检（三方横向对比）",
        "",
        "| 体检项 | 我方 (`ours`) | 前榜一 (`submit_top`) | 外部竞品 (`sota`) |",
        "|---|---:|---:|---:|",
        f"| 有效响应 / API 报错 | `{o_st['present']}` / `{o_st['errors']}` | `{t_st['present']}` / `{t_st['errors']}` | `{s_st['present']}` / `{s_st['errors']}` |",
        f"| 长度截断 (`length`/`max_tokens`) | `{o_st['length_cuts']}` | `{t_st['length_cuts']}` | `{s_st['length_cuts']}` |",
        f"| 空回复 / 纯思考零正文 | `{o_st['empty_responses']}` / `{o_st['reasoning_only']}` | `{t_st['empty_responses']}` / `{t_st['reasoning_only']}` | `{s_st['empty_responses']}` / `{s_st['reasoning_only']}` |",
        f"| `\"(no content)\"` 脏串泄漏 | `{o_st['no_content_leaks']}` | `{t_st['no_content_leaks']}` | `{s_st['no_content_leaks']}` |",
        f"| 复读死循环 / 非法工具名 / 坏参数 JSON | `{o_st['repetition_loops']}` / `{o_st['undeclared_tool_cases']}` / `{o_st['invalid_tool_json_cases']}` | `{t_st['repetition_loops']}` / `{t_st['undeclared_tool_cases']}` / `{t_st['invalid_tool_json_cases']}` | `{s_st['repetition_loops']}` / `{s_st['undeclared_tool_cases']}` / `{s_st['invalid_tool_json_cases']}` |",
        f"| 单轮并行工具题数（`tc>=2`） / 总调用数 | `{o_st['parallel_tool_cases']}` / `{o_st['total_tool_calls']}` | `{t_st['parallel_tool_cases']}` / `{t_st['total_tool_calls']}` | `{s_st['parallel_tool_cases']}` / `{s_st['total_tool_calls']}` |",
        f"| 思考长度（均 / p50 / max 字符） | `{o_st['reasoning_chars']['mean']}c` / `{o_st['reasoning_chars']['p50']}c` / `{o_st['reasoning_chars']['max']}c` | `{t_st['reasoning_chars']['mean']}c` / `{t_st['reasoning_chars']['p50']}c` / `{t_st['reasoning_chars']['max']}c` | `{s_st['reasoning_chars']['mean']}c` / `{s_st['reasoning_chars']['p50']}c` / `{s_st['reasoning_chars']['max']}c` |",
        f"| 正文长度（均 / p50 / max 字符） | `{o_st['content_chars']['mean']}c` / `{o_st['content_chars']['p50']}c` / `{o_st['content_chars']['max']}c` | `{t_st['content_chars']['mean']}c` / `{t_st['content_chars']['p50']}c` / `{t_st['content_chars']['max']}c` | `{s_st['content_chars']['mean']}c` / `{s_st['content_chars']['p50']}c` / `{s_st['content_chars']['max']}c` |",
        "",
        "## 二、五维盲审裁判矩阵（已按 `is_reverse` 精确还原极性）",
        "",
        "| 裁判维度 | vs 前榜一 (`G:S:B` / 净胜) | vs 外部竞品 (`G:S:B` / 净胜) |",
        "|---|---:|---:|",
    ])
    for d in JUDGE_DIMS:
        dt = s["dimension_vs_submit_top"][d]
        ds = s["dimension_vs_sota"][d]
        sota_cell = f"`{ds['G']}:{ds['S']}:{ds['B']}` (`{ds['net']:+d}`)" if (ds["G"] + ds["S"] + ds["B"]) > 0 else "`N/A`"
        lines.append(f"| `{d}` | `{dt['G']}:{dt['S']}:{dt['B']}` (`{dt['net']:+d}`) | {sota_cell} |")

    lines.extend([
        "",
        "## 三、分渠道 × 协议 × 竞品模型切片",
        "",
        "| 渠道与协议 | 题数 | 竞品模型 | vs 前榜一 (`G:S:B`) | vs 竞品 (`G:S:B`) | 并行工具题 (`我/榜/竞`) | 均思考字符 (`我/榜/竞`) |",
        "|---|---:|---|---:|---:|---:|---:|",
    ])
    for ch in s["by_channel"]:
        sm = ",".join(f"{k}×{v}" for k, v in ch["sota_models"].items()) or "N/A"
        vt, vs = ch["vs_submit_top"], ch["vs_sota"]
        pc, mr = ch["parallel_tool_cases"], ch["mean_reasoning_chars"]
        lines.append(
            f"| `{ch['channel_key']}` | `{ch['cases']}` | `{sm}` | "
            f"`{vt['G']}:{vt['S']}:{vt['B']}` | `{vs['G']}:{vs['S']}:{vs['B']}` | "
            f"`{pc['ours']}/{pc['submit_top']}/{pc['sota']}` | "
            f"`{mr['ours']:.0f}/{mr['submit_top']:.0f}/{mr['sota']:.0f}` |"
        )

    lines.extend(["", "## 四、确定性提炼：做得好 vs 需改进", "", "### 已验证优势（下轮必须保底）"])
    for item in s["deterministic_strengths"] or ["（无明显单项净胜优势）"]:
        lines.append(f"- {item}")
    lines.extend(["", "### 已定位问题信号（待核查/定向补数据）"])
    for item in s["deterministic_posttrain_signals"] or ["（未触发确定性短板信号）"]:
        lines.append(f"- {item}")

    lines.extend([
        "",
        "## 五、20 题逐题速览",
        "",
        "| # | 渠道 | 协议 | vs榜首 | vs竞品 | 我方输出 | 榜首输出 | 竞品输出 | 诊断标签 |",
        "|---:|---|---|:-:|:-:|---|---|---|---|",
    ])
    for c in audit_doc["cases"]:
        o, t, so = c["ours"], c["submit_top"], c["sota"]
        sota_tag = (
            f"{so['finish_reason']} tc={so['tool_calls_count']} r={so['reasoning_chars']}c"
            if so.get("present")
            else "N/A"
        )
        lines.append(
            f"| #{c['idx']:02d} | `{c['channel_id']}` | `{c['eval_method']}` | "
            f"**`{c['verdict_vs_submit_top'] or '-'}`** | **`{c['verdict_vs_sota'] or '-'}`** | "
            f"`{o['finish_reason']}` tc={o['tool_calls_count']}{o['tool_call_names'][:2]} r={o['reasoning_chars']}c | "
            f"`{t['finish_reason']}` tc={t['tool_calls_count']}{t['tool_call_names'][:2]} r={t['reasoning_chars']}c | "
            f"{sota_tag} | `{','.join(c['diagnostic_tags']) or '-'}` |"
        )

    if deep_review and isinstance(deep_review.get("review"), dict):
        rv = deep_review["review"]
        lines.extend([
            "",
            f"## 六、Stage-2 深度语义尸检与定向造数蓝图（审核方：`{deep_review.get('reviewer')}` · 模型：`{deep_review.get('models')}`）",
            "",
            f"- **总体裁决**：`{rv.get('overall_verdict')}`",
            f"- **训练/部署诊断**：{rv.get('training_health_assessment_zh')}",
            "",
            "### 1. 必须保留的优势（防回归锚点）",
        ])
        for st_item in rv.get("strengths_to_preserve") or []:
            if isinstance(st_item, dict):
                lines.append(
                    f"- **{st_item.get('title_zh')}**（题号 `{st_item.get('case_indices')}`）："
                    f"{st_item.get('evidence_zh')} → 保底措施：{st_item.get('regression_guard_zh')}"
                )
        lines.extend(["", "### 2. 模板 / 推理侧修复项（零重训优先）"])
        for fx in rv.get("serving_or_template_fixes") or []:
            if isinstance(fx, dict):
                lines.append(f"- **[{fx.get('priority', 'P1')}] {fx.get('title_zh')}**：{fx.get('detail_zh')}")
        if not (rv.get("serving_or_template_fixes") or []):
            lines.append("- 本次未发现需要紧急修改的模板或推理层缺陷。")

        lines.extend(["", "### 3. 下轮定向造数蓝图（严格防污染：只造结构同构新题，严禁复用原题）"])
        for sp in rv.get("targeted_data_specs") or []:
            if isinstance(sp, dict):
                lines.append(
                    f"- **[{sp.get('priority', 'P1')}] `{sp.get('spec_id')}`（{sp.get('domain')}，建议 {sp.get('suggested_count')} 条，来源题号 `{sp.get('evidence_case_indices')}`）**"
                )
                lines.append(f"  - 能力短板：{sp.get('capability_gap_zh')}")
                lines.append(f"  - 目标正例行为：{sp.get('positive_behavior_zh')}")
                lines.append(f"  - 反例避坑：{sp.get('negative_antipattern_zh')}")
                lines.append(f"  - 验收条件：{sp.get('acceptance_check_zh')}")

        lines.extend(["", "### 4. 关键胜负题逐题尸检"])
        for item in rv.get("per_case_autopsy") or []:
            if isinstance(item, dict):
                lines.append(
                    f"- **Case #{item.get('case_idx')}**（`vs_top={item.get('vs_top')}`, `vs_sota={item.get('vs_sota')}`, "
                    f"归属=`{item.get('repair_owner')}`）：{item.get('why_won_or_lost_zh')} ｜ 建议：{item.get('action_zh')}"
                )

    lines.extend([
        "",
        "---",
        "> **防污染硬红线**：本报告及 `case_dossiers.md` 源自评测平台真实回传评测样本。下轮定向造数只能基于抽象能力短板构造**全新独立场景**，严禁直接复制或轻度改写这 20 题；新数据入训前必须使用 `forbidden_keys.json` / `red.py check-leak` 核验零重合。",
    ])
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# 4. Stage 2: Optional Isolated Deep-Review Worker (DeepSeek, Kimi, or Codex)
# ---------------------------------------------------------------------------

DEEP_REVIEW_REQUIRED_KEYS = {
    "submit_id",
    "overall_verdict",
    "training_health_assessment_zh",
    "strengths_to_preserve",
    "per_case_autopsy",
    "targeted_data_specs",
    "serving_or_template_fixes",
}


def build_deep_review_brief(
    *,
    submit_id: str,
    summary_json_path: Path,
    dossiers_md_path: Path,
    out_json_path: Path,
) -> str:
    summary_doc = json.loads(summary_json_path.read_text(encoding="utf-8")).get("summary") or {}
    summary_inline = json.dumps(summary_doc, ensure_ascii=False, indent=2)
    if len(summary_inline) > 9000:
        summary_inline = summary_inline[:9000] + "\n... [truncated; see return_audit.json]"

    dossiers_txt = dossiers_md_path.read_text(encoding="utf-8")
    if len(dossiers_txt) > 36000:
        dossiers_txt = (
            dossiers_txt[:36000]
            + f"\n\n[explicit_preview_truncation: original_chars={len(dossiers_txt)}, shown_chars=36000, preview_only=true; read full file at {dossiers_md_path}]"
        )

    return f"""你是 RSI 后训练体系的「回传样本深度复盘官」。请基于下面已脱敏的统计摘要与 20 题三方对照案卷（我方 Submit `{submit_id}` vs 前榜一 `submit_top` vs 外部商业竞品 `sota`），完成深度逐题尸检、训练排障判断与下轮定向造数蓝图。

## 1. 严格纪律与红线
1. **只读原始证据**：仅阅读下方内嵌内容或同目录的 `{summary_json_path}`、`{dossiers_md_path}`，**严禁**访问原始回传日志目录（return_logs）未脱敏文件、严禁修改任何项目代码或训练数据。
2. **反幻觉红线**：所有题号、工具名、字符数、裁判维度计数必须严格与事实一致；遇到 `[explicit_preview_truncation: ...]` 标记时，**不得**误判为模型输出截断，如需确认完整内容可 `Read` 本地 `{dossiers_md_path}`。
3. **防基准污染红线**：定向造数规格（`targeted_data_specs`）只能提炼**抽象能力缺口与通用场景原型**，严禁照抄回传原题文本或特定私有项目/文件名，每条规格必须显式标 `"do_not_copy_benchmark_prompt": true`。
4. **根因严区分**：每道关键胜负题必须标注 `repair_owner`：`serving_template`（模板/参数/部署层问题，不该靠重训解决）、`model_posttrain`（真实模型能力/行为分布短板，适合定向造数或调配比）、`judge_preference`（双方都对仅风格偏好差）、`strength_preserve`（我方明显做对的优势，下轮必须保底）。
5. **零凭据泄露**：严禁输出任何疑似密钥或 Token 原文。

## 2. Stage-1 确定性统计摘要
```json
{summary_inline}
```

## 3. 脱敏 20 题三方对照案卷（负题优先，其次胜题，最后平局）
{dossiers_txt}

## 4. 唯一交付文件
请立刻将严格合法的 JSON 写入 `{out_json_path}`（`per_case_autopsy` 必须覆盖全部负题 `B` 与关键胜题 `G`，双方均平局 `S` 的无差异题可跳过或一笔带过，保持 JSON 精炼高信噪比，并给出可执行的 `targeted_data_specs`）：

```json
{{
  "submit_id": "{submit_id}",
  "overall_verdict": "healthy_progress | mixed_needs_targeted_fix | regression_alert",
  "training_health_assessment_zh": "2-4 句明确回答：这次训练/权重融合/模板有没有出问题？最核心的进步与剩余风险是什么？",
  "strengths_to_preserve": [
    {{
      "title_zh": "优势标题",
      "case_indices": [3, 17],
      "evidence_zh": "基于三方对比的具体事实证据",
      "regression_guard_zh": "下轮训练/评测如何保底防退化"
    }}
  ],
  "serving_or_template_fixes": [
    {{
      "priority": "P0 | P1 | P2",
      "title_zh": "模板或部署层修复项（若无则返回空数组）",
      "detail_zh": "具体现象与改动建议"
    }}
  ],
  "per_case_autopsy": [
    {{
      "case_idx": 1,
      "vs_top": "G | S | B | null",
      "vs_sota": "G | S | B | null",
      "repair_owner": "serving_template | model_posttrain | judge_preference | strength_preserve",
      "what_happened_zh": "一句话说明该题上下文与三方分别做了什么",
      "why_won_or_lost_zh": "结合裁判五维打分指出真正的胜负根因",
      "action_zh": "具体对策（保持/修模板/造某类新数据/忽略风格噪声）"
    }}
  ],
  "targeted_data_specs": [
    {{
      "spec_id": "snake_case_spec_id",
      "priority": "P0 | P1 | P2",
      "domain": "ppt_parallel_tools | coding_agent | anthropic_protocol | direct_answer | etc",
      "evidence_case_indices": [1, 12, 17],
      "capability_gap_zh": "抽象后的模型能力缺口描述（不抄原题）",
      "positive_behavior_zh": "希望模型学到的正确多步/并行工具/收尾行为",
      "negative_antipattern_zh": "明确要规避的坏行为",
      "suggested_count": 64,
      "acceptance_check_zh": "可量化的离线验证与门禁标准",
      "do_not_copy_benchmark_prompt": true
    }}
  ]
}}
```
写完 `{out_json_path}` 并确认 JSON 合法后直接结束！
"""


def validate_deep_review_doc(path: Path, expected_submit_id: str) -> tuple[dict[str, Any] | None, str | None]:
    if not path.is_file():
        return None, "missing deep_review.json"
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        return None, f"invalid json: {exc}"
    if not isinstance(doc, dict):
        return None, "deep_review.json root must be object"
    missing = DEEP_REVIEW_REQUIRED_KEYS - set(doc.keys())
    if missing:
        return None, f"missing keys: {sorted(missing)}"
    if str(doc.get("submit_id")) != str(expected_submit_id):
        return None, f"submit_id mismatch: got {doc.get('submit_id')!r}, expected {expected_submit_id!r}"
    if doc.get("overall_verdict") not in ("healthy_progress", "mixed_needs_targeted_fix", "regression_alert"):
        return None, f"invalid overall_verdict: {doc.get('overall_verdict')!r}"
    for list_k in ("strengths_to_preserve", "per_case_autopsy", "targeted_data_specs", "serving_or_template_fixes"):
        if not isinstance(doc.get(list_k), list):
            return None, f"{list_k} must be a list"
    for idx, sp in enumerate(doc.get("targeted_data_specs") or []):
        if isinstance(sp, dict) and sp.get("do_not_copy_benchmark_prompt") is not True:
            return None, f"targeted_data_specs[{idx}] missing do_not_copy_benchmark_prompt=true"
    return sanitize_obj_for_receipt(doc), None


def _parse_codex_events(events_text: str) -> dict[str, Any]:
    thread_id = None
    turn_completed = False
    turn_failed = False
    usage: dict[str, Any] = {}
    for ln in events_text.splitlines():
        if not ln.strip():
            continue
        try:
            ev = json.loads(ln)
        except json.JSONDecodeError:
            continue
        et = ev.get("type")
        if et == "thread.started":
            thread_id = ev.get("thread_id")
        elif et == "turn.completed":
            turn_completed = True
            if isinstance(ev.get("usage"), dict):
                usage = ev["usage"]
        elif et == "turn.failed":
            turn_failed = True
    return {
        "thread_id": thread_id,
        "turn_completed": turn_completed,
        "turn_failed": turn_failed,
        "usage": usage,
    }


def run_deep_review(
    *,
    submit_id: str,
    out_dir: Path,
    reviewer: str = "deepseek",
    model: str = "",
    timeout_s: float = 360.0,
    launcher_override: Path | None = None,
    worker_cmd_override: list[str] | None = None,
) -> dict[str, Any]:
    """Run Stage-2 isolated semantic autopsy via configured reviewer worker."""
    reject_symlink_chain(out_dir)
    review_dir = out_dir / "deep_review"
    review_dir.mkdir(parents=True, exist_ok=True)

    # Copy ONLY sanitized Stage-1 artifacts into the isolated review workspace
    san_audit = review_dir / "return_audit.json"
    san_dossiers = review_dir / "case_dossiers.md"
    shutil.copy2(out_dir / "return_audit.json", san_audit)
    shutil.copy2(out_dir / "case_dossiers.md", san_dossiers)

    out_json = review_dir / "deep_review.json"
    brief = build_deep_review_brief(
        submit_id=submit_id,
        summary_json_path=san_audit,
        dossiers_md_path=san_dossiers,
        out_json_path=out_json,
    )
    _atomic_write_text(review_dir / "review_brief.md", brief)

    if reviewer in ("deepseek", "kimi"):
        prov_cfg = PROVIDER_DEFAULTS[reviewer]
        ds_model = model or str(prov_cfg["model"])
        expected_prefix = str(prov_cfg["model_prefix"]).lower()
        launcher = launcher_override or Path(prov_cfg["launcher"])
        if worker_cmd_override is None:
            run_provider_preflight(launcher, ds_model)

        cfg_dir = review_dir / ".claude-cfg"
        cfg_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
        os.chmod(cfg_dir, 0o700)
        env = os.environ.copy()
        env["CLAUDE_DEEPSEEK_CONFIG_DIR"] = str(cfg_dir)
        env["CLAUDE_KIMI_CONFIG_DIR"] = str(cfg_dir)
        env["LLM_GATEWAY_SKIP_PREFLIGHT"] = "1"

        cmd = (
            [*worker_cmd_override, str(review_dir), str(out_json)]
            if worker_cmd_override is not None
            else [
                str(launcher),
                "-p",
                brief,
                "--model",
                ds_model,
                "--permission-mode",
                "dontAsk",
                "--allowedTools",
                "Read,Write",
                "--output-format",
                "json",
            ]
        )
        rc, stdout, stderr, timed_out, elapsed = _run_subprocess_bounded(cmd, cwd=review_dir, env=env, timeout_s=timeout_s)
        sess = _parse_claude_session_output(stdout)

        low_out = (stdout + "\n" + stderr).lower()
        is_transient = (
            worker_cmd_override is None
            and not timed_out
            and (sess.get("is_error") is True or rc != 0)
            and any(m in low_out for m in _TRANSIENT_ERR_MARKERS)
        )
        if is_transient:
            time.sleep(2.0)
            rc, stdout, stderr, timed_out, elapsed2 = _run_subprocess_bounded(cmd, cwd=review_dir, env=env, timeout_s=timeout_s)
            elapsed = round(elapsed + elapsed2, 2)
            sess = _parse_claude_session_output(stdout)

        _atomic_write_text(review_dir / "ds_session_raw.json", stdout)
        if stderr:
            _atomic_write_text(review_dir / "ds_session.stderr.log", stderr)

        review_doc, review_err = validate_deep_review_doc(out_json, submit_id)
        recovered = False
        if (
            worker_cmd_override is None
            and not timed_out
            and rc == 0
            and review_doc is None
            and sess.get("session_id")
        ):
            c_cmd = [
                str(launcher),
                "-p",
                f"请立刻把对 Submit {submit_id} 的深度复盘结果按指定 Schema 写入 `{out_json}`（严格合法 JSON），然后结束。",
                "--continue",
                "--model",
                ds_model,
                "--permission-mode",
                "dontAsk",
                "--allowedTools",
                "Read,Write",
                "--output-format",
                "json",
            ]
            rc2, stdout2, stderr2, timed_out2, elapsed2 = _run_subprocess_bounded(
                c_cmd, cwd=review_dir, env=env, timeout_s=min(120.0, timeout_s)
            )
            elapsed = round(elapsed + elapsed2, 2)
            _atomic_write_text(review_dir / "ds_session_continue_raw.json", stdout2)
            if stderr2:
                _atomic_write_text(review_dir / "ds_session_continue.stderr.log", stderr2)
            if timed_out2:
                timed_out = True
            rc = rc2
            sess2 = _parse_claude_session_output(stdout2)
            if sess2["parsed"]:
                for k in ("input_tokens", "output_tokens", "cache_read_input_tokens", "cache_creation_input_tokens"):
                    sess.setdefault("usage", {})[k] = int(sess.get("usage", {}).get(k, 0)) + int(sess2.get("usage", {}).get(k, 0))
                if sess2.get("models"):
                    sess["models"] = sorted(set(sess.get("models") or []) | set(sess2["models"]))
                sess["is_error"] = sess2.get("is_error")
            review_doc, review_err = validate_deep_review_doc(out_json, submit_id)
            recovered = review_doc is not None

        shutil.rmtree(cfg_dir, ignore_errors=True)
        model_ok = (worker_cmd_override is not None) or any(expected_prefix in m.lower() for m in (sess.get("models") or []))
        ok = (
            not timed_out
            and rc == 0
            and sess.get("parsed") is True
            and sess.get("is_error") is False
            and bool(sess.get("session_id"))
            and model_ok
            and review_doc is not None
        )
        failure_reasons: list[str] = []
        if timed_out:
            failure_reasons.append(f"timeout>{timeout_s}s")
        if rc != 0:
            failure_reasons.append(f"rc={rc}")
        if sess.get("is_error") is not False:
            failure_reasons.append(f"is_error={sess.get('is_error')}")
        if not sess.get("session_id"):
            failure_reasons.append("missing_session_id")
        if not model_ok:
            failure_reasons.append(f"model_drift:{sess.get('models')}")
        if review_err:
            failure_reasons.append(review_err)

        meta = {
            "reviewer": reviewer,
            "ok": ok,
            "timed_out": timed_out,
            "recovered_via_continue": recovered,
            "rc": rc,
            "elapsed_s": elapsed,
            "session_id": sess.get("session_id"),
            "models": sess.get("models") or [],
            "usage": sess.get("usage") or {},
            "failure_reasons": failure_reasons,
            "review_json_path": str(out_json),
            "review": review_doc,
        }
    elif reviewer == "codex":
        launcher = launcher_override or DEFAULT_CODEX_LAUNCHER
        final_md = review_dir / "codex_final.md"
        task_path = review_dir / "review_brief.md"
        cmd = (
            [*worker_cmd_override, str(review_dir), str(out_json)]
            if worker_cmd_override is not None
            else [
                str(launcher),
                "--sandbox",
                "workspace-write",
                "-C",
                str(review_dir),
                "-o",
                str(final_md),
            ]
        )
        env = os.environ.copy()
        t0 = time.monotonic()
        import signal
        import subprocess

        with task_path.open("r", encoding="utf-8") as fin:
            proc = subprocess.Popen(
                cmd,
                cwd=str(review_dir),
                env=env,
                stdin=fin if worker_cmd_override is None else subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                start_new_session=True,
            )
            timed_out = False
            try:
                stdout, stderr = proc.communicate(timeout=timeout_s)
                rc = proc.returncode
            except subprocess.TimeoutExpired:
                timed_out = True
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                stdout, stderr = proc.communicate()
                rc = None
        elapsed = round(time.monotonic() - t0, 2)
        _atomic_write_text(review_dir / "codex_events.jsonl", stdout or "")
        if stderr:
            _atomic_write_text(review_dir / "codex_worker.log", stderr)
        ev_info = _parse_codex_events(stdout or "")
        review_doc, review_err = validate_deep_review_doc(out_json, submit_id)
        ok = (
            not timed_out
            and rc == 0
            and ev_info["turn_completed"]
            and not ev_info["turn_failed"]
            and review_doc is not None
        )
        failure_reasons = []
        if timed_out:
            failure_reasons.append(f"timeout>{timeout_s}s")
        if rc != 0:
            failure_reasons.append(f"rc={rc}")
        if not ev_info["turn_completed"]:
            failure_reasons.append("missing_turn_completed")
        if ev_info["turn_failed"]:
            failure_reasons.append("turn_failed")
        if review_err:
            failure_reasons.append(review_err)
        meta = {
            "reviewer": "codex",
            "ok": ok,
            "timed_out": timed_out,
            "rc": rc,
            "elapsed_s": elapsed,
            "session_id": ev_info["thread_id"],
            "models": ["cross-family-reviewer"],
            "usage": ev_info["usage"],
            "failure_reasons": failure_reasons,
            "review_json_path": str(out_json),
            "review": review_doc,
        }
    else:
        raise ValueError(f"Unsupported reviewer: {reviewer!r} (choose 'deepseek', 'kimi', or 'codex')")

    if meta["review"] is not None:
        # Copy validated deep_review.json up to out_dir and update RETURN_AUDIT_REPORT.md
        _atomic_write_text(out_dir / "deep_review.json", dump_canonical_json(meta["review"]))
        audit_doc = json.loads((out_dir / "return_audit.json").read_text(encoding="utf-8"))
        _atomic_write_text(
            out_dir / "RETURN_AUDIT_REPORT.md",
            render_return_audit_report_md(audit_doc, deep_review=meta),
        )

    return sanitize_obj_for_receipt(meta)


# ---------------------------------------------------------------------------
# 5. Platform Metrics Helper + CLI Entry Point
# ---------------------------------------------------------------------------


def _load_platform_metrics(result_json: Path | None, submit_id: str, fetch_live: bool) -> dict[str, Any]:
    if result_json and result_json.is_file():
        doc = json.loads(result_json.read_text(encoding="utf-8"))
        rankings = doc.get("published_rankings") or []
        by_ds = {str(r.get("dataset")): r for r in rankings if r.get("track") == "default"}
        row = by_ds.get("0") or next(iter(by_ds.values()), None)
        if row and isinstance(row.get("metrics"), dict):
            return {"rank": row.get("rank"), **row["metrics"]}
    if fetch_live:
        adapter_mod = os.environ.get("POSTTRAIN_LEADERBOARD_ADAPTER", "").strip()
        if not adapter_mod:
            return {}
        try:
            import importlib

            leaderboard_adapter = importlib.import_module(adapter_mod)
            found = leaderboard_adapter.rankings(str(submit_id))
            by_ds = {str(r.get("dataset")): r for r in found if r.get("track") == "default"}
            row = by_ds.get("0") or next(iter(by_ds.values()), None)
            if row and isinstance(row.get("metrics"), dict):
                return {"rank": row.get("rank"), **row["metrics"]}
        except Exception:
            return {}
    return {}


def run_return_audit_pipeline(
    *,
    submit_id: str | None,
    ceph_jsonl: Path | None,
    out_dir: Path,
    result_json: Path | None = None,
    ceph_logs_root: Path = DEFAULT_CEPH_LOGS_ROOT,
    fetch_rankings: bool = False,
    deep_review: str = "none",
    model: str = "",
    timeout_s: float = 360.0,
    output_receipt: Path | None = None,
    compare_paths: list[Path] | None = None,
    worker_cmd_override: list[str] | None = None,
) -> tuple[dict[str, Any], int]:
    reject_symlink_chain(out_dir)
    if output_receipt is not None:
        reject_symlink_chain(output_receipt)

    if ceph_jsonl is None:
        if not submit_id:
            raise ValueError("Must provide either --submit-id or --ceph-jsonl")
        ceph_jsonl = resolve_ceph_jsonl(submit_id, ceph_logs_root=ceph_logs_root)
    if not submit_id:
        submit_id = ceph_jsonl.parent.name

    platform_metrics = _load_platform_metrics(result_json, submit_id, fetch_rankings)
    audit_doc = audit_return_jsonl(
        ceph_jsonl=ceph_jsonl,
        submit_id=submit_id,
        out_dir=out_dir,
        platform_metrics=platform_metrics,
        compare_paths=compare_paths,
    )

    deep_meta: dict[str, Any] | None = None
    if deep_review and deep_review != "none":
        deep_meta = run_deep_review(
            submit_id=submit_id,
            out_dir=out_dir,
            reviewer=deep_review,
            model=model,
            timeout_s=timeout_s,
            worker_cmd_override=worker_cmd_override,
        )

    s = audit_doc["summary"]
    status = "pass"
    exit_code = 0
    if s["health_status"] == "fail":
        status = "blocked"
        exit_code = 2
    elif deep_meta is not None and deep_meta.get("timed_out"):
        status = "timeout"
        exit_code = 5
    elif deep_meta is not None and not deep_meta.get("ok"):
        status = "incomplete"
        exit_code = 3
    elif s["health_status"] == "warn":
        status = "flagged_review"
        exit_code = 4

    receipt: dict[str, Any] = {
        "v": 1,
        "schema": "eval-platform-return-audit-receipt-v1",
        "status": status,
        "submit_id": str(submit_id),
        "input_ceph_jsonl": str(ceph_jsonl),
        "input_sha256": audit_doc["input_sha256"],
        "sample_count": s["sample_count"],
        "health_status": s["health_status"],
        "serving_hard_fails": s["serving_hard_fails"],
        "serving_warnings": s["serving_warnings"],
        "gsb_20_counts": s["gsb_20_counts"],
        "gsb_20_sota_counts": s["gsb_20_sota_counts"],
        "platform_metrics": platform_metrics,
        "deep_review": (
            {
                "reviewer": deep_meta["reviewer"],
                "ok": deep_meta["ok"],
                "session_id": deep_meta.get("session_id"),
                "models": deep_meta.get("models"),
                "elapsed_s": deep_meta.get("elapsed_s"),
                "usage": deep_meta.get("usage"),
                "overall_verdict": (deep_meta.get("review") or {}).get("overall_verdict"),
                "targeted_data_specs_count": len((deep_meta.get("review") or {}).get("targeted_data_specs") or []),
                "failure_reasons": deep_meta.get("failure_reasons") or [],
            }
            if deep_meta is not None
            else None
        ),
        "outputs": {
            "return_audit_json": str(out_dir / "return_audit.json"),
            "report_md": str(out_dir / "RETURN_AUDIT_REPORT.md"),
            "case_dossiers_md": str(out_dir / "case_dossiers.md"),
            "forbidden_keys_json": str(out_dir / "forbidden_keys.json"),
            "deep_review_json": str(out_dir / "deep_review.json") if (out_dir / "deep_review.json").is_file() else None,
        },
        "generated_at": datetime.now(timezone.utc).isoformat(),
    }
    receipt = sanitize_obj_for_receipt(receipt)
    if output_receipt is not None:
        _write_immutable_receipt(output_receipt, receipt)

    return receipt, exit_code


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Eval-platform returned 20-case forensic audit & targeted data-spec generator.")
    ap.add_argument("--request", type=Path, default=None, help="Optional RSI v1.1 JSON request file.")
    ap.add_argument("--submit-id", default=None, help="Submission ID (resolves under --ceph-logs-root).")
    ap.add_argument("--ceph-jsonl", type=Path, default=None, help="Explicit path to returned dynamic_*.jsonl.")
    ap.add_argument("--ceph-logs-root", type=Path, default=DEFAULT_CEPH_LOGS_ROOT)
    ap.add_argument("--result-json", type=Path, default=None, help="Optional platform result.json for full-suite context.")
    ap.add_argument("--fetch-rankings", action="store_true", help="Read-only fetch live rankings via $POSTTRAIN_LEADERBOARD_ADAPTER.")
    ap.add_argument("--out-dir", type=Path, default=None, help="Output directory (must be real path, no symlinks).")
    ap.add_argument("--output", type=Path, default=None, help="Optional immutable JSON receipt path.")
    ap.add_argument(
        "--deep-review",
        choices=["none", "deepseek", "kimi", "codex"],
        default="none",
        help="Optional Stage-2 semantic autopsy & targeted data-spec worker (default: none = 0-token Stage 1 only).",
    )
    ap.add_argument("--model", default="", help="Override DeepSeek model ID when --deep-review=deepseek.")
    ap.add_argument("--timeout", type=float, default=360.0, help="Stage-2 worker timeout in seconds (default: 360).")
    args = ap.parse_args(argv)

    try:
        if args.request is not None:
            req = json.loads(args.request.read_text(encoding="utf-8"))
            if not isinstance(req, dict):
                raise ValueError("request must be a JSON object")
            submit_id = req.get("submit_id") or args.submit_id
            ceph_jsonl = Path(req["ceph_jsonl"]) if req.get("ceph_jsonl") else args.ceph_jsonl
            out_dir = Path(req["out_dir"]) if req.get("out_dir") else args.out_dir
            result_json = Path(req["result_json"]) if req.get("result_json") else args.result_json
            deep_review = str(req.get("deep_review") or args.deep_review)
            fetch_rankings = bool(req.get("fetch_rankings", args.fetch_rankings))
            model = str(req.get("model") or args.model)
            timeout_s = float(req.get("timeout", args.timeout))
        else:
            submit_id = args.submit_id
            ceph_jsonl = args.ceph_jsonl
            out_dir = args.out_dir
            result_json = args.result_json
            deep_review = args.deep_review
            fetch_rankings = args.fetch_rankings
            model = args.model
            timeout_s = args.timeout

        if out_dir is None:
            raise ValueError("--out-dir is required")

        receipt, rc = run_return_audit_pipeline(
            submit_id=submit_id,
            ceph_jsonl=ceph_jsonl,
            out_dir=out_dir,
            result_json=result_json,
            ceph_logs_root=args.ceph_logs_root,
            fetch_rankings=fetch_rankings,
            deep_review=deep_review,
            model=model,
            timeout_s=timeout_s,
            output_receipt=args.output,
        )
        print(json.dumps(receipt, ensure_ascii=False, indent=2))
        return rc
    except (OSError, ValueError, RuntimeError, json.JSONDecodeError) as exc:
        print(
            json.dumps({"status": "RETURN_AUDIT_ERROR", "error": f"{type(exc).__name__}: {exc}"}, ensure_ascii=False),
            file=sys.stderr,
        )
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
