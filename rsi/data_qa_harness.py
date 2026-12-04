#!/usr/bin/env python3
"""Parallel Map-Reduce Sandbox Data QA Harness (posttrain-rsi-ops RSI v1.1).

Architecture:
  Stage 1 (Prep, 0-token): Single-pass index + swift_data_gate + audit_rules +
           semantic signals + per-slice stratified sample packs (`data_qa_tools.py`).
  Stage 2 (Map, N-way parallel): Concurrent read-only sandboxed slice workers
           (each with isolated per-worker config dir, O(1) `fetch`/`query`
           tools, strict probe budget, process-group timeout cleanup, and full
           `session_id` + `modelUsage` verification).
  Stage 3 (Reduce, deterministic): Aggregates all `slice_report.json` + global prep
           stats into `QA_REPORT.md`, `qa_report.json`, and an immutable canonical
           `ds_data_qa_receipt.json` bound by `input_sha256` & `reached_eof`.

CLI Contract (matches rsi/registry.py, rsi/sandbox.py, rsi/eval_sanity.py):
  - Supports `--request <req.json> --output <receipt.json>` OR direct CLI flags.
  - Refuses symlinks on output/work paths; refuses overwriting a differing receipt.
  - Stdout emits ONE machine-readable canonical JSON receipt.
  - Exit codes: 0=pass, 2=blocked/invalid, 3=incomplete, 4=flagged_review, 5=timeout.

Zero third-party dependencies (Python 3.10+ stdlib only).
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
RSI_DIR = Path(__file__).resolve().parent
if str(RSI_DIR) not in sys.path:
    sys.path.insert(0, str(RSI_DIR))

from contract import dump_canonical_json  # noqa: E402
from data_qa_tools import (  # noqa: E402
    reject_symlink_chain,
    run_prep,
    sanitize_obj_for_receipt,
)

DEFAULT_DEEPSEEK_LAUNCHER = Path(
    os.environ.get("DATA_QA_DEEPSEEK_LAUNCHER", str(REPO_ROOT / "scripts" / "deepseek-worker"))
)
DEFAULT_KIMI_LAUNCHER = Path(
    os.environ.get("DATA_QA_KIMI_LAUNCHER", str(REPO_ROOT / "scripts" / "kimi-worker"))
)
PROVIDER_DEFAULTS: dict[str, dict[str, Any]] = {
    "deepseek": {
        "launcher": DEFAULT_DEEPSEEK_LAUNCHER,
        "model": os.environ.get("DATA_QA_DEEPSEEK_MODEL", "deepseek-v4.1-flash-1017"),
        "model_prefix": "deepseek",
    },
    "kimi": {
        "launcher": DEFAULT_KIMI_LAUNCHER,
        "model": os.environ.get("DATA_QA_KIMI_MODEL", "kimi-k3.1-pro"),
        "model_prefix": "kimi",
    },
}
RUBRIC_SKILL = REPO_ROOT / "skills" / "ds-data-qa" / "SKILL.md"
SWIFT_CONTRACT = REPO_ROOT / "skills" / "base-preserving-sft-mix" / "references" / "ms-swift-4.5.2-rsi-contract.md"
DATA_QA_TOOLS_PY = RSI_DIR / "data_qa_tools.py"

SLICE_REQUIRED_KEYS = {
    "slice_id",
    "verdict",
    "scores",
    "summary_zh",
    "issues",
    "gold_examples",
}
SCORE_DIMS = ("completion", "reasoning", "protocol", "purity", "rsi_value")
VALID_VERDICTS = {"pass", "conditional", "block"}
VALID_SEVERITIES = {"P0", "P1", "P2"}


def _write_immutable_receipt(path: Path, receipt: dict[str, Any]) -> None:
    reject_symlink_chain(path)
    text = dump_canonical_json(sanitize_obj_for_receipt(receipt))
    if path.exists():
        if path.read_text(encoding="utf-8") == text:
            return
        raise RuntimeError(f"Refusing to overwrite a different receipt: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f".{path.name}.{os.getpid()}.tmp"
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def _atomic_write_text(path: Path, text: str) -> None:
    reject_symlink_chain(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f".{path.name}.{os.getpid()}.tmp"
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def _run_subprocess_bounded(
    cmd: list[str],
    *,
    cwd: Path,
    env: dict[str, str],
    timeout_s: float,
) -> tuple[int | None, str, str, bool, float]:
    """Run subprocess in its own process group and SIGKILL cleanly on timeout."""
    t0 = time.monotonic()
    proc = subprocess.Popen(
        cmd,
        cwd=str(cwd),
        env=env,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        start_new_session=True,
    )
    timed_out = False
    try:
        stdout, stderr = proc.communicate(timeout=timeout_s)
        rc: int | None = proc.returncode
    except subprocess.TimeoutExpired:
        timed_out = True
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        stdout, stderr = proc.communicate()
        rc = None
    return rc, stdout or "", stderr or "", timed_out, round(time.monotonic() - t0, 2)


def run_provider_preflight(launcher: Path, model: str) -> dict[str, Any]:
    """Single zero-token preflight before fanning out N concurrent workers."""
    env = os.environ.copy()
    env["LLM_GATEWAY_PREFLIGHT_ONLY"] = "1"
    rc, stdout, stderr, timed_out, elapsed = _run_subprocess_bounded(
        [str(launcher), "--model", model],
        cwd=REPO_ROOT,
        env=env,
        timeout_s=30.0,
    )
    if timed_out or rc != 0:
        raise RuntimeError(f"Provider preflight failed (rc={rc}, timed_out={timed_out}): {stderr.strip()[:300]}")
    data = json.loads(stdout)
    if data.get("status") != "ok":
        raise RuntimeError(f"Provider preflight unexpected payload: {stdout[:300]}")
    data["elapsed_s"] = elapsed
    return data


def build_slice_brief(
    *,
    slice_id: str,
    prep_dir: Path,
    slice_dir: Path,
    dataset: Path,
    focus: str,
    max_followup_probes: int = 2,
) -> str:
    stats_path = slice_dir / "slice_stats.json"
    stats_inline = stats_path.read_text(encoding="utf-8") if stats_path.is_file() else "{}"
    if len(stats_inline) > 7000:
        stats_inline = stats_inline[:7000] + "\n... [truncated; full file at slice_stats.json]"
    digest_path = slice_dir / "samples_digest.md"
    digest_inline = digest_path.read_text(encoding="utf-8") if digest_path.is_file() else ""
    if len(digest_inline) > 26000:
        digest_inline = (
            digest_inline[:26000]
            + f"\n\n[explicit_preview_truncation: original_chars={len(digest_inline)}, shown_chars=26000, preview_only=true; full file at {digest_path}]"
        )
    ov_inline = "{}"
    pm_path = prep_dir / "prep_manifest.json"
    if pm_path.is_file():
        try:
            pm = json.loads(pm_path.read_text(encoding="utf-8"))
            ov_inline = json.dumps(pm.get("val_overlap") or {}, ensure_ascii=False)
        except Exception:
            pass
    return f"""你是 RSI 体系的并发「分片数据质量审查官（Slice Data QA Worker）」，当前负责只读抽审数据分片 **`{slice_id}`**。

## 1. 全量统计与分层样本已全部内嵌（零冗余 Read，直接审阅！）
- 原始数据集（只读，**严禁全量重扫**）：`{dataset}`
- 全局验证集重叠摘要：`{ov_inline}`
- **唯一需写入的文件**：`{slice_dir / 'slice_report.json'}`（人类可读 Markdown 报告由编排器自动渲染，**无需另写 `SLICE_QA.md`**！）
- 本轮重点关注：{focus}

### A. 本分片确定性全量统计 (`slice_stats.json`)
```json
{stats_inline}
```

### B. 本分片分层抽样原文摘要 (`samples_digest.md`)
{digest_inline}

## 2. 毫秒级按需深挖工具（仅对有疑问的 1–2 个点调用，至多 {max_followup_probes} 次！）
- O(1) 毫秒查行（`row_offsets.bin` 直接 `seek`）：
  `python3 {DATA_QA_TOOLS_PY} fetch --prep-dir {prep_dir} --rows <行号1,行号2> --mode turns --turns 0,1,-2,-1 --max-chars 2000`
- 分片内快速检索：
  `python3 {DATA_QA_TOOLS_PY} query --prep-dir {prep_dir} --slice {slice_id} --flag <flag_name> --limit 10`
  `python3 {DATA_QA_TOOLS_PY} query --prep-dir {prep_dir} --slice {slice_id} --regex "<pattern>" --max-scan 300 --limit 10`

## 3. 评审标准与红线（目标 2–4 轮内极速交付）
- **五维评分（0–5 分）**：`completion`（完成度/闭环/无半路截断）、`reasoning`（思考-行动一致/无思考外泄/无空思考刷量）、`protocol`（掩码与格式契约）、`purity`（分域纯度/无凭据与隐私路径/无有害安全样本）、`rsi_value`（RSI 增量价值与配比建议）。
- **反幻觉红线**：所有计数与占比必须直接来自上方统计或实际执行的 `data_qa_tools.py` 输出，严禁编造；看到 `[explicit_preview_truncation: ...]` 不得误判为原样本截断。
- **已核验的非缺陷口径（禁止误报）**：Qwen3.8 多模态在 `ms-swift 4.5.2/4.6.1` 中，文本工具返回走 `role="user"` 内嵌 `<tool_response>`、图像工具返回走 `role="tool"` `<image>`，完全合法无训推偏移；若由外部 `source_index` 分片，不要把缺顶层 `channel` 单独判成分片 P0。
- **安全红线**：严禁在 JSON 中回显任何疑似密钥/Token 原文。

## 4. 立即写入 `{slice_dir / 'slice_report.json'}`（严格合法 JSON，精炼高密度）
```json
{{
  "slice_id": "{slice_id}",
  "verdict": "pass | conditional | block",
  "scores": {{
    "completion": 0.0,
    "reasoning": 0.0,
    "protocol": 0.0,
    "purity": 0.0,
    "rsi_value": 0.0
  }},
  "summary_zh": "1-2句中文核心结论与增配/清洗/剔除建议",
  "issues": [
    {{
      "severity": "P0 | P1 | P2",
      "code": "snake_case_code",
      "title_zh": "问题标题",
      "count": 0,
      "share_pct": 0.0,
      "sample_rows": [123],
      "evidence_zh": "基于统计或 fetch 的具体事实（精炼）",
      "recommendation_zh": "可执行处置建议"
    }}
  ],
  "gold_examples": [
    {{
      "row": 123,
      "why_good_zh": "说明为什么是标杆好样本"
    }}
  ],
  "new_python_checks_to_promote": [
    {{
      "name": "snake_case_rule_name",
      "severity": "P0 | P1 | P2",
      "why_zh": "为什么需要沉淀到自动化 Python 检查",
      "sketch": "一行检测逻辑描述"
    }}
  ]
}}
```
使用 `Write` 落盘 `{slice_dir / 'slice_report.json'}` 并确保 JSON 合法后直接结束！
"""


def _validate_slice_report(path: Path, expected_slice_id: str) -> tuple[dict[str, Any] | None, str | None]:
    if not path.is_file():
        return None, "missing slice_report.json"
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        return None, f"invalid json: {exc}"
    if not isinstance(doc, dict):
        return None, "slice_report.json root must be object"
    missing = SLICE_REQUIRED_KEYS - set(doc.keys())
    if missing:
        return None, f"missing required keys: {sorted(missing)}"
    if str(doc.get("slice_id")) != expected_slice_id:
        return None, f"slice_id mismatch: got {doc.get('slice_id')!r}, expected {expected_slice_id!r}"
    if doc.get("verdict") not in VALID_VERDICTS:
        return None, f"invalid verdict: {doc.get('verdict')!r}"
    scores = doc.get("scores")
    if not isinstance(scores, dict):
        return None, "scores must be an object"
    for dim in SCORE_DIMS:
        val = scores.get(dim)
        if isinstance(val, bool) or not isinstance(val, (int, float)) or not (0.0 <= float(val) <= 5.0):
            return None, f"invalid score for {dim}: {val!r}"
    if not isinstance(doc.get("issues"), list) or not isinstance(doc.get("gold_examples"), list):
        return None, "issues and gold_examples must be lists"
    return sanitize_obj_for_receipt(doc), None


def _parse_claude_session_output(raw_stdout: str) -> dict[str, Any]:
    info: dict[str, Any] = {
        "parsed": False,
        "is_error": None,
        "session_id": None,
        "models": [],
        "usage": {},
        "total_cost_usd": None,
        "num_turns": None,
    }
    try:
        payload = json.loads(raw_stdout)
    except json.JSONDecodeError as exc:
        info["parse_error"] = str(exc)
        return info
    if not isinstance(payload, dict):
        info["parse_error"] = "non-object stdout json"
        return info
    info["parsed"] = True
    info["is_error"] = payload.get("is_error")
    info["session_id"] = payload.get("session_id")
    info["num_turns"] = payload.get("num_turns")
    info["total_cost_usd"] = payload.get("total_cost_usd")
    mu = payload.get("modelUsage")
    if isinstance(mu, dict):
        info["models"] = sorted(mu.keys())
        agg = {
            "input_tokens": 0,
            "output_tokens": 0,
            "cache_read_input_tokens": 0,
            "cache_creation_input_tokens": 0,
        }
        for stats in mu.values():
            if isinstance(stats, dict):
                agg["input_tokens"] += int(stats.get("inputTokens") or stats.get("input_tokens") or 0)
                agg["output_tokens"] += int(stats.get("outputTokens") or stats.get("output_tokens") or 0)
                agg["cache_read_input_tokens"] += int(
                    stats.get("cacheReadInputTokens") or stats.get("cache_read_input_tokens") or 0
                )
                agg["cache_creation_input_tokens"] += int(
                    stats.get("cacheCreationInputTokens") or stats.get("cache_creation_input_tokens") or 0
                )
        info["usage"] = agg
    elif isinstance(payload.get("usage"), dict):
        u = payload["usage"]
        info["usage"] = {
            "input_tokens": int(u.get("input_tokens") or 0),
            "output_tokens": int(u.get("output_tokens") or 0),
            "cache_read_input_tokens": int(u.get("cache_read_input_tokens") or 0),
            "cache_creation_input_tokens": int(u.get("cache_creation_input_tokens") or 0),
        }
    return info


_TRANSIENT_API_ERR_MARKERS = (
    "socket connection was closed",
    "econnreset",
    "etimedout",
    "429",
    "502",
    "503",
    "504",
    "overloaded",
    "fetch failed",
)


def _render_slice_md(rep: dict[str, Any]) -> str:
    """Deterministically render SLICE_QA.md from validated slice_report.json (0 LLM tokens)."""
    sc = rep["scores"]
    lines = [
        f"# 分片质检报告 — `{rep['slice_id']}`（判定：`{rep['verdict']}`）",
        "",
        f"- **五维得分**：completion `{sc['completion']}` · reasoning `{sc['reasoning']}` · protocol `{sc['protocol']}` · purity `{sc['purity']}` · rsi_value `{sc['rsi_value']}`",
        f"- **核心结论**：{rep.get('summary_zh') or ''}",
        "",
        "## 问题清单",
        "",
    ]
    for iss in rep.get("issues") or []:
        lines.append(
            f"- **[{iss.get('severity')}] `{iss.get('code')}`**（{iss.get('count', 0)} 条，样例 `{iss.get('sample_rows', [])[:5]}`）："
            f"{iss.get('evidence_zh', '')} → 建议：{iss.get('recommendation_zh', '')}"
        )
    if not (rep.get("issues") or []):
        lines.append("- 无显著问题。")
    lines.extend(["", "## 标杆样例", ""])
    for g in rep.get("gold_examples") or []:
        lines.append(f"- Row `{g.get('row')}`：{g.get('why_good_zh', '')}")
    return "\n".join(lines) + "\n"


def _try_load_completed_slice(
    *,
    slice_info: dict[str, Any],
    require_deepseek_model: bool,
    expected_model_prefix: str = "deepseek",
) -> dict[str, Any] | None:
    """Reuse an already verified slice result when --resume is enabled."""
    s_id = slice_info["slice_id"]
    s_dir = Path(slice_info["slice_dir"])
    raw_path = s_dir / "ds_session_raw.json"
    report_path = s_dir / "slice_report.json"
    md_path = s_dir / "SLICE_QA.md"
    if not (raw_path.is_file() and report_path.is_file()):
        return None
    sess = _parse_claude_session_output(raw_path.read_text(encoding="utf-8", errors="ignore"))
    report_doc, report_err = _validate_slice_report(report_path, s_id)
    pfx = expected_model_prefix.lower()
    model_ok = (not require_deepseek_model) or any(pfx in m.lower() for m in (sess.get("models") or []))
    if (
        report_doc is None
        or report_err is not None
        or not sess.get("parsed")
        or sess.get("is_error") is not False
        or not sess.get("session_id")
        or not model_ok
    ):
        return None
    if not (md_path.is_file() and md_path.stat().st_size > 40):
        _atomic_write_text(md_path, _render_slice_md(report_doc))
    return sanitize_obj_for_receipt({
        "slice_id": s_id,
        "ok": True,
        "timed_out": False,
        "recovered_via_continue": False,
        "resumed_from_cache": True,
        "rc": 0,
        "elapsed_s": 0.0,
        "session_id": sess.get("session_id"),
        "is_error": False,
        "models": sess.get("models") or [],
        "num_turns": sess.get("num_turns"),
        "usage": sess.get("usage") or {},
        "failure_reasons": [],
        "slice_report": report_doc,
        "slice_report_path": str(report_path),
        "slice_md_path": str(md_path),
    })


def _run_one_slice_worker(
    *,
    slice_info: dict[str, Any],
    prep_dir: Path,
    dataset: Path,
    focus: str,
    model: str,
    launcher: Path,
    worker_timeout: float,
    max_followup_probes: int,
    worker_cmd_override: list[str] | None,
    require_deepseek_model: bool,
    expected_model_prefix: str = "deepseek",
    launch_delay_s: float = 0.0,
) -> dict[str, Any]:
    if launch_delay_s > 0:
        time.sleep(launch_delay_s)
    s_id = slice_info["slice_id"]
    s_dir = Path(slice_info["slice_dir"])
    brief = build_slice_brief(
        slice_id=s_id,
        prep_dir=prep_dir,
        slice_dir=s_dir,
        dataset=dataset,
        focus=focus,
        max_followup_probes=max_followup_probes,
    )
    _atomic_write_text(s_dir / "slice_brief.md", brief)

    # Isolated config dir per parallel worker so concurrent Claude Code sessions NEVER contend!
    cfg_dir = s_dir / ".claude-cfg"
    cfg_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
    os.chmod(cfg_dir, 0o700)

    env = os.environ.copy()
    env["CLAUDE_DEEPSEEK_CONFIG_DIR"] = str(cfg_dir)
    env["CLAUDE_KIMI_CONFIG_DIR"] = str(cfg_dir)
    env["LLM_GATEWAY_SKIP_PREFLIGHT"] = "1"
    env["DATA_QA_SLICE_ID"] = s_id
    env["DATA_QA_SLICE_DIR"] = str(s_dir)
    env["DATA_QA_PREP_DIR"] = str(prep_dir)

    if worker_cmd_override is not None:
        cmd = [*worker_cmd_override, s_id, str(s_dir), str(prep_dir)]
    else:
        cmd = [
            str(launcher),
            "-p",
            brief,
            "--model",
            model,
            "--permission-mode",
            "dontAsk",
            "--allowedTools",
            "Read,Grep,Glob,Bash,Write",
            "--output-format",
            "json",
        ]

    rc, stdout, stderr, timed_out, elapsed = _run_subprocess_bounded(
        cmd,
        cwd=s_dir,
        env=env,
        timeout_s=worker_timeout,
    )
    sess = _parse_claude_session_output(stdout)

    # Automatic 1-time retry on transient gateway socket/5xx error OR silent socket stall timeout
    low_out = (stdout + "\n" + stderr).lower()
    is_transient_err = (
        not timed_out
        and (sess.get("is_error") is True or rc != 0)
        and any(m in low_out for m in _TRANSIENT_API_ERR_MARKERS)
    )
    is_silent_stall = timed_out and (not stdout.strip()) and (not (s_dir / "slice_report.json").is_file())
    if worker_cmd_override is None and (is_transient_err or is_silent_stall):
        time.sleep(2.0)
        rc_r, stdout_r, stderr_r, timed_out_r, elapsed_r = _run_subprocess_bounded(
            cmd,
            cwd=s_dir,
            env=env,
            timeout_s=worker_timeout,
        )
        rc, stdout, stderr, timed_out = rc_r, stdout_r, stderr_r, timed_out_r
        elapsed = round(elapsed + elapsed_r, 2)
        sess = _parse_claude_session_output(stdout)

    _atomic_write_text(s_dir / "ds_session_raw.json", stdout)
    if stderr:
        _atomic_write_text(s_dir / "ds_session.stderr.log", stderr)
    report_path = s_dir / "slice_report.json"
    md_path = s_dir / "SLICE_QA.md"
    report_doc, report_err = _validate_slice_report(report_path, s_id)

    # One-shot --continue recovery if session ended cleanly without writing slice_report.json
    recovered = False
    if (
        worker_cmd_override is None
        and not timed_out
        and rc == 0
        and report_doc is None
        and sess.get("session_id")
    ):
        cont_prompt = (
            f"请立刻把对分片 {s_id} 的审数结果按要求写入 `{report_path}`（严格合法 JSON）"
            f"和 `{md_path}`，不要再执行新扫描。"
        )
        c_cmd = [
            str(launcher),
            "-p",
            cont_prompt,
            "--continue",
            "--model",
            model,
            "--permission-mode",
            "dontAsk",
            "--allowedTools",
            "Read,Write,Bash",
            "--output-format",
            "json",
        ]
        rc2, stdout2, stderr2, timed_out2, elapsed2 = _run_subprocess_bounded(
            c_cmd,
            cwd=s_dir,
            env=env,
            timeout_s=min(120.0, worker_timeout),
        )
        elapsed = round(elapsed + elapsed2, 2)
        _atomic_write_text(s_dir / "ds_session_continue_raw.json", stdout2)
        if stderr2:
            _atomic_write_text(s_dir / "ds_session_continue.stderr.log", stderr2)
        if timed_out2:
            timed_out = True
        rc = rc2
        sess2 = _parse_claude_session_output(stdout2)
        if sess2["parsed"]:
            # Combine usage from both turns
            for k in ("input_tokens", "output_tokens", "cache_read_input_tokens", "cache_creation_input_tokens"):
                sess.setdefault("usage", {})[k] = int(sess.get("usage", {}).get(k, 0)) + int(sess2.get("usage", {}).get(k, 0))
            if sess2.get("models"):
                sess["models"] = sorted(set(sess.get("models") or []) | set(sess2["models"]))
            sess["is_error"] = sess2.get("is_error")
        report_doc, report_err = _validate_slice_report(report_path, s_id)
        recovered = report_doc is not None

    # Auto-render SLICE_QA.md deterministically from slice_report.json if DS didn't write it
    if report_doc is not None and not (md_path.is_file() and md_path.stat().st_size > 40):
        _atomic_write_text(md_path, _render_slice_md(report_doc))

    # Clean up temporary .claude-cfg after worker exits so runtime dirs stay compact
    shutil.rmtree(cfg_dir, ignore_errors=True)

    pfx = expected_model_prefix.lower()
    model_ok = (not require_deepseek_model) or any(pfx in m.lower() for m in (sess.get("models") or []))
    md_ok = md_path.is_file() and md_path.stat().st_size > 40
    session_ok = (
        not timed_out
        and rc == 0
        and sess.get("parsed") is True
        and sess.get("is_error") is False
        and bool(sess.get("session_id"))
        and model_ok
    )
    ok = session_ok and (report_doc is not None) and md_ok

    failure_reasons: list[str] = []
    if timed_out:
        failure_reasons.append(f"timeout>{worker_timeout}s")
    if rc != 0:
        failure_reasons.append(f"rc={rc}")
    if sess.get("is_error") is not False:
        failure_reasons.append(f"is_error={sess.get('is_error')}")
    if not sess.get("session_id"):
        failure_reasons.append("missing_session_id")
    if not model_ok:
        failure_reasons.append(f"model_drift:{sess.get('models')}")
    if report_err:
        failure_reasons.append(report_err)
    if not md_ok:
        failure_reasons.append("missing_or_short_SLICE_QA.md")

    return sanitize_obj_for_receipt({
        "slice_id": s_id,
        "ok": ok,
        "timed_out": timed_out,
        "recovered_via_continue": recovered,
        "rc": rc,
        "elapsed_s": elapsed,
        "session_id": sess.get("session_id"),
        "is_error": sess.get("is_error"),
        "models": sess.get("models") or [],
        "num_turns": sess.get("num_turns"),
        "usage": sess.get("usage") or {},
        "failure_reasons": failure_reasons,
        "slice_report": report_doc,
        "slice_report_path": str(report_path) if report_path.is_file() else None,
        "slice_md_path": str(md_path) if md_path.is_file() else None,
    })


def _reduce_reports(
    *,
    manifest: dict[str, Any],
    worker_results: list[dict[str, Any]],
    out_dir: Path,
    workers_requested: int,
    provider: str,
    model: str,
    total_elapsed_s: float,
) -> tuple[dict[str, Any], str, dict[str, Any], int]:
    """Deterministically merge prep_manifest + all slice reports into QA_REPORT + receipt."""
    by_slice = {r["slice_id"]: r for r in worker_results}
    ordered_slices = [s["slice_id"] for s in manifest["slices"]]

    channel_scores: dict[str, Any] = {}
    all_issues: list[dict[str, Any]] = []
    gold_examples: list[dict[str, Any]] = []
    promoted_checks: list[dict[str, Any]] = []
    seen_promoted: set[str] = set()

    tok_totals = {
        "input_tokens": 0,
        "output_tokens": 0,
        "cache_read_input_tokens": 0,
        "cache_creation_input_tokens": 0,
    }
    weighted_dim_num: dict[str, float] = {d: 0.0 for d in SCORE_DIMS}
    weighted_den = 0.0

    any_timeout = any(r["timed_out"] for r in worker_results)
    failed_slices = [r["slice_id"] for r in worker_results if not r["ok"]]
    structural_incomplete = (
        not manifest.get("reached_eof")
        or int(manifest.get("rows_scanned") or 0) == 0
        or int(manifest.get("malformed_count") or 0) > 0
        or bool(failed_slices)
    )

    slice_meta_by_id = {s["slice_id"]: s for s in manifest["slices"]}
    for s_id in ordered_slices:
        wr = by_slice[s_id]
        s_meta = slice_meta_by_id[s_id]
        u = wr.get("usage") or {}
        for k in tok_totals:
            tok_totals[k] += int(u.get(k) or 0)

        rep = wr.get("slice_report")
        if not isinstance(rep, dict):
            continue
        scores = rep["scores"]
        avg_s = round(sum(float(scores[d]) for d in SCORE_DIMS) / len(SCORE_DIMS), 2)
        w = max(0.01, float(s_meta.get("supervised_chars_share_pct") or 1.0))
        weighted_den += w
        for d in SCORE_DIMS:
            weighted_dim_num[d] += float(scores[d]) * w

        channel_scores[s_id] = {
            **{d: round(float(scores[d]), 2) for d in SCORE_DIMS},
            "mean": avg_s,
            "verdict": rep["verdict"],
            "rows": s_meta["rows"],
            "supervised_chars_share_pct": s_meta["supervised_chars_share_pct"],
            "summary_zh": rep.get("summary_zh") or "",
        }
        for iss in rep.get("issues") or []:
            if not isinstance(iss, dict):
                continue
            sev = str(iss.get("severity") or "P2").upper()
            if sev not in VALID_SEVERITIES:
                sev = "P2"
            all_issues.append({
                "severity": sev,
                "slice_id": s_id,
                "code": str(iss.get("code") or "unspecified"),
                "title_zh": str(iss.get("title_zh") or iss.get("code") or ""),
                "count": int(iss.get("count") or 0),
                "share_pct": float(iss.get("share_pct") or 0.0),
                "sample_rows": list(iss.get("sample_rows") or [])[:10],
                "evidence_zh": str(iss.get("evidence_zh") or ""),
                "recommendation_zh": str(iss.get("recommendation_zh") or ""),
            })
        for g in rep.get("gold_examples") or []:
            if isinstance(g, dict):
                gold_examples.append({
                    "slice_id": s_id,
                    "row": g.get("row"),
                    "why_good_zh": str(g.get("why_good_zh") or ""),
                })
        for p in rep.get("new_python_checks_to_promote") or []:
            if isinstance(p, dict):
                pname = str(p.get("name") or "").strip()
                if pname and pname not in seen_promoted:
                    seen_promoted.add(pname)
                    promoted_checks.append({
                        "name": pname,
                        "severity": str(p.get("severity") or "P1"),
                        "from_slice": s_id,
                        "why_zh": str(p.get("why_zh") or ""),
                        "sketch": str(p.get("sketch") or ""),
                    })

    # Add deterministic global val-overlap issue if detected in prep
    val_ov = manifest.get("val_overlap") or {}
    ov_hard_hits = sum(
        int(val_ov.get(k) or 0)
        for k in ("exact_all_user_hits", "source_id_hits", "task_group_hits")
    )
    ov_first_only = int(val_ov.get("exact_first_user_hits") or 0)
    if ov_hard_hits > 0:
        all_issues.append({
            "severity": "P0",
            "slice_id": "__global__",
            "code": "train_val_overlap_leak",
            "title_zh": "训练集与验证集存在重叠泄露",
            "count": ov_hard_hits,
            "share_pct": 0.0,
            "sample_rows": val_ov.get("sample_hit_rows") or [],
            "evidence_zh": json.dumps(val_ov, ensure_ascii=False),
            "recommendation_zh": "立即剔除与验证集重叠的训练行并重跑双门禁",
        })
    elif ov_first_only > 0:
        all_issues.append({
            "severity": "P1",
            "slice_id": "__global__",
            "code": "train_val_first_user_boilerplate_match",
            "title_zh": "训练/验证首轮 user 文本相同（all_user/id/group 重叠为 0，需核验是否为公共前缀）",
            "count": ov_first_only,
            "share_pct": 0.0,
            "sample_rows": val_ov.get("sample_hit_rows") or [],
            "evidence_zh": json.dumps(val_ov, ensure_ascii=False),
            "recommendation_zh": "抽查样例行确认仅是共享指令前缀而非同题泄露",
        })
    ov_hits = ov_hard_hits

    sev_rank = {"P0": 0, "P1": 1, "P2": 2}
    all_issues.sort(key=lambda x: (sev_rank.get(x["severity"], 9), -x["count"], x["slice_id"], x["code"]))

    overall_dims = (
        {d: round(weighted_dim_num[d] / weighted_den, 2) for d in SCORE_DIMS}
        if weighted_den > 0
        else {d: 0.0 for d in SCORE_DIMS}
    )
    overall_score = round(sum(overall_dims.values()) / len(SCORE_DIMS), 2) if weighted_den > 0 else 0.0

    # Determine unified verdict & exit code (combining deterministic P0/drop + DS slice verdicts)
    det_p0_total = sum((manifest.get("global_p0_counts") or {}).values())
    det_drop_total = int((manifest.get("global_audit_bucket_counts") or {}).get("drop") or 0)
    det_clean_total = int((manifest.get("global_audit_bucket_counts") or {}).get("clean_needed") or 0)
    ds_p0_issues = [x for x in all_issues if x["severity"] == "P0"]
    ds_p1_issues = [x for x in all_issues if x["severity"] == "P1"]
    ds_slice_verdicts = [c["verdict"] for c in channel_scores.values()]

    has_hard_block = (
        det_p0_total > 0
        or det_drop_total > 0
        or ov_hits > 0
        or bool(ds_p0_issues)
        or ("block" in ds_slice_verdicts)
    )
    has_review = (
        det_clean_total > 0
        or bool(ds_p1_issues)
        or ("conditional" in ds_slice_verdicts)
    )

    if any_timeout:
        status, verdict, exit_code = "timeout", "incomplete", 5
    elif structural_incomplete:
        status, verdict, exit_code = "incomplete", "incomplete", 3
    elif has_hard_block:
        status, verdict, exit_code = "blocked", "block", 2
    elif has_review:
        status, verdict, exit_code = "flagged_review", "conditional", 4
    else:
        status, verdict, exit_code = "pass", "pass", 0

    tok_totals["total_tokens"] = (
        tok_totals["input_tokens"]
        + tok_totals["output_tokens"]
        + tok_totals["cache_read_input_tokens"]
        + tok_totals["cache_creation_input_tokens"]
    )

    worker_ledger = [
        {
            "slice_id": r["slice_id"],
            "ok": r["ok"],
            "timed_out": r["timed_out"],
            "recovered_via_continue": r["recovered_via_continue"],
            "elapsed_s": r["elapsed_s"],
            "session_id": r["session_id"],
            "models": r["models"],
            "num_turns": r["num_turns"],
            "usage": r["usage"],
            "failure_reasons": r["failure_reasons"],
            "verdict": (r["slice_report"] or {}).get("verdict") if isinstance(r.get("slice_report"), dict) else None,
        }
        for r in sorted(worker_results, key=lambda x: x["slice_id"])
    ]

    qa_report = sanitize_obj_for_receipt({
        "v": 2,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "dataset_path": manifest["dataset_path"],
        "val_dataset_path": manifest["val_dataset_path"],
        "input_sha256": manifest["input_sha256"],
        "reached_eof": manifest["reached_eof"],
        "rows_scanned": manifest["rows_scanned"],
        "provider": provider,
        "model": model,
        "workers_requested": workers_requested,
        "status": status,
        "verdict": verdict,
        "overall_good_data_score": overall_score,
        "overall_dimension_scores": overall_dims,
        "val_overlap": val_ov,
        "deterministic_summary": {
            "global_p0_counts": manifest["global_p0_counts"],
            "global_p1_counts": manifest["global_p1_counts"],
            "global_audit_bucket_counts": manifest["global_audit_bucket_counts"],
            "global_audit_rule_counts": manifest["global_audit_rule_counts"],
            "global_semantic_signal_counts": manifest["global_semantic_signal_counts"],
        },
        "channel_scores": channel_scores,
        "issues": all_issues,
        "gold_examples": gold_examples,
        "new_python_checks_to_promote": promoted_checks,
        "worker_ledger": worker_ledger,
        "token_usage_total": tok_totals,
        "elapsed_s": total_elapsed_s,
    })

    # Render concise Chinese QA_REPORT.md
    md: list[str] = [
        f"# 并发数据质检沙盒报告（`{verdict.upper()}` / status=`{status}` · `{model}`）",
        "",
        f"- **数据集**：`{manifest['dataset_path']}`（`{manifest['rows_scanned']:,}` 行，`reached_eof={manifest['reached_eof']}`，`sha256={str(manifest['input_sha256'] or '')[:16]}...`）",
        f"- **执行配置**：模型 `{model}`，分片 `{len(ordered_slices)}` 个，并发 `{workers_requested}` workers，总耗时 **`{total_elapsed_s}s`**（预处理 `{manifest['elapsed_s']}s`）",
        f"- **综合好数据得分（按监督字符加权）**：**`{overall_score} / 5.0`**（完成 `{overall_dims['completion']}` · 思考 `{overall_dims['reasoning']}` · 协议 `{overall_dims['protocol']}` · 纯度 `{overall_dims['purity']}` · RSI 价值 `{overall_dims['rsi_value']}`）",
        f"- **验证集重叠检查**：`checked={val_ov.get('val_checked')}`，`first_user={val_ov.get('exact_first_user_hits', 0)}`，`source_id={val_ov.get('source_id_hits', 0)}`，`task_group={val_ov.get('task_group_hits', 0)}`",
        f"- **Token 总账**：`total={tok_totals['total_tokens']:,}`（input `{tok_totals['input_tokens']:,}`，cache_read `{tok_totals['cache_read_input_tokens']:,}`，output `{tok_totals['output_tokens']:,}`）",
        "",
        "## 一、各分片五维正向质量得分",
        "",
        "| Slice | 行数 | 监督占比 | 完成 | 思考 | 协议 | 纯度 | RSI | 均分 | 判定 | 核心定性 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|",
    ]
    for s_id in ordered_slices:
        cs = channel_scores.get(s_id)
        if cs:
            md.append(
                f"| `{s_id}` | {cs['rows']:,} | {cs['supervised_chars_share_pct']}% | "
                f"{cs['completion']} | {cs['reasoning']} | {cs['protocol']} | {cs['purity']} | {cs['rsi_value']} | "
                f"**{cs['mean']}** | `{cs['verdict']}` | {cs['summary_zh']} |"
            )
        else:
            wr = by_slice[s_id]
            md.append(f"| `{s_id}` | {slice_meta_by_id[s_id]['rows']:,} | - | - | - | - | - | - | - | `FAILED` | `{', '.join(wr['failure_reasons'])}` |")

    md.extend(["", "## 二、缺陷汇总（按 P0 / P1 / P2 排序）", ""])
    if all_issues:
        md.append("| 级别 | Slice | 规则码 | 命中数 | 样例行 | 事实证据 | 处置建议 |")
        md.append("|---|---|---|---:|---|---|---|")
        for iss in all_issues[:60]:
            rows_s = ", ".join(str(x) for x in iss["sample_rows"][:5])
            md.append(
                f"| **{iss['severity']}** | `{iss['slice_id']}` | `{iss['code']}` | {iss['count']} | "
                f"`{rows_s}` | {iss['evidence_zh'][:140]} | {iss['recommendation_zh'][:120]} |"
            )
    else:
        md.append("- 未检出 P0/P1/P2 问题。")

    md.extend(["", "## 三、标杆好数据样例", ""])
    if gold_examples:
        for g in gold_examples[:30]:
            md.append(f"- **`{g['slice_id']}` Row `{g['row']}`**：{g['why_good_zh']}")
    else:
        md.append("- （无）")

    md.extend(["", "## 四、建议沉淀回 Python 门禁的新规则（RSI 反馈闭环）", ""])
    if promoted_checks:
        for p in promoted_checks[:20]:
            md.append(f"- **`[{p['severity']}] {p['name']}`**（来自 `{p['from_slice']}`）：{p['why_zh']} — `{p['sketch']}`")
    else:
        md.append("- （无新增规则提案）")

    md.extend(["", "## 五、并发 Worker 验收账本", ""])
    md.append("| Slice | OK | 耗时(s) | 轮数 | 模型 | Session ID | 失败原因 |")
    md.append("|---|---|---:|---:|---|---|---|")
    for wl in worker_ledger:
        md.append(
            f"| `{wl['slice_id']}` | `{wl['ok']}` | {wl['elapsed_s']} | {wl['num_turns'] or '-'} | "
            f"`{','.join(wl['models']) or '-'}` | `{str(wl['session_id'] or '-')[:16]}` | `{','.join(wl['failure_reasons']) or '-'}` |"
        )

    receipt = sanitize_obj_for_receipt({
        "v": 1,
        "schema": "ds-data-qa-receipt-v1",
        "checked_at": datetime.now(timezone.utc).isoformat(),
        "status": status,
        "verdict": verdict,
        "exit_code": exit_code,
        "dataset_path": manifest["dataset_path"],
        "val_dataset_path": manifest["val_dataset_path"],
        "input_sha256": manifest["input_sha256"],
        "scanned_stream_sha256": manifest["scanned_stream_sha256"],
        "reached_eof": manifest["reached_eof"],
        "rows_scanned": manifest["rows_scanned"],
        "provider": provider,
        "model": model,
        "workers_requested": workers_requested,
        "slices_total": len(ordered_slices),
        "slices_ok": sum(1 for r in worker_results if r["ok"]),
        "failed_slices": failed_slices,
        "overall_good_data_score": overall_score,
        "issue_counts": {
            "P0": len(ds_p0_issues),
            "P1": len(ds_p1_issues),
            "P2": len([x for x in all_issues if x["severity"] == "P2"]),
        },
        "deterministic_counts": {
            "p0_total": det_p0_total,
            "audit_drop": det_drop_total,
            "audit_clean_needed": det_clean_total,
            "val_overlap_hits": ov_hits,
        },
        "token_usage_total": tok_totals,
        "elapsed_s": total_elapsed_s,
        "artifacts": {
            "out_dir": str(out_dir.resolve()),
            "prep_manifest": str((out_dir / "prep" / "prep_manifest.json").resolve()),
            "qa_report_json": str((out_dir / "qa_report.json").resolve()),
            "qa_report_md": str((out_dir / "QA_REPORT.md").resolve()),
        },
    })
    return qa_report, "\n".join(md) + "\n", receipt, exit_code


def verify_data_qa_receipt_binding(
    data_manifest: dict[str, Any] | None,
    qa_receipt: dict[str, Any] | None,
    *,
    allow_flagged_review: bool = True,
) -> dict[str, Any]:
    """Verify Gate 3 semantic QA receipt binds cleanly to data_manifest.data_sha256."""
    reasons: list[str] = []
    if not isinstance(data_manifest, dict):
        reasons.append("missing_data_manifest")
    if not isinstance(qa_receipt, dict):
        reasons.append("missing_data_qa_receipt")
    if not reasons:
        assert data_manifest is not None and qa_receipt is not None
        man_sha = str(data_manifest.get("data_sha256") or "").strip()
        qa_sha = str(qa_receipt.get("input_sha256") or "").strip()
        if not man_sha or len(man_sha) != 64:
            reasons.append("invalid_manifest_data_sha256")
        if not qa_sha or len(qa_sha) != 64:
            reasons.append("invalid_qa_input_sha256")
        if man_sha and qa_sha and man_sha != qa_sha:
            reasons.append("sha256_mismatch")
        if qa_receipt.get("reached_eof") is not True:
            reasons.append("qa_not_reached_eof")
        s_tot = int(qa_receipt.get("slices_total") or 0)
        s_ok = int(qa_receipt.get("slices_ok") or 0)
        if s_tot <= 0 or s_ok != s_tot:
            reasons.append(f"incomplete_slices:{s_ok}/{s_tot}")
        allowed = {"pass", "flagged_review"} if allow_flagged_review else {"pass"}
        if qa_receipt.get("status") not in allowed:
            reasons.append(f"qa_status_not_allowed:{qa_receipt.get('status')}")
    return {
        "v": 1,
        "binding_ok": len(reasons) == 0,
        "reasons": reasons,
        "manifest_sha256": (data_manifest or {}).get("data_sha256"),
        "qa_input_sha256": (qa_receipt or {}).get("input_sha256"),
        "qa_status": (qa_receipt or {}).get("status"),
        "qa_model": (qa_receipt or {}).get("model"),
    }


def run_harness(
    *,
    dataset: Path,
    out_dir: Path,
    receipt_output: Path | None = None,
    val_dataset: Path | None = None,
    source_index: Path | None = None,
    val_source_index: Path | None = None,
    provider: str = "kimi",
    model: str = "",
    workers: int = 8,
    samples_per_slice: int = 5,
    max_anomaly_samples: int = 3,
    worker_timeout: float = 240.0,
    max_followup_probes: int = 2,
    focus: str = "好数据五维正向质量、思考-行动一致性、3D视觉闭环与代码完整度、协议/掩码洁净度及新隐性缺陷挖掘",
    auto_shard_rows: int = 0,
    max_rows: int = 0,
    mode: str = "sft",
    require_channel: bool = False,
    dry_run: bool = False,
    prep_only: bool = False,
    resume: bool = False,
    launcher: Path | None = None,
    worker_cmd_override: list[str] | None = None,
    require_deepseek_model: bool = True,
) -> tuple[dict[str, Any], int]:
    t_all = time.monotonic()
    reject_symlink_chain(out_dir)
    if receipt_output is not None:
        reject_symlink_chain(receipt_output)
    if workers < 1 or workers > 32:
        raise ValueError(f"workers must be in [1, 32], got {workers}")
    if provider not in PROVIDER_DEFAULTS:
        raise ValueError(f"Unsupported provider {provider!r}; expected one of {sorted(PROVIDER_DEFAULTS)}")
    p_cfg = PROVIDER_DEFAULTS[provider]
    eff_model = (model or p_cfg["model"]).strip()
    eff_launcher = launcher if launcher is not None else p_cfg["launcher"]
    expected_prefix = str(p_cfg["model_prefix"])
    if worker_cmd_override is None and not eff_model.lower().startswith(expected_prefix):
        raise ValueError(
            f"Provider/model mismatch: provider={provider!r} requires model starting with {expected_prefix!r}, got {eff_model!r}"
        )

    prep_dir = out_dir / "prep"
    pm_path = prep_dir / "prep_manifest.json"
    manifest: dict[str, Any] | None = None
    if resume and pm_path.is_file():
        try:
            cand = json.loads(pm_path.read_text(encoding="utf-8"))
            if (
                isinstance(cand, dict)
                and cand.get("dataset_path") == str(dataset.resolve())
                and cand.get("reached_eof") is True
                and cand.get("input_sha256")
            ):
                manifest = cand
        except Exception:
            manifest = None

    if manifest is None:
        manifest = run_prep(
            dataset=dataset,
            prep_dir=prep_dir,
            val_dataset=val_dataset,
            source_index=source_index,
            val_source_index=val_source_index,
            samples_per_slice=samples_per_slice,
            max_anomaly_samples=max_anomaly_samples,
            mode=mode,
            require_channel=require_channel,
            auto_shard_rows=auto_shard_rows,
            max_rows=max_rows,
        )

    if dry_run or prep_only:
        for s in manifest["slices"]:
            s_dir = Path(s["slice_dir"])
            brief = build_slice_brief(
                slice_id=s["slice_id"],
                prep_dir=prep_dir,
                slice_dir=s_dir,
                dataset=dataset.resolve(),
                focus=focus,
                max_followup_probes=max_followup_probes,
            )
            _atomic_write_text(s_dir / "slice_brief.md", brief)
        dry_receipt = sanitize_obj_for_receipt({
            "v": 1,
            "schema": "ds-data-qa-receipt-v1",
            "status": "dry_run_ok" if dry_run else "prep_only_ok",
            "dataset_path": manifest["dataset_path"],
            "input_sha256": manifest["input_sha256"],
            "reached_eof": manifest["reached_eof"],
            "rows_scanned": manifest["rows_scanned"],
            "workers_requested": workers,
            "slices_total": len(manifest["slices"]),
            "slices": [s["slice_id"] for s in manifest["slices"]],
            "elapsed_s": round(time.monotonic() - t_all, 2),
            "prep_manifest": str((prep_dir / "prep_manifest.json").resolve()),
        })
        if receipt_output is not None:
            _write_immutable_receipt(receipt_output, dry_receipt)
        return dry_receipt, 0

    slices = manifest["slices"]
    worker_results: list[dict[str, Any]] = []
    todo_slices: list[dict[str, Any]] = []
    for s in slices:
        cached = (
            _try_load_completed_slice(
                slice_info=s,
                require_deepseek_model=require_deepseek_model,
                expected_model_prefix=expected_prefix,
            )
            if resume
            else None
        )
        if cached is not None:
            worker_results.append(cached)
        else:
            todo_slices.append(s)

    if todo_slices:
        if worker_cmd_override is None:
            if not eff_launcher.is_file():
                raise FileNotFoundError(f"Provider launcher not found: {eff_launcher}")
            run_provider_preflight(eff_launcher, eff_model)

        effective_workers = min(workers, max(1, len(todo_slices)))
        stagger = 0.5 if worker_cmd_override is None and effective_workers > 1 else 0.0
        with ThreadPoolExecutor(max_workers=effective_workers) as pool:
            futs = {
                pool.submit(
                    _run_one_slice_worker,
                    slice_info=s,
                    prep_dir=prep_dir,
                    dataset=dataset.resolve(),
                    focus=focus,
                    model=eff_model,
                    launcher=eff_launcher,
                    worker_timeout=worker_timeout,
                    max_followup_probes=max_followup_probes,
                    worker_cmd_override=worker_cmd_override,
                    require_deepseek_model=require_deepseek_model,
                    expected_model_prefix=expected_prefix,
                    launch_delay_s=min(idx, effective_workers - 1) * stagger,
                ): s["slice_id"]
                for idx, s in enumerate(todo_slices)
            }
            for fut in as_completed(futs):
                worker_results.append(fut.result())

    total_elapsed = round(time.monotonic() - t_all, 2)
    qa_report, qa_md, receipt, exit_code = _reduce_reports(
        manifest=manifest,
        worker_results=worker_results,
        out_dir=out_dir,
        workers_requested=workers,
        provider=provider,
        model=eff_model,
        total_elapsed_s=total_elapsed,
    )
    _atomic_write_text(out_dir / "qa_report.json", dump_canonical_json(qa_report))
    _atomic_write_text(out_dir / "QA_REPORT.md", qa_md)

    final_receipt_path = receipt_output or (out_dir / "ds_data_qa_receipt.json")
    _write_immutable_receipt(final_receipt_path, receipt)
    return receipt, exit_code


def run_self_test() -> dict[str, Any]:
    """0-token offline self-test verifying parallel map-reduce, receipts, and exit codes."""
    checks: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory(prefix="ds-data-qa-selftest-") as raw_tmp:
        tmp = Path(raw_tmp)
        ds = tmp / "train.jsonl"
        rows = [
            {
                "channel": "3d_multiturn",
                "messages": [
                    {"role": "system", "content": "You are a 3D agent."},
                    {"role": "user", "content": "Build a cube in Three.js."},
                    {"role": "assistant", "content": "<think>\nBuild mesh and verify.\n</think>\n\nDone.", "loss": True},
                ],
            },
            {
                "channel": "coding",
                "messages": [
                    {"role": "system", "content": "You are a helpful coding assistant."},
                    {"role": "user", "content": "Write add(a,b)."},
                    {"role": "assistant", "content": "<think>\nSimple sum.\n</think>\n\n```python\ndef add(a, b): return a + b\n```", "loss": True},
                ],
            },
        ]
        ds.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

        mock_worker = tmp / "mock_worker.py"
        mock_worker.write_text(
            """import json, os, sys
from pathlib import Path
s_id, s_dir, _ = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3])
mode = os.environ.get("MOCK_MODE", "pass")
if mode == "timeout":
    import time; time.sleep(5)
rep = {
    "slice_id": s_id,
    "verdict": "block" if mode == "block" else ("conditional" if mode == "review" else "pass"),
    "scores": {"completion": 4.5, "reasoning": 4.5, "protocol": 4.5, "purity": 4.5, "rsi_value": 4.5},
    "summary_zh": f"mock {mode}",
    "issues": ([{"severity": "P0", "code": "mock_p0", "title_zh": "mock", "count": 1, "share_pct": 50.0, "sample_rows": [0], "evidence_zh": "e", "recommendation_zh": "r"}] if mode == "block" else []),
    "gold_examples": [{"row": 0, "why_good_zh": "clean"}],
    "new_python_checks_to_promote": [],
}
(s_dir / "slice_report.json").write_text(json.dumps(rep), encoding="utf-8")
(s_dir / "SLICE_QA.md").write_text("# Mock Slice QA\\n\\nAll checked and verified cleanly.\\n", encoding="utf-8")
print(json.dumps({"is_error": False, "session_id": f"sess-{s_id}", "num_turns": 2, "modelUsage": {"kimi-k3.1-pro": {"inputTokens": 100, "outputTokens": 50, "cacheReadInputTokens": 80}}}))
""",
            encoding="utf-8",
        )

        for mode_name, exp_rc in (("pass", 0), ("review", 4), ("block", 2)):
            os.environ["MOCK_MODE"] = mode_name
            out_dir = tmp / f"run_{mode_name}"
            rcpt_path = out_dir / "ds_data_qa_receipt.json"
            rcpt, rc = run_harness(
                dataset=ds,
                out_dir=out_dir,
                receipt_output=rcpt_path,
                workers=2,
                worker_timeout=10.0,
                worker_cmd_override=[sys.executable, str(mock_worker)],
                require_deepseek_model=True,
            )
            checks.append({
                "name": f"parallel_{mode_name}",
                "passed": rc == exp_rc and rcpt["slices_ok"] == 2 and bool(rcpt["input_sha256"]),
                "observed_rc": rc,
                "expected_rc": exp_rc,
            })

        # Timeout check
        os.environ["MOCK_MODE"] = "timeout"
        rcpt_to, rc_to = run_harness(
            dataset=ds,
            out_dir=tmp / "run_timeout",
            workers=2,
            worker_timeout=0.4,
            worker_cmd_override=[sys.executable, str(mock_worker)],
        )
        checks.append({
            "name": "worker_timeout_killpg",
            "passed": rc_to == 5 and rcpt_to["status"] == "timeout",
            "observed_rc": rc_to,
            "expected_rc": 5,
        })
        os.environ.pop("MOCK_MODE", None)

    return {
        "v": 1,
        "status": "pass" if all(c["passed"] for c in checks) else "fail",
        "checks": checks,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--request", type=Path, default=None, help="JSON request object (posttrain-rsi-ops RSI spec).")
    ap.add_argument("--output", type=Path, default=None, help="Immutable canonical ds_data_qa_receipt.json path.")
    ap.add_argument("--dataset", type=Path, default=None)
    ap.add_argument("--val-dataset", type=Path, default=None)
    ap.add_argument("--source-index", type=Path, default=None)
    ap.add_argument("--val-source-index", type=Path, default=None)
    ap.add_argument("--out-dir", type=Path, default=None)
    ap.add_argument("--provider", choices=sorted(PROVIDER_DEFAULTS.keys()), default="kimi", help="API pool: kimi (3D default) or deepseek (PPT).")
    ap.add_argument("--model", default="", help="Optional model override (defaults by --provider).")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--samples-per-slice", type=int, default=5)
    ap.add_argument("--max-anomaly-samples", type=int, default=3)
    ap.add_argument("--worker-timeout", type=float, default=240.0)
    ap.add_argument("--max-followup-probes", type=int, default=2)
    ap.add_argument("--auto-shard-rows", type=int, default=0)
    ap.add_argument("--max-rows", type=int, default=0)
    ap.add_argument("--mode", choices=["sft", "dpo", "grpo"], default="sft")
    ap.add_argument("--require-channel", action="store_true")
    ap.add_argument("--focus", default="好数据五维正向质量、思考-行动一致性、3D视觉闭环与代码完整度、协议/掩码洁净度及新隐性缺陷挖掘")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--prep-only", action="store_true")
    ap.add_argument("--resume", action="store_true", help="Reuse verified prep & completed slices, only rerun failed/missing slices.")
    ap.add_argument("--verify-binding", type=Path, default=None, help="Verify Gate 3 receipt SHA-256 binding against data_manifest.json (pass --receipt).")
    ap.add_argument("--receipt", type=Path, default=None, help="Receipt JSON path for --verify-binding.")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args(argv)

    try:
        if args.self_test:
            res = run_self_test()
            print(json.dumps(res, ensure_ascii=False, separators=(",", ":")))
            return 0 if res["status"] == "pass" else 1

        if args.verify_binding is not None:
            if args.receipt is None:
                raise ValueError("--verify-binding requires --receipt <data_qa_receipt.json>")
            man_doc = json.loads(args.verify_binding.read_text(encoding="utf-8"))
            rcpt_doc = json.loads(args.receipt.read_text(encoding="utf-8"))
            res = verify_data_qa_receipt_binding(man_doc, rcpt_doc)
            print(json.dumps(res, ensure_ascii=False, separators=(",", ":")))
            return 0 if res["binding_ok"] else 2

        req: dict[str, Any] = {}
        if args.request is not None:
            parsed = json.loads(args.request.read_text(encoding="utf-8"))
            if not isinstance(parsed, dict):
                raise ValueError("request must be a JSON object")
            req = parsed

        ds_val = args.dataset or (Path(req["dataset"]) if req.get("dataset") else None)
        out_val = args.out_dir or (Path(req["out_dir"]) if req.get("out_dir") else None)
        if ds_val is None or out_val is None:
            raise ValueError("dataset and out_dir are required (via CLI flags or --request JSON)")

        val_ds = args.val_dataset or (Path(req["val_dataset"]) if req.get("val_dataset") else None)
        src_idx = args.source_index or (Path(req["source_index"]) if req.get("source_index") else None)
        val_idx = args.val_source_index or (Path(req["val_source_index"]) if req.get("val_source_index") else None)

        receipt, rc = run_harness(
            dataset=ds_val,
            out_dir=out_val,
            receipt_output=args.output,
            val_dataset=val_ds,
            source_index=src_idx,
            val_source_index=val_idx,
            provider=str(req.get("provider") or args.provider),
            model=str(req.get("model") or args.model),
            workers=int(req.get("workers") or args.workers),
            samples_per_slice=int(req.get("samples_per_slice") or args.samples_per_slice),
            max_anomaly_samples=int(req.get("max_anomaly_samples") or args.max_anomaly_samples),
            worker_timeout=float(req.get("worker_timeout") or args.worker_timeout),
            max_followup_probes=int(req.get("max_followup_probes") or args.max_followup_probes),
            focus=str(req.get("focus") or args.focus),
            auto_shard_rows=int(req.get("auto_shard_rows") or args.auto_shard_rows),
            max_rows=int(req.get("max_rows") or args.max_rows),
            mode=str(req.get("mode") or args.mode),
            require_channel=bool(req.get("require_channel") or args.require_channel),
            dry_run=bool(req.get("dry_run") or args.dry_run),
            prep_only=bool(req.get("prep_only") or args.prep_only),
            resume=bool(req.get("resume") or args.resume),
        )
        print(json.dumps(receipt, ensure_ascii=False, separators=(",", ":")))
        return rc
    except (OSError, ValueError, RuntimeError, json.JSONDecodeError) as exc:
        print(json.dumps({"status": "DATA_QA_HARNESS_ERROR", "error": f"{type(exc).__name__}: {exc}"}, ensure_ascii=False), file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
