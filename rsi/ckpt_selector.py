#!/usr/bin/env python3
"""Post-Train TensorBoard Intelligent Checkpoint Selector (RSI v1.1, 0-GPU / 0-token).

Prevents wasting GPU evaluation budget on intermediate OOM/crash-recovery checkpoints.
Runs ONCE after a training run reaches a terminal state (`finished / completed / aborted / stopped`
with training GPUs released), analyzes native TensorBoard `tfevents` (with `logging.jsonl` fallback)
against physically complete HF checkpoints, and selects at most `--max-candidates` (default 2,
typically 1–2) high-value checkpoints for downstream evaluation.

Unified path discovery (zero path guessing):
  1. `--run-dir <dir>`  -> reads `<dir>/run_manifest.json` (`train-run-manifest-v1`) or standard subdirs
  2. `--run-id <id>`    -> resolves via `D/train/runs/<id>/run_manifest.json` + `status.json` + `registry.json`
  3. `--tb-dir` + `--ckpt-dir` -> explicit override for ad-hoc / legacy runs

Outputs inside `<out_dir>` (default `<run_dir>/selection` for standardized runs):
  - `tb_selection.png`            3-panel TensorBoard curve plot highlighting selected vs skipped ckpts
  - `SELECTION.md`                Human + Agent readable audit report & optional OOM-ckpt cleanup inventory
  - `eval_request.json`           Ready-to-run `--request` JSON for `rsi/eval_runner.py`
  - `ckpt_selection_receipt.json` Immutable canonical RSI v1.1 receipt (stdout prints the same JSON)

Exit codes:
  0 = selected_for_eval
  2 = invalid / no complete checkpoints
  4 = waiting_for_run_completion (run still running or training GPUs still reserved)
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
import tempfile
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
RSI_DIR = Path(__file__).resolve().parent
if str(RSI_DIR) not in sys.path:
    sys.path.insert(0, str(RSI_DIR))

from blue import inspect_checkpoint_integrity  # noqa: E402
from contract import dump_canonical_json, load_rsi_config, sha256_file  # noqa: E402
from data_qa_tools import reject_symlink_chain, sanitize_obj_for_receipt  # noqa: E402

TERMINAL_PHASES = {"finished", "completed", "aborted", "stopped", "archived"}
DEFAULT_BASE_MODEL = os.environ.get("POSTTRAIN_BASE_MODEL", "./models/base-model")
DEFAULT_CHAT_TEMPLATE = os.environ.get("POSTTRAIN_CHAT_TEMPLATE", "./configs/chat_template.jinja")


def _load_rsi_config() -> dict[str, Any]:
    return load_rsi_config()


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
    os.chmod(tmp, 0o644)
    os.replace(tmp, path)


def _atomic_write_text(path: Path, text: str) -> None:
    reject_symlink_chain(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f".{path.name}.{os.getpid()}.tmp"
    tmp.write_text(text, encoding="utf-8")
    os.chmod(tmp, 0o644)
    os.replace(tmp, path)


def _dedup_step_series(raw_pts: list[tuple[int, float, float]]) -> list[tuple[int, float, float]]:
    """Keep latest (step, value, wall_time) per step and trim rollback steps cleanly."""
    pts: list[tuple[int, float, float]] = []
    for step, val, wt in raw_pts:
        if not math.isfinite(val):
            continue
        while pts and pts[-1][0] >= step:
            pts.pop()
        pts.append((step, val, wt))
    return pts


def _load_tfevents_scalars(tb_dir: Path | None) -> dict[str, list[tuple[int, float, float]]]:
    """Read native TensorBoard scalar series (`eval/loss`, `train/loss`, `train/grad_norm`, `train/learning_rate`, etc.)."""
    out: dict[str, list[tuple[int, float, float]]] = {
        "eval_loss": [],
        "train_loss": [],
        "grad_norm": [],
        "lr": [],
        "memory_gib": [],
        "step_speed": [],
    }
    if tb_dir is None or not tb_dir.exists():
        return out
    try:
        from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
    except Exception:
        return out

    ea = EventAccumulator(str(tb_dir), size_guidance={"scalars": 0, "tensors": 0})
    ea.Reload()
    tags = set(ea.Tags().get("scalars") or [])

    tag_aliases = {
        "eval_loss": ("eval/loss", "validation/loss", "val/loss"),
        "train_loss": ("train/loss", "lm_loss", "loss"),
        "grad_norm": ("train/grad_norm", "grad_norm"),
        "lr": ("train/learning_rate", "learning_rate", "lr"),
        "memory_gib": ("train/memory(GiB)", "memory(GiB)"),
        "step_speed": ("train/train_speed(s_it)", "train_speed(s_it)"),
    }
    for key, cands in tag_aliases.items():
        for t in cands:
            if t in tags:
                raw = [(int(e.step), float(e.value), float(e.wall_time)) for e in ea.Scalars(t)]
                out[key] = _dedup_step_series(raw)
                break
    return out


def _parse_iteration(val: Any) -> tuple[int | None, int | None]:
    if isinstance(val, int):
        return val, None
    s = str(val or "").strip()
    m = re.match(r"(\d+)\s*/\s*(\d+)", s)
    if m:
        return int(m.group(1)), int(m.group(2))
    if s.isdigit():
        return int(s), None
    return None, None


def _load_logging_jsonl_scalars(log_path: Path | None) -> tuple[dict[str, list[tuple[int, float, float]]], int | None]:
    """Fallback scalar parser from Swift `logging.jsonl` when TensorBoard files are missing/partial."""
    raw: dict[str, list[tuple[int, float, float]]] = {
        "eval_loss": [],
        "train_loss": [],
        "grad_norm": [],
        "lr": [],
    }
    max_total: int | None = None
    if log_path is None or not log_path.is_file():
        return raw, None
    idx_wt = 0.0
    for ln in log_path.read_text(encoding="utf-8", errors="replace").splitlines():
        if not ln.strip():
            continue
        try:
            rec = json.loads(ln)
        except json.JSONDecodeError:
            continue
        step, total = _parse_iteration(rec.get("iteration") or rec.get("global_step"))
        if total is not None:
            max_total = total
        if step is None:
            continue
        idx_wt += 1.0
        for rkey, okey in (
            ("eval_loss", "eval_loss"),
            ("loss", "train_loss"),
            ("grad_norm", "grad_norm"),
            ("learning_rate", "lr"),
        ):
            if rkey in rec and rec[rkey] is not None:
                try:
                    v = float(rec[rkey])
                    if math.isfinite(v):
                        raw[okey].append((step, v, idx_wt))
                except (TypeError, ValueError):
                    pass
    return {k: _dedup_step_series(v) for k, v in raw.items()}, max_total


def _dir_size_bytes(path: Path) -> int:
    total = 0
    stack = [path]
    while stack:
        cur = stack.pop()
        try:
            with os.scandir(cur) as it:
                for ent in it:
                    try:
                        if ent.is_symlink():
                            continue
                        if ent.is_dir(follow_symlinks=False):
                            stack.append(Path(ent.path))
                        else:
                            total += ent.stat(follow_symlinks=False).st_size
                    except OSError:
                        continue
        except OSError:
            continue
    return total


def _resolve_ckpt_search_root(ckpt_root: Path) -> Path:
    if ckpt_root.exists() and not list(ckpt_root.glob("checkpoint-*")):
        vdirs = sorted(p for p in ckpt_root.glob("v*-*") if p.is_dir())
        if vdirs:
            return vdirs[-1]
    return ckpt_root


def _resolve_run_context(
    *,
    run_id: str | None,
    run_dir: Path | None,
    tb_dir: Path | None,
    ckpt_dir: Path | None,
    out_dir: Path | None,
    cfg: dict[str, Any],
) -> dict[str, Any]:
    """Resolve run metadata & canonical paths from `--run-dir`, `--run-id`, or explicit paths."""
    manifest: dict[str, Any] = {}
    status_doc: dict[str, Any] = {}
    resolved_run_id = run_id or ""

    if run_dir is not None:
        mpath = run_dir / "run_manifest.json"
        if mpath.is_file():
            manifest = json.loads(mpath.read_text(encoding="utf-8"))
            resolved_run_id = resolved_run_id or str(manifest.get("run_id") or run_dir.name)
        else:
            resolved_run_id = resolved_run_id or run_dir.name

    train_runs = Path(cfg.get("paths", {}).get("train_runs") or "")
    if resolved_run_id and train_runs.is_dir():
        d_run = train_runs / resolved_run_id
        if not manifest and (d_run / "run_manifest.json").is_file():
            manifest = json.loads((d_run / "run_manifest.json").read_text(encoding="utf-8"))
        if (d_run / "status.json").is_file():
            status_doc = json.loads((d_run / "status.json").read_text(encoding="utf-8"))

    # Registry fallback for legacy runs before sync_train_status wrote run_manifest.json
    reg_entry: dict[str, Any] = {}
    reg_path = Path(cfg.get("paths", {}).get("train_registry") or "")
    if resolved_run_id and reg_path.is_file():
        try:
            reg = json.loads(reg_path.read_text(encoding="utf-8"))
            for r in reg.get("runs") or []:
                if r.get("id") == resolved_run_id:
                    reg_entry = r
                    break
        except Exception:
            pass

    m_paths = manifest.get("paths") if isinstance(manifest.get("paths"), dict) else {}
    p_meta = status_doc.get("private_meta") if isinstance(status_doc.get("private_meta"), dict) else {}
    eff_args = status_doc.get("effective_args") if isinstance(status_doc.get("effective_args"), dict) else {}

    eff_ckpt = (
        ckpt_dir
        or (Path(m_paths["checkpoints_dir"]) if m_paths.get("checkpoints_dir") else None)
        or (run_dir / "checkpoints" if run_dir and (run_dir / "checkpoints").is_dir() else None)
        or (Path(p_meta["ckpt_dir"]) if p_meta.get("ckpt_dir") else None)
        or (Path(reg_entry["ckpt_dir"]) if reg_entry.get("ckpt_dir") else None)
    )
    eff_tb = (
        tb_dir
        or (Path(m_paths["tensorboard_dir"]) if m_paths.get("tensorboard_dir") else None)
        or (run_dir / "tensorboard" if run_dir and (run_dir / "tensorboard").is_dir() else None)
        or (Path(p_meta["tb_dir"]) if p_meta.get("tb_dir") else None)
        or (Path(reg_entry["tb_dir"]) if reg_entry.get("tb_dir") else None)
    )
    eff_log_jsonl = (
        Path(m_paths["logging_jsonl"]) if m_paths.get("logging_jsonl") and Path(m_paths["logging_jsonl"]).is_file() else None
    )
    if eff_log_jsonl is None and eff_ckpt is not None:
        cand_lj = _resolve_ckpt_search_root(eff_ckpt) / "logging.jsonl"
        if cand_lj.is_file():
            eff_log_jsonl = cand_lj

    eff_out = (
        out_dir
        or (Path(m_paths["selection_dir"]) if m_paths.get("selection_dir") else None)
        or (run_dir / "selection" if run_dir else None)
        or (train_runs / resolved_run_id / "selection" if resolved_run_id and train_runs.is_dir() else None)
    )
    base_model = (
        (manifest.get("model") or {}).get("base_model")
        or p_meta.get("model")
        or DEFAULT_BASE_MODEL
    )
    chat_tpl = (manifest.get("model") or {}).get("chat_template_path") or DEFAULT_CHAT_TEMPLATE
    phase = str(status_doc.get("phase") or manifest.get("phase") or "unknown").lower()
    reserved_gpus = list((status_doc.get("resources") or {}).get("reserved_gpus") or (manifest.get("cluster") or {}).get("reserved_gpus") or [])
    steps_total = status_doc.get("steps_total") or manifest.get("steps_total")
    warmup_iters = int(eff_args.get("lr_warmup_iters") or 0)
    title = str(manifest.get("title") or status_doc.get("title") or reg_entry.get("title") or resolved_run_id or "ad-hoc-run")

    return {
        "run_id": resolved_run_id or (eff_ckpt.name if eff_ckpt else "ad-hoc-run"),
        "title": title,
        "layout": manifest.get("layout") or ("standard_v1" if run_dir else "legacy_or_adhoc"),
        "phase": phase,
        "reserved_gpus": reserved_gpus,
        "steps_total": int(steps_total) if isinstance(steps_total, int) else None,
        "warmup_iters": warmup_iters,
        "base_model": str(base_model),
        "chat_template": str(chat_tpl),
        "tb_dir": eff_tb,
        "ckpt_dir": eff_ckpt,
        "logging_jsonl": eff_log_jsonl,
        "out_dir": eff_out,
        "manifest_found": bool(manifest),
        "status_found": bool(status_doc),
    }


def _match_eval_loss(step: int, eval_by_step: dict[int, float]) -> float | None:
    if step in eval_by_step:
        return eval_by_step[step]
    for delta in (1, -1, 2, -2):
        if (step + delta) in eval_by_step:
            return eval_by_step[step + delta]
    return None


def _window_values(series: list[tuple[int, float, float]], s_lo: int, s_hi: int) -> list[float]:
    return [v for s, v, _ in series if s_lo <= s <= s_hi]


def _nearest_value(series: list[tuple[int, float, float]], step: int) -> float | None:
    if not series:
        return None
    best = min(series, key=lambda p: abs(p[0] - step))
    if abs(best[0] - step) <= 16:
        return best[1]
    return None


def _percentile(vals: list[float], q: float) -> float | None:
    if not vals:
        return None
    s = sorted(vals)
    idx = min(len(s) - 1, max(0, int(round((len(s) - 1) * q))))
    return s[idx]


def _render_tb_plot(
    *,
    out_png: Path,
    run_id: str,
    title: str,
    scalars: dict[str, list[tuple[int, float, float]]],
    rows: list[dict[str, Any]],
    warmup_cutoff: int,
    run_gn_p95: float | None,
) -> bool:
    """Render a crisp 3-panel TensorBoard curve + checkpoint selection plot (`tb_selection.png`)."""
    try:
        os.environ.setdefault("MPLCONFIGDIR", tempfile.gettempdir())
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return False

    reject_symlink_chain(out_png)
    out_png.parent.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(3, 1, figsize=(11.5, 8.8), sharex=True, gridspec_kw={"height_ratios": [2.4, 1.0, 0.9]})
    fig.patch.set_facecolor("#0d1117")
    for ax in axes:
        ax.set_facecolor("#161b22")
        ax.tick_params(colors="#c9d1d9", labelsize=9)
        ax.grid(True, color="#30363d", linestyle="--", linewidth=0.6, alpha=0.7)
        for sp in ax.spines.values():
            sp.set_color("#30363d")

    ax_loss, ax_gn, ax_lr = axes

    # Panel 1: train/loss, eval/loss, smooth3, selected & skipped ckpts
    tr = scalars.get("train_loss") or []
    ev = scalars.get("eval_loss") or []
    if tr:
        ax_loss.plot([s for s, _, _ in tr], [v for _, v, _ in tr], color="#58a6ff", alpha=0.45, linewidth=1.2, label="train/loss")
    if ev:
        ax_loss.plot([s for s, _, _ in ev], [v for _, v, _ in ev], color="#f0883e", linewidth=1.8, marker="o", markersize=4, label="eval/loss")

    scored_rows = [r for r in rows if r.get("eval_loss_smooth3") is not None]
    if scored_rows:
        ax_loss.plot(
            [r["step"] for r in scored_rows],
            [r["eval_loss_smooth3"] for r in scored_rows],
            color="#d2a8ff",
            linestyle=":",
            linewidth=1.5,
            label="eval/loss (smooth3)",
        )

    if warmup_cutoff > 0:
        ax_loss.axvspan(0, warmup_cutoff, color="#484f58", alpha=0.22, label=f"skip early zone (<= {warmup_cutoff})")

    sel_rows = [r for r in rows if r["selected"]]
    skip_rows = [r for r in rows if not r["selected"] and r.get("eval_loss") is not None]

    if skip_rows:
        ax_loss.scatter(
            [r["step"] for r in skip_rows],
            [r["eval_loss"] for r in skip_rows],
            color="#8b949e",
            s=36,
            zorder=4,
            label=f"skipped OOM/redundant ckpts ({len(skip_rows)})",
        )
    palette = ["#3fb950", "#e3b341", "#79c0ff"]
    max_x = max([r["step"] for r in rows] + [1])
    for idx, r in enumerate(sel_rows):
        if r.get("eval_loss") is None:
            continue
        col = palette[idx % len(palette)]
        ax_loss.scatter([r["step"]], [r["eval_loss"]], color=col, s=170, marker="*", edgecolors="#ffffff", linewidths=0.8, zorder=6, label=f"SELECTED {r['role']} @step {r['step']} ({r['eval_loss']:.4f})")
        ax_loss.axvline(r["step"], color=col, linestyle="--", linewidth=1.0, alpha=0.65)
        x_off = -115 if r["step"] > max_x * 0.68 else 10
        y_off = -34 if idx % 2 == 0 else -66
        ax_loss.annotate(
            f"{r['role']}\nstep {r['step']} ({r['eval_loss']:.4f})",
            xy=(r["step"], r["eval_loss"]),
            xytext=(x_off, y_off),
            textcoords="offset points",
            fontsize=8.5,
            fontweight="bold",
            color=col,
            zorder=8,
            arrowprops={"arrowstyle": "->", "color": col, "lw": 0.9},
            bbox={"boxstyle": "round,pad=0.25", "facecolor": "#0d1117", "edgecolor": col, "alpha": 0.94},
        )

    ax_loss.set_ylabel("Loss", color="#e6edf3", fontsize=10)
    ascii_sub = re.sub(r"[^\x20-\x7E]+", " ", title).strip()
    ascii_sub = re.sub(r"\s+", " ", ascii_sub)[:86]
    plot_title = f"TensorBoard Checkpoint Selection — {run_id}" + (f"\n{ascii_sub}" if ascii_sub else "")
    ax_loss.set_title(plot_title, color="#f0f6fc", fontsize=11.5, pad=48)
    ax_loss.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), fontsize=8, facecolor="#0d1117", edgecolor="#30363d", labelcolor="#e6edf3", ncol=3)

    # Panel 2: grad_norm
    gn = scalars.get("grad_norm") or []
    if gn:
        ax_gn.plot([s for s, _, _ in gn], [v for _, v, _ in gn], color="#7ee787", alpha=0.75, linewidth=1.0, label="train/grad_norm")
        if run_gn_p95 is not None:
            ax_gn.axhline(run_gn_p95, color="#f0883e", linestyle="--", linewidth=1.0, label=f"run p95={run_gn_p95:.3f}")
        for idx, r in enumerate(sel_rows):
            ax_gn.axvline(r["step"], color=palette[idx % len(palette)], linestyle="--", linewidth=0.9, alpha=0.6)
        ax_gn.legend(loc="upper right", fontsize=8, facecolor="#0d1117", edgecolor="#30363d", labelcolor="#e6edf3")
    ax_gn.set_ylabel("Grad Norm", color="#e6edf3", fontsize=10)

    # Panel 3: learning_rate
    lr = scalars.get("lr") or []
    if lr:
        ax_lr.plot([s for s, _, _ in lr], [v for _, v, _ in lr], color="#79c0ff", linewidth=1.3, label="train/learning_rate")
        for idx, r in enumerate(sel_rows):
            ax_lr.axvline(r["step"], color=palette[idx % len(palette)], linestyle="--", linewidth=0.9, alpha=0.6)
        ax_lr.legend(loc="upper right", fontsize=8, facecolor="#0d1117", edgecolor="#30363d", labelcolor="#e6edf3")
    ax_lr.set_ylabel("LR", color="#e6edf3", fontsize=10)
    ax_lr.set_xlabel("Training Step", color="#e6edf3", fontsize=10)

    fig.tight_layout()
    tmp_png = out_png.parent / f".{out_png.name}.{os.getpid()}.png"
    fig.savefig(tmp_png, dpi=140, facecolor=fig.get_facecolor())
    plt.close(fig)
    os.replace(tmp_png, out_png)
    return True


def _render_selection_md(
    *,
    ctx: dict[str, Any],
    receipt: dict[str, Any],
    rows: list[dict[str, Any]],
    selected: list[dict[str, Any]],
    eval_req_path: Path,
    plot_path: Path | None,
) -> str:
    reclaim_rows = [r for r in rows if not r["selected"] and r["shards_ok"]]
    reclaim_gib = round(sum(r["size_gib"] for r in reclaim_rows), 2)
    lines = [
        f"# 完训 TensorBoard 自动选点报告 — `{ctx['run_id']}`",
        "",
        f"- **训练名称**：{ctx['title']}",
        f"- **运行状态**：`phase={ctx['phase']}` · 布局：`{ctx['layout']}` · 指标来源：`{receipt['telemetry_source']}`",
        f"- **扫描结果**：共发现 **`{len(rows)}`** 个存档（完整 `{receipt['complete_checkpoints']}` / 不完整 `{receipt['incomplete_checkpoints']}`），最终入选 **`{len(selected)}`** 个送测，跳过 **`{len(rows) - len(selected)}`** 个防 OOM/冗余中间档（节省约 **`{max(0, receipt['complete_checkpoints'] - len(selected))}`** 份评测算力）",
        f"- **过拟合监测**：`overfitting_detected={receipt['overfitting_detected']}`" + (f"（末步相对最优回升 `+{receipt['overfitting_delta']}`）" if receipt.get("overfitting_delta") is not None else ""),
        f"- **曲线图**：`{plot_path}`" if plot_path else "- **曲线图**：`(skipped)`",
        f"- **可直接送测请求**：`{eval_req_path}`",
        "",
        "## 一、最终入选待评测 Checkpoint",
        "",
        "| 角色 | Step | 进度 | `eval/loss` | 3点平滑 | `train/loss` | 泛化差 | 窗内 `grad_p95` | LR / 阶段 | 体积 | 权限物化 | 路径 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---|---:|---|---|",
    ]
    for r in selected:
        lines.append(
            f"| **{r['role']}** | `{r['step']}` | {r['progress_pct']}% | `{r['eval_loss']}` | `{r['eval_loss_smooth3']}` | "
            f"`{r['train_loss_win']}` | `{r['gen_gap']}` | `{r['grad_norm_p95_win']}` | `{r['lr']}` ({r['lr_phase']}) | "
            f"{r['size_gib']} GiB | `{'need_materialize' if r['needs_materialize_serving_view'] else 'direct_ro'}` | `{r['path']}` |"
        )

    lines.extend([
        "",
        "## 二、全部 Checkpoint 逐一审计台账",
        "",
        "| Step | 进度 | 完整 | `eval/loss` | 3点平滑 | 泛化差 | 窗内 `grad_max` | 体积 | 决策 | 理由 |",
        "|---:|---:|---|---:|---:|---:|---:|---:|---|---|",
    ])
    for r in rows:
        dec = f"**SELECT ({r['role']})**" if r["selected"] else f"`{r['decision']}`"
        lines.append(
            f"| `{r['step']}` | {r['progress_pct']}% | {'✅' if r['shards_ok'] else '❌'} | "
            f"`{r['eval_loss']}` | `{r['eval_loss_smooth3']}` | `{r['gen_gap']}` | `{r['grad_norm_max_win']}` | "
            f"{r['size_gib']} GiB | {dec} | {r['reason']} |"
        )

    lines.extend([
        "",
        "## 三、下游一键评测命令（核对上图后执行）",
        "",
        "```bash",
        "python3 rsi/eval_runner.py \\",
        f"  --request {eval_req_path} \\",
        f"  --output {Path(ctx['out_dir']) / 'eval_run_receipt.json'}",
        "```",
        "",
        f"## 四、可选：冗余防 OOM 中间存档盘点（只读建议，绝不自动删除）",
        "",
        f"- 跳过但完整的中间存档共 `{len(reclaim_rows)}` 个，合计约 **`{reclaim_gib} GiB`**；如确认无需从此前的中间步续训，可在人工复核后按需归档清理：",
    ])
    for r in reclaim_rows:
        lines.append(f"  - `step-{r['step']}` ({r['size_gib']} GiB, `{r['decision']}`): `{r['path']}`")
    lines.append("")
    return "\n".join(lines)


def select_run_checkpoints(
    *,
    run_id: str | None = None,
    run_dir: Path | None = None,
    tb_dir: Path | None = None,
    ckpt_dir: Path | None = None,
    out_dir: Path | None = None,
    receipt_output: Path | None = None,
    max_candidates: int = 2,
    min_progress_frac: float = 0.25,
    overfit_reject_delta: float = 0.015,
    allow_running: bool = False,
    base_model_override: str | None = None,
    champion_arm: str | None = None,
    champion_path: str | None = None,
    eval_host: str = "gpu-node-01",
    eval_tp: int = 2,
    cfg_override: dict[str, Any] | None = None,
) -> tuple[dict[str, Any], int]:
    cfg = cfg_override or _load_rsi_config()
    ctx = _resolve_run_context(
        run_id=run_id,
        run_dir=run_dir,
        tb_dir=tb_dir,
        ckpt_dir=ckpt_dir,
        out_dir=out_dir,
        cfg=cfg,
    )
    if base_model_override:
        ctx["base_model"] = base_model_override

    if ctx["out_dir"] is None:
        raise ValueError("out_dir could not be resolved; pass --out-dir, --run-dir, or --run-id")
    eff_out = Path(ctx["out_dir"])
    reject_symlink_chain(eff_out)
    if receipt_output is not None:
        reject_symlink_chain(receipt_output)

    # Gate 1: wait for training completion unless --allow-running
    is_running = (ctx["phase"] == "running") or bool(ctx["reserved_gpus"])
    if is_running and not allow_running:
        receipt = sanitize_obj_for_receipt({
            "v": 1,
            "schema": "ckpt-selection-receipt-v1",
            "checked_at": datetime.now(timezone.utc).isoformat(),
            "status": "waiting_for_run_completion",
            "exit_code": 4,
            "run_id": ctx["run_id"],
            "phase": ctx["phase"],
            "reserved_gpus": ctx["reserved_gpus"],
            "reason": "Training run is still active or training GPUs remain reserved; intermediate checkpoints are OOM-resume-only.",
            "selected_candidates": [],
        })
        if receipt_output is not None:
            _write_immutable_receipt(receipt_output, receipt)
        return receipt, 4

    if ctx["ckpt_dir"] is None or not Path(ctx["ckpt_dir"]).exists():
        raise FileNotFoundError(f"Checkpoint directory not found: {ctx['ckpt_dir']}")

    # Step A: Load TensorBoard scalars (primary) + logging.jsonl (fallback)
    tb_scalars = _load_tfevents_scalars(Path(ctx["tb_dir"]) if ctx["tb_dir"] else None)
    lj_scalars, lj_steps_total = _load_logging_jsonl_scalars(Path(ctx["logging_jsonl"]) if ctx["logging_jsonl"] else None)
    telemetry_source = "tensorboard"
    scalars = dict(tb_scalars)
    if not scalars["eval_loss"] and lj_scalars["eval_loss"]:
        scalars["eval_loss"] = lj_scalars["eval_loss"]
        telemetry_source = "logging_jsonl_fallback" if not scalars["train_loss"] else "tensorboard+logging_jsonl"
    for k in ("train_loss", "grad_norm", "lr"):
        if not scalars[k] and lj_scalars[k]:
            scalars[k] = lj_scalars[k]
            if telemetry_source == "tensorboard":
                telemetry_source = "tensorboard+logging_jsonl"

    # Step B: Discover physical checkpoints
    search_root = _resolve_ckpt_search_root(Path(ctx["ckpt_dir"]))
    ckpt_dirs: list[tuple[int, Path]] = []
    for d in sorted(search_root.glob("checkpoint-*")):
        m = re.fullmatch(r"checkpoint-(\d+)", d.name)
        if m and d.is_dir():
            ckpt_dirs.append((int(m.group(1)), d))
    ckpt_dirs.sort(key=lambda x: x[0])

    if not ckpt_dirs:
        raise ValueError(f"No checkpoint-<step> directories found under {search_root}")

    eval_by_step = {s: v for s, v, _ in scalars["eval_loss"]}
    max_obs_step = max(
        [ckpt_dirs[-1][0]]
        + ([scalars["train_loss"][-1][0]] if scalars["train_loss"] else [])
        + ([scalars["eval_loss"][-1][0]] if scalars["eval_loss"] else [])
    )
    denom_step = max(ctx["steps_total"] or 0, max_obs_step, 1)
    # Use observed run length for progress fraction on aborted runs so early warmup scales accurately
    progress_denom = max(max_obs_step, 1)
    warmup_cutoff = max(ctx["warmup_iters"], int(round(progress_denom * max(0.0, min_progress_frac))))

    all_gn_vals = [v for _, v, _ in scalars["grad_norm"]]
    run_gn_p95 = _percentile(all_gn_vals, 0.95)
    gn_spike_thresh = max(2.5, (run_gn_p95 or 1.0) * 2.5)
    peak_lr = max((v for _, v, _ in scalars["lr"]), default=0.0)

    # Build per-checkpoint feature rows
    rows: list[dict[str, Any]] = []
    for step, cdir in ckpt_dirs:
        integ = inspect_checkpoint_integrity(cdir)
        shards_ok = bool(integ["shards_ok"])
        sz_gib = round(_dir_size_bytes(cdir) / (1024 ** 3), 2)
        ev_val = _match_eval_loss(step, eval_by_step)
        tr_win = _window_values(scalars["train_loss"], max(1, step - 16), step)
        tr_med = round(statistics.median(tr_win), 5) if tr_win else None
        gap = round(ev_val - tr_med, 5) if (ev_val is not None and tr_med is not None) else None
        gn_win = _window_values(scalars["grad_norm"], max(1, step - 32), step)
        gn_p95 = round(_percentile(gn_win, 0.95) or 0.0, 4) if gn_win else None
        gn_max = round(max(gn_win), 4) if gn_win else None
        lr_val = _nearest_value(scalars["lr"], step)
        if step <= ctx["warmup_iters"]:
            lr_phase = "warmup"
        elif lr_val is not None and peak_lr > 0 and lr_val <= peak_lr * 0.65:
            lr_phase = "decay_tail"
        else:
            lr_phase = "stable_high_lr"
        rows.append({
            "step": step,
            "path": str(cdir.resolve()),
            "progress_frac": round(step / progress_denom, 4),
            "progress_pct": round(100.0 * step / progress_denom, 1),
            "shards_ok": shards_ok,
            "integrity_status": integ["status"],
            "integrity_reason": integ["reason"],
            "shards_readable_by_uid": bool(integ["shards_readable_by_uid"]),
            "needs_materialize_serving_view": bool(integ["needs_materialize_serving_view"]),
            "manifest_sha256": integ.get("manifest_sha256"),
            "size_gib": sz_gib,
            "eval_loss": round(ev_val, 6) if ev_val is not None else None,
            "eval_loss_smooth3": None,
            "train_loss_win": tr_med,
            "gen_gap": gap,
            "grad_norm_p95_win": gn_p95,
            "grad_norm_max_win": gn_max,
            "lr": round(lr_val, 9) if lr_val is not None else None,
            "lr_phase": lr_phase,
            "selected": False,
            "role": None,
            "decision": "pending",
            "reason": "",
        })

    # Compute 3-point smoothed eval_loss across complete scored checkpoints
    scored_complete = [r for r in rows if r["shards_ok"] and r["eval_loss"] is not None]
    for i, r in enumerate(scored_complete):
        nbrs = [scored_complete[j]["eval_loss"] for j in range(max(0, i - 1), min(len(scored_complete), i + 2))]
        r["eval_loss_smooth3"] = round(sum(nbrs) / len(nbrs), 6)

    complete_rows = [r for r in rows if r["shards_ok"]]
    if not complete_rows:
        raise ValueError(f"Found {len(rows)} checkpoint dirs under {search_root}, but 0 passed shard integrity check")

    # Classify baseline disqualifiers
    for r in rows:
        if not r["shards_ok"]:
            r["decision"] = "skipped_incomplete"
            r["reason"] = f"分片未完整 ({r['integrity_reason']})"

    # Filter eligible scored candidates
    post_warmup = [r for r in scored_complete if r["step"] > warmup_cutoff]
    pool_base = post_warmup if post_warmup else scored_complete
    clean_pool = [r for r in pool_base if (r["grad_norm_max_win"] is None or r["grad_norm_max_win"] <= gn_spike_thresh)]
    eligible = clean_pool if clean_pool else pool_base

    selected: list[dict[str, Any]] = []
    overfitting_detected = False
    overfitting_delta: float | None = None

    if eligible:
        def _rank_key(r: dict[str, Any]) -> tuple[float, float, int]:
            comp = 0.75 * float(r["eval_loss"]) + 0.25 * float(r["eval_loss_smooth3"] or r["eval_loss"])
            gap_v = float(r["gen_gap"]) if r["gen_gap"] is not None else 0.0
            return (round(comp, 6), gap_v, -r["step"])

        best_r = min(eligible, key=_rank_key)
        best_r["selected"] = True
        best_r["role"] = "best_val"
        best_r["decision"] = "selected"
        best_r["reason"] = f"过热身期且梯度平稳，综合 eval/loss 最优 ({best_r['eval_loss']}, smooth3={best_r['eval_loss_smooth3']})"
        selected.append(best_r)

        last_scored = scored_complete[-1]
        if last_scored["step"] > best_r["step"] and float(last_scored["eval_loss"]) > float(best_r["eval_loss"]):
            overfitting_detected = True
            overfitting_delta = round(float(last_scored["eval_loss"]) - float(best_r["eval_loss"]), 6)

        # Optional secondary candidate (ONLY when budget >= 2 AND genuinely informative, never overfit or near-duplicate!)
        min_step_sep = max(32, int(round(progress_denom * 0.08)))
        if max_candidates >= 2:
            after_best = [r for r in eligible if r["step"] >= best_r["step"] + min_step_sep]
            if after_best:
                # Prefer final/latest if it stays within overfit_reject_delta; else pick cleanest late checkpoint within budget
                late_non_overfit = [
                    r for r in after_best
                    if float(r["eval_loss"]) <= float(best_r["eval_loss"]) + overfit_reject_delta
                    and (
                        best_r["gen_gap"] is None
                        or r["gen_gap"] is None
                        or float(r["gen_gap"]) <= float(best_r["gen_gap"]) + 0.08
                    )
                ]
                if late_non_overfit:
                    # Prefer the latest decay_tail checkpoint if available, else the best-loss late checkpoint
                    decay_cands = [r for r in late_non_overfit if r["lr_phase"] == "decay_tail"]
                    if decay_cands:
                        sec = min(decay_cands, key=_rank_key)
                        sec_role = "final_decay" if sec["step"] == complete_rows[-1]["step"] else "late_decay"
                    else:
                        sec = min(late_non_overfit, key=_rank_key)
                        sec_role = "final" if sec["step"] == complete_rows[-1]["step"] else "late_stable"
                    sec["selected"] = True
                    sec["role"] = sec_role
                    sec["decision"] = "selected"
                    delta_v = round(float(sec["eval_loss"]) - float(best_r["eval_loss"]), 6)
                    sec["reason"] = f"后期稳态对照点（距 best_val +{sec['step'] - best_r['step']} 步，eval/loss 仅 {delta_v:+.4f}，未明显过拟合）"
                    selected.append(sec)
    else:
        # No eval_loss logged at all — fall back to final complete checkpoint
        final_r = complete_rows[-1]
        final_r["selected"] = True
        final_r["role"] = "final_unscored"
        final_r["decision"] = "selected"
        final_r["reason"] = "未检测到 eval/loss 标量，兜底选取最新完整存档"
        selected.append(final_r)

    # Label all remaining complete checkpoints with crisp skip reasons
    best_ref = selected[0]
    for r in rows:
        if r["selected"] or not r["shards_ok"]:
            continue
        if r["eval_loss"] is None:
            r["decision"] = "skipped_no_eval_metric"
            r["reason"] = "无对应 eval/loss 点，保留作 OOM 续训"
        elif r["step"] <= warmup_cutoff and post_warmup:
            r["decision"] = "skipped_early_warmup"
            r["reason"] = f"早期/热身阶段 (<= step {warmup_cutoff})，保留作 OOM 续训"
        elif r["grad_norm_max_win"] is not None and r["grad_norm_max_win"] > gn_spike_thresh and clean_pool:
            r["decision"] = "skipped_grad_spike"
            r["reason"] = f"保存前窗内梯度尖峰 ({r['grad_norm_max_win']} > {gn_spike_thresh:.2f})"
        elif best_ref["eval_loss"] is not None and r["step"] > best_ref["step"] and float(r["eval_loss"]) > float(best_ref["eval_loss"]) + overfit_reject_delta:
            r["decision"] = "skipped_post_overfit"
            r["reason"] = f"best_val 后过拟合回升 (+{float(r['eval_loss']) - float(best_ref['eval_loss']):.4f} > {overfit_reject_delta})"
        elif r["step"] > best_ref["step"] and (r["step"] - best_ref["step"]) < max(32, int(round(progress_denom * 0.08))):
            r["decision"] = "skipped_redundant_near_best"
            r["reason"] = f"距入选点仅 +{r['step'] - best_ref['step']} 步且无增益，避免重复耗卡"
        else:
            r["decision"] = "skipped_resume_only"
            diff = (float(r["eval_loss"]) - float(best_ref["eval_loss"])) if best_ref["eval_loss"] is not None else 0.0
            r["reason"] = f"防 OOM 中间存档（eval/loss 劣于最优 {diff:+.4f}，不送测）"

    # Build ready-to-run eval_request.json for rsi/eval_runner.py
    arms_req: dict[str, str] = {"base": ctx["base_model"]}
    if champion_arm and champion_path:
        arms_req[champion_arm] = champion_path
    for r in selected:
        safe_role = re.sub(r"[^A-Za-z0-9_]+", "_", str(r["role"] or "cand"))
        arms_req[f"{safe_role}_s{r['step']}"] = r["path"]

    eff_out.mkdir(parents=True, exist_ok=True)
    eval_req_path = eff_out / "eval_request.json"
    eval_req = {
        "v": 1,
        "generated_by": "rsi/ckpt_selector.py",
        "run_id": ctx["run_id"],
        "arms": arms_req,
        "host": eval_host,
        "tp": eval_tp,
        "chat_template": ctx["chat_template"] if Path(ctx["chat_template"]).is_file() else "",
        "out_dir": str((eff_out.parent / "eval").resolve()) if ctx["layout"] == "standard_v1" else str((eff_out / "eval").resolve()),
        "resume": True,
        "notes": "Auto-generated from post-train TensorBoard checkpoint selection; review SELECTION.md & tb_selection.png before launching GPU eval.",
    }
    _atomic_write_text(eval_req_path, dump_canonical_json(sanitize_obj_for_receipt(eval_req)))

    plot_path = eff_out / "tb_selection.png"
    plot_ok = _render_tb_plot(
        out_png=plot_path,
        run_id=ctx["run_id"],
        title=ctx["title"],
        scalars=scalars,
        rows=rows,
        warmup_cutoff=warmup_cutoff,
        run_gn_p95=run_gn_p95,
    )

    reclaim_rows = [r for r in rows if not r["selected"] and r["shards_ok"]]
    receipt = sanitize_obj_for_receipt({
        "v": 1,
        "schema": "ckpt-selection-receipt-v1",
        "checked_at": datetime.now(timezone.utc).isoformat(),
        "status": "selected_for_eval",
        "exit_code": 0,
        "run_id": ctx["run_id"],
        "title": ctx["title"],
        "layout": ctx["layout"],
        "phase": ctx["phase"],
        "telemetry_source": telemetry_source,
        "tb_dir": str(ctx["tb_dir"]) if ctx["tb_dir"] else None,
        "ckpt_dir": str(search_root.resolve()),
        "steps_total": ctx["steps_total"] or lj_steps_total,
        "max_observed_step": max_obs_step,
        "warmup_cutoff_step": warmup_cutoff,
        "run_grad_norm_p95": round(run_gn_p95, 4) if run_gn_p95 is not None else None,
        "total_checkpoints": len(rows),
        "complete_checkpoints": len(complete_rows),
        "incomplete_checkpoints": len(rows) - len(complete_rows),
        "selected_count": len(selected),
        "skipped_count": len(rows) - len(selected),
        "overfitting_detected": overfitting_detected,
        "overfitting_delta": overfitting_delta,
        "reclaimable_oom_ckpts_count": len(reclaim_rows),
        "reclaimable_oom_ckpts_gib": round(sum(r["size_gib"] for r in reclaim_rows), 2),
        "selected_candidates": selected,
        "all_checkpoints": rows,
        "artifacts": {
            "out_dir": str(eff_out.resolve()),
            "selection_md": str((eff_out / "SELECTION.md").resolve()),
            "tb_plot_png": str(plot_path.resolve()) if plot_ok else None,
            "eval_request_json": str(eval_req_path.resolve()),
        },
    })

    md_text = _render_selection_md(
        ctx=ctx,
        receipt=receipt,
        rows=rows,
        selected=selected,
        eval_req_path=eval_req_path,
        plot_path=plot_path if plot_ok else None,
    )
    _atomic_write_text(eff_out / "SELECTION.md", md_text)

    final_rcpt = receipt_output or (eff_out / "ckpt_selection_receipt.json")
    _write_immutable_receipt(final_rcpt, receipt)
    return receipt, 0


def run_self_test() -> dict[str, Any]:
    """0-GPU offline self-test verifying running-gate block, warmup/overfit filtering, plotting, and eval_request generation."""
    checks: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory(prefix="ckpt-selector-selftest-") as raw_tmp:
        tmp = Path(raw_tmp)
        run_dir = tmp / "runs" / "20261204-demo"
        ckpt_dir = run_dir / "checkpoints"
        tb_dir = run_dir / "tensorboard"
        sel_dir = run_dir / "selection"
        for d in (ckpt_dir, tb_dir, sel_dir):
            d.mkdir(parents=True)

        # Create 6 valid HF checkpoints (steps 64..384):
        # 64 = early warmup (low fake eval_loss=0.69 -> MUST be skipped!)
        # 128 = 0.74
        # 192 = 0.72
        # 256 = 0.705 (TRUE BEST!)
        # 320 = 0.708 (clean late stable -> candidate #2)
        # 384 = 0.745 (overfitted final -> MUST be skipped!)
        eval_curve = {64: 0.690, 128: 0.740, 192: 0.720, 256: 0.705, 320: 0.708, 384: 0.745}
        for s in sorted(eval_curve):
            cd = ckpt_dir / f"checkpoint-{s}"
            cd.mkdir()
            sh = cd / "model-00001-of-00001.safetensors"
            sh.write_bytes(b"weights" * 16)
            (cd / "model.safetensors.index.json").write_text(
                json.dumps({"metadata": {"total_size": sh.stat().st_size}, "weight_map": {"w": sh.name}}),
                encoding="utf-8",
            )
            (cd / "config.json").write_text("{}", encoding="utf-8")

        # Write Swift logging.jsonl
        log_lines = []
        for s in range(1, 385):
            loss = max(0.45, 0.85 - 0.001 * s)
            lr = 1e-5 * (s / 64.0) if s <= 64 else (1e-5 if s <= 256 else 1e-5 * (1.0 - 0.8 * (s - 256) / 128.0))
            log_lines.append(json.dumps({"iteration": f"{s}/384", "loss": round(loss, 5), "grad_norm": 0.45, "learning_rate": lr}))
            if s in eval_curve:
                log_lines.append(json.dumps({"iteration": f"{s}/384", "eval_loss": eval_curve[s]}))
        (ckpt_dir / "logging.jsonl").write_text("\n".join(log_lines) + "\n", encoding="utf-8")

        manifest = {
            "v": 1,
            "schema": "train-run-manifest-v1",
            "run_id": "20261204-demo",
            "title": "Self-Test Demo Run",
            "layout": "standard_v1",
            "phase": "finished",
            "steps_total": 384,
            "model": {"base_model": "/tmp/base"},
            "paths": {
                "run_dir": str(run_dir),
                "checkpoints_dir": str(ckpt_dir),
                "tensorboard_dir": str(tb_dir),
                "selection_dir": str(sel_dir),
                "logging_jsonl": str(ckpt_dir / "logging.jsonl"),
            },
        }
        (run_dir / "run_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

        cfg = {"paths": {"train_runs": str(tmp / "d_train" / "runs"), "train_registry": str(tmp / "d_train" / "registry.json")}}

        # 1. Running phase blocks selection (exit code 4)
        (run_dir / "run_manifest.json").write_text(json.dumps({**manifest, "phase": "running"}), encoding="utf-8")
        r_wait, rc_wait = select_run_checkpoints(run_dir=run_dir, cfg_override=cfg)
        checks.append({"name": "blocks_while_running", "passed": rc_wait == 4 and r_wait["status"] == "waiting_for_run_completion"})

        # 2. Finished phase picks best_val=256 + late_decay=320, skips early warmup 64 & overfit 384
        (run_dir / "run_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
        r_ok, rc_ok = select_run_checkpoints(run_dir=run_dir, max_candidates=2, cfg_override=cfg)
        sel_steps = [c["step"] for c in r_ok["selected_candidates"]]
        by_step = {c["step"]: c for c in r_ok["all_checkpoints"]}
        checks.append({
            "name": "skips_early_warmup_and_overfit_final",
            "passed": (
                rc_ok == 0
                and sel_steps == [256, 320]
                and by_step[64]["decision"] == "skipped_early_warmup"
                and by_step[384]["decision"] == "skipped_post_overfit"
            ),
        })
        checks.append({
            "name": "generates_plot_md_and_eval_request",
            "passed": (
                Path(r_ok["artifacts"]["selection_md"]).is_file()
                and Path(r_ok["artifacts"]["eval_request_json"]).is_file()
                and bool(r_ok["artifacts"]["tb_plot_png"])
                and Path(r_ok["artifacts"]["tb_plot_png"]).is_file()
            ),
        })

    return {"v": 1, "status": "pass" if all(c["passed"] for c in checks) else "fail", "checks": checks}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--request", type=Path, default=None, help="JSON request object (RSI v1.1).")
    ap.add_argument("--output", type=Path, default=None, help="Immutable ckpt_selection_receipt.json path.")
    ap.add_argument("--run-id", default="", help="Registered run_id (auto-resolves from D/train/runs/<run_id>/run_manifest.json).")
    ap.add_argument("--run-dir", type=Path, default=None, help="Standardized training run workspace dir containing run_manifest.json.")
    ap.add_argument("--tb-dir", type=Path, default=None, help="Optional explicit TensorBoard tfevents directory.")
    ap.add_argument("--ckpt-dir", type=Path, default=None, help="Optional explicit checkpoints directory.")
    ap.add_argument("--out-dir", type=Path, default=None, help="Output directory for SELECTION.md, tb_selection.png, eval_request.json.")
    ap.add_argument("--max-candidates", type=int, default=2, help="Hard cap on selected checkpoints (default 2; use 1 for single best).")
    ap.add_argument("--min-progress-frac", type=float, default=0.25, help="Skip early warmup/underfit saves below this progress fraction.")
    ap.add_argument("--overfit-reject-delta", type=float, default=0.015, help="Reject late checkpoints whose eval/loss exceeds best_val + delta.")
    ap.add_argument("--allow-running", action="store_true", help="Allow mid-run diagnostic peek while training is still running.")
    ap.add_argument("--base-model", default="")
    ap.add_argument("--champion-arm", default="")
    ap.add_argument("--champion-path", default="")
    ap.add_argument("--eval-host", default=os.environ.get("POSTTRAIN_EVAL_HOST", "gpu-node-01"))
    ap.add_argument("--eval-tp", type=int, default=2)
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args(argv)

    try:
        if args.self_test:
            res = run_self_test()
            print(json.dumps(res, ensure_ascii=False, separators=(",", ":")))
            return 0 if res["status"] == "pass" else 1

        req: dict[str, Any] = {}
        if args.request is not None:
            parsed = json.loads(args.request.read_text(encoding="utf-8"))
            if not isinstance(parsed, dict):
                raise ValueError("request must be a JSON object")
            req = parsed

        receipt, rc = select_run_checkpoints(
            run_id=(req.get("run_id") or args.run_id or None),
            run_dir=(Path(req["run_dir"]) if req.get("run_dir") else args.run_dir),
            tb_dir=(Path(req["tb_dir"]) if req.get("tb_dir") else args.tb_dir),
            ckpt_dir=(Path(req["ckpt_dir"]) if req.get("ckpt_dir") else args.ckpt_dir),
            out_dir=(Path(req["out_dir"]) if req.get("out_dir") else args.out_dir),
            receipt_output=args.output,
            max_candidates=int(req.get("max_candidates", args.max_candidates)),
            min_progress_frac=float(req.get("min_progress_frac", args.min_progress_frac)),
            overfit_reject_delta=float(req.get("overfit_reject_delta", args.overfit_reject_delta)),
            allow_running=bool(req.get("allow_running", args.allow_running)),
            base_model_override=(req.get("base_model") or args.base_model or None),
            champion_arm=(req.get("champion_arm") or args.champion_arm or None),
            champion_path=(req.get("champion_path") or args.champion_path or None),
            eval_host=str(req.get("eval_host") or args.eval_host),
            eval_tp=int(req.get("eval_tp", args.eval_tp)),
        )
        print(json.dumps(receipt, ensure_ascii=False, separators=(",", ":")))
        return rc
    except (OSError, ValueError, RuntimeError, json.JSONDecodeError) as exc:
        print(json.dumps({"status": "CKPT_SELECTOR_ERROR", "error": f"{type(exc).__name__}: {exc}"}, ensure_ascii=False), file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
