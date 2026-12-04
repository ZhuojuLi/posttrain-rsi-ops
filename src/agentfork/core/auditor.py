"""Multi-CLI token auditor, alert evaluator, and zero-token watchdog."""

from __future__ import annotations

import collections
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timedelta, timezone
from typing import Any

from agentfork.adapters import agy, claude, codex, pi
from agentfork.core.config import STATE_DIR, load_config
from agentfork.core.schema import Alert, SessionRecord

CST = timezone(timedelta(hours=8))
WATCH_STATE_PATH = os.path.join(STATE_DIR, "watch_state.json")


def collect_diagnostics(
    cfg: dict[str, Any] | None = None,
    *,
    targets: list[str] | None = None,
) -> dict[str, Any]:
    cfg = cfg or load_config()
    enabled_targets = targets or list(cfg.get("targets") or ["agy", "claude", "codex", "pi"])

    now_utc = datetime.now(timezone.utc)
    now_cst = now_utc.astimezone(CST)
    day_str = now_cst.strftime("%Y-%m-%d")
    start_cst = now_cst.replace(hour=0, minute=0, second=0, microsecond=0)
    start_utc_str = start_cst.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S")
    cutoff_epoch = start_cst.timestamp() - 60

    cut_10m_str = (now_utc - timedelta(minutes=10)).strftime("%Y-%m-%dT%H:%M:%S")
    cut_30m_str = (now_utc - timedelta(minutes=30)).strftime("%Y-%m-%dT%H:%M:%S")
    cut_2h_str = (now_utc - timedelta(hours=2)).strftime("%Y-%m-%dT%H:%M:%S")

    sessions: list[SessionRecord] = []
    if "agy" in enabled_targets:
        sessions.extend(agy.collect_sessions(start_utc_str, cutoff_epoch, cut_10m_str, cut_30m_str, cut_2h_str))
    if "claude" in enabled_targets:
        sessions.extend(claude.collect_sessions(start_utc_str, cutoff_epoch, cut_10m_str, cut_30m_str, cut_2h_str))
    if "codex" in enabled_targets:
        sessions.extend(codex.collect_sessions(start_utc_str, cutoff_epoch, cut_10m_str, cut_30m_str, cut_2h_str))
    if "pi" in enabled_targets:
        sessions.extend(pi.collect_sessions(start_utc_str, cutoff_epoch, cut_10m_str, cut_30m_str, cut_2h_str))

    sessions.sort(key=lambda s: -s.tot)

    by_cli: dict[str, int] = collections.defaultdict(int)
    by_model: dict[str, int] = collections.defaultdict(int)
    for s in sessions:
        by_cli[s.cli] += s.tot
        for m, v in s.models.items():
            by_model[m] += v

    total_today = sum(s.tot for s in sessions)
    unc_today = sum(s.unc for s in sessions)
    cac_today = sum(s.cac for s in sessions)
    out_today = sum(s.out for s in sessions)
    burn_10m = sum(s.tok_10m for s in sessions)
    burn_2h = sum(s.tok_2h for s in sessions)
    inp_today = unc_today + cac_today
    cache_rate = (cac_today / inp_today * 100.0) if inp_today > 0 else 0.0

    return {
        "generated_at": now_cst.strftime("%Y-%m-%d %H:%M:%S CST"),
        "day": day_str,
        "targets": enabled_targets,
        "summary": {
            "active_sessions_today": len(sessions),
            "total_tokens": total_today,
            "uncached_tokens": unc_today,
            "cached_tokens": cac_today,
            "cache_rate_pct": round(cache_rate, 1),
            "output_tokens": out_today,
            "burn_10m": burn_10m,
            "burn_2h": burn_2h,
            "by_cli": dict(sorted(by_cli.items(), key=lambda kv: -kv[1])),
            "by_model": dict(sorted(by_model.items(), key=lambda kv: -kv[1])),
        },
        "sessions": [s.to_dict() for s in sessions],
    }


def evaluate_alerts(diag: dict[str, Any], cfg: dict[str, Any]) -> list[dict[str, Any]]:
    alerts: list[Alert] = []
    sm = diag["summary"]
    burn_10m_m = sm["burn_10m"] / 1e6
    daily_m = sm["total_tokens"] / 1e6

    # 1. 10-minute burn spike
    if burn_10m_m >= float(cfg["burn_10m_critical_m"]):
        top_10m = sorted([s for s in diag["sessions"] if s["tok_10m"] > 0], key=lambda x: -x["tok_10m"])[:3]
        who = ", ".join(f"`{s['cli']}:{s['cid'][:8]}`({s['tok_10m']/1e6:.1f}M)" for s in top_10m)
        alerts.append(Alert(
            key="burn_10m:critical",
            level="critical",
            text=f"近10分钟激增 **{burn_10m_m:.1f}M tokens**（折合 {burn_10m_m*6:.0f}M/h）｜主力：{who}",
        ))
    elif burn_10m_m >= float(cfg["burn_10m_warning_m"]):
        top_10m = sorted([s for s in diag["sessions"] if s["tok_10m"] > 0], key=lambda x: -x["tok_10m"])[:3]
        who = ", ".join(f"`{s['cli']}:{s['cid'][:8]}`({s['tok_10m']/1e6:.1f}M)" for s in top_10m)
        alerts.append(Alert(
            key="burn_10m:warning",
            level="warning",
            text=f"近10分钟消耗偏高 **{burn_10m_m:.1f}M tokens**（折合 {burn_10m_m*6:.0f}M/h）｜主力：{who}",
        ))

    # 2. Active session >200k sustained or runaway XHigh subagent
    over200k_keys: set[str] = set()
    for s in diag["sessions"]:
        is_live = s["status"] == "RUN" or s.get("not_fully_idle") == 1 or s["turns_10m"] > 0
        if not is_live:
            continue
        sid = f"{s['cli']}:{s['cid'][:8]}"
        loc = s["window"] or sid
        top_m = max(s["models"].items(), key=lambda kv: kv[1])[0] if s["models"] else "unknown"
        if s["over200k"] >= int(cfg["over200k_turns_warning"]):
            over200k_keys.add(sid)
            top_r = s.get("top_read_30m")
            read_hint = (
                f"，近30m高频读 `{top_r[0]}` x{top_r[1]}"
                if isinstance(top_r, list) and len(top_r) == 2 and top_r[1] >= 15
                else ""
            )
            alerts.append(Alert(
                key=f"over200k:{sid}",
                level="warning",
                text=f"会话 `{sid}`（{loc}，{top_m}）已连续 **{s['over200k']} 轮 >200k**（峰值 {s['max_ctx']/1e3:.0f}k，今日 {s['tot']/1e6:.1f}M{read_hint}），建议 `/compact` 或 fork 新 worker",
            ))
        if s.get("depth", 0) > 0 and s.get("xhigh_turns", 0) >= int(cfg["subagent_xhigh_turns_warning"]):
            alerts.append(Alert(
                key=f"sub_xhigh:{sid}",
                level="critical",
                text=f"子会话 `{sid}`（{loc}）在 `XHigh` 下已跑 **{s['xhigh_turns']} 轮**（今日 {s['tot']/1e6:.1f}M），建议收口或降档",
            ))

    # 3. Anti-patterns in last 30m: polling / log-data naked read / heavy source-code bloat
    data_thresh = int(cfg.get("data_read_file_30m_warning", 20))
    code_thresh = int(cfg.get("read_file_30m_warning", 80))
    for s in diag["sessions"]:
        sid = f"{s['cli']}:{s['cid'][:8]}"
        loc = s["window"] or sid
        if s.get("poll_30m", 0) >= int(cfg["poll_calls_30m_warning"]):
            alerts.append(Alert(
                key=f"poll:{sid}",
                level="warning",
                text=f"疑似轮询空转：`{sid}`（{loc}）近30分钟触发 **{s['poll_30m']} 次** 轮询调用",
            ))
        top_r = s.get("top_read_30m")
        top_hint = (
            f"（高频 `{top_r[0]}` x{top_r[1]}）"
            if isinstance(top_r, list) and len(top_r) == 2 and top_r[1] >= 10
            else ""
        )
        if s.get("data_read_30m", 0) >= data_thresh:
            alerts.append(Alert(
                key=f"read_data:{sid}",
                level="warning",
                text=f"大日志/数据裸读：`{sid}`（{loc}）近30分钟对日志/数据文件调了 **{s['data_read_30m']} 次** `read_file`{top_hint}，建议改用脚本聚合摘要",
            ))
        elif (
            s.get("read_30m", 0) >= code_thresh
            and s.get("max_ctx", 0) > 200_000
            and sid not in over200k_keys
        ):
            alerts.append(Alert(
                key=f"read_code:{sid}",
                level="warning",
                text=f"高频翻读源码导致上下文膨胀：`{sid}`（{loc}）近30分钟调了 **{s['read_30m']} 次** `read_file`{top_hint}（峰值 {s['max_ctx']/1e3:.0f}k），建议先用 `rg` 定位行号或 `/compact`",
            ))

    # 4. Daily cumulative milestones
    if daily_m >= float(cfg["daily_critical_m"]):
        alerts.append(Alert(
            key="daily:critical",
            level="critical",
            daily_once=True,
            text=f"今日跨 CLI 累计消耗已突破 **{daily_m:.1f}M tokens**（阈值 {cfg['daily_critical_m']:.0f}M）",
        ))
    elif daily_m >= float(cfg["daily_warning_m"]):
        alerts.append(Alert(
            key="daily:warning",
            level="warning",
            daily_once=True,
            text=f"今日跨 CLI 累计消耗已达 **{daily_m:.1f}M tokens**（阈值 {cfg['daily_warning_m']:.0f}M）",
        ))

    return [a.to_dict() for a in alerts]


def render_markdown_report(diag: dict[str, Any], alerts: list[dict[str, Any]]) -> str:
    sm = diag["summary"]
    cli_bits = ", ".join(f"`{k}` {v/1e6:.1f}M" for k, v in sm["by_cli"].items()) or "无"
    model_bits = ", ".join(f"`{k}` {v/1e6:.1f}M" for k, v in list(sm["by_model"].items())[:5]) or "无"
    lines = [
        f"# AgentFork 跨 CLI 审计报告（{diag['generated_at']}）",
        "",
        f"- **今日累计**：`{sm['total_tokens']/1e6:.1f}M` tokens（Uncached `{sm['uncached_tokens']/1e6:.1f}M` | 缓存命中 `{sm['cache_rate_pct']}%` | Output `{sm['output_tokens']/1e6:.2f}M`）",
        f"- **短期速率**：近 10 分钟 `{sm['burn_10m']/1e6:.1f}M`（折合 `{sm['burn_10m']*6/1e6:.0f}M/h`）｜近 2 小时 `{sm['burn_2h']/1e6:.1f}M`",
        f"- **按 CLI 分布**：{cli_bits}",
        f"- **按模型分布**：{model_bits}",
        f"- **今日活跃会话**：`{sm['active_sessions_today']}` 个（扫描目标：`{', '.join(diag['targets'])}`）",
        "",
    ]

    if alerts:
        lines.append("## 当前触发的异常预警")
        for a in alerts:
            icon = "🔴" if a["level"] == "critical" else "🟠"
            lines.append(f"- {icon} {a['text']}")
        lines.append("")
    else:
        lines.append("## 当前状态\n- 🟢 各项速率与上下文指标均正常，未触发报警。\n")

    if diag["sessions"]:
        lines.append("## 今日 Top 15 会话明细（跨 CLI）")
        lines.append("| CLI | 会话 ID | 状态 | 今日总量 | 10m | 轮次(>200k) | 峰值ctx | 30m数据/源码读 | 主模型 |")
        lines.append("| --- | --- | --- | --- | --- | --- | --- | --- | --- |")
        for s in diag["sessions"][:15]:
            top_m = max(s["models"].items(), key=lambda kv: kv[1])[0] if s["models"] else "-"
            lines.append(
                f"| `{s['cli']}` | `{s['cid'][:8]}` | {s['status']} | {s['tot']/1e6:.1f}M | {s['tok_10m']/1e6:.1f}M | "
                f"{s['turns']}({s['over200k']}) | {s['max_ctx']/1e3:.0f}k | {s['data_read_30m']}/{s['code_read_30m']} | `{top_m}` |"
            )
        lines.append("")

    return "\n".join(lines)


def _load_watch_state(path: str = WATCH_STATE_PATH) -> dict[str, Any]:
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        if isinstance(data, dict):
            return data
    except Exception:
        pass
    return {"alerts": {}}


def _save_watch_state(state: dict[str, Any], path: str = WATCH_STATE_PATH) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = f"{path}.{os.getpid()}.tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(state, f, ensure_ascii=False, indent=2)
    os.replace(tmp, path)


def run_watch(cfg: dict[str, Any], *, dry_run: bool = False, targets: list[str] | None = None) -> int:
    if not cfg.get("enabled", True) and not dry_run:
        return 0
    diag = collect_diagnostics(cfg, targets=targets)
    alerts = evaluate_alerts(diag, cfg)
    if not alerts:
        if dry_run:
            sm = diag["summary"]
            print(f"[agentfork] OK: no alerts (today={sm['total_tokens']/1e6:.1f}M, 10m={sm['burn_10m']/1e6:.1f}M)")
        return 0

    state = _load_watch_state()
    now_ts = time.time()
    today = diag["day"]
    cooldown_sec = float(cfg.get("cooldown_minutes", 60)) * 60.0
    hist = state.get("alerts") if isinstance(state.get("alerts"), dict) else {}

    to_send = []
    for a in alerts:
        prev = hist.get(a["key"])
        if isinstance(prev, dict):
            if a.get("daily_once") and prev.get("day") == today:
                continue
            if not a.get("daily_once") and (now_ts - float(prev.get("ts", 0))) < cooldown_sec:
                continue
        to_send.append(a)

    if not to_send:
        if dry_run:
            print(f"[agentfork] {len(alerts)} alert(s) suppressed by cooldown.")
        return 0

    notify_bin = cfg.get("notify_bin") or os.path.expanduser("~/.local/bin/notify")
    level = "critical" if any(a["level"] == "critical" for a in to_send) else "warning"
    sm = diag["summary"]
    title = f"AgentFork 异常预警（今日 {sm['total_tokens']/1e6:.1f}M）"
    summary = f"触发 {len(to_send)} 项｜近10m {sm['burn_10m']/1e6:.1f}M"
    body = [f"**检测时间**：{diag['generated_at']}  |  **今日累计**：`{sm['total_tokens']/1e6:.1f}M`（缓存命中 `{sm['cache_rate_pct']}%`）", ""]
    for a in to_send:
        body.append(f"- {'🔴' if a['level'] == 'critical' else '🟠'} {a['text']}")
    message = "\n".join(body)

    if not os.path.isfile(notify_bin):
        print(f"{title}\n{message}", file=sys.stderr)
        return 0

    cmd = [
        notify_bin, "--level", level, "--source", "agentfork", "--no-cwd",
        "--title", title, "--summary", summary, "--message", message,
    ]
    if dry_run:
        cmd.append("--dry-run")
    res = subprocess.run(cmd, text=True, capture_output=True, timeout=15)
    if dry_run:
        print(res.stdout)
        if res.stderr:
            print(res.stderr, file=sys.stderr)
    elif res.returncode == 0:
        for a in to_send:
            hist[a["key"]] = {"ts": now_ts, "day": today}
        state["alerts"] = {k: v for k, v in hist.items() if now_ts - float(v.get("ts", 0)) < 7 * 86400}
        state["last_run"] = diag["generated_at"]
        _save_watch_state(state)
    return res.returncode
