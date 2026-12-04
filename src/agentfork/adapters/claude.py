"""Claude Code (claude) adapter: session parser, hooks handler, and headless driver."""

from __future__ import annotations

import collections
import glob
import json
import os
from typing import Any

from agentfork.adapters import is_data_or_log_path, iso_to_utc_str
from agentfork.core.config import load_config
from agentfork.core.context_guard import evaluate_context_guard
from agentfork.core.schema import SessionRecord
from agentfork.guards import run_pre_tool_guards

TAIL_BYTES = 256 * 1024


def get_latest_context_tokens(transcript_path: str) -> int:
    if not transcript_path or not os.path.isfile(transcript_path):
        return 0
    try:
        size = os.path.getsize(transcript_path)
        with open(transcript_path, "rb") as f:
            if size > TAIL_BYTES:
                f.seek(size - TAIL_BYTES)
                f.readline()
            chunk = f.read().decode("utf-8", errors="ignore")
        for ln in reversed(chunk.splitlines()):
            if '"usage"' not in ln:
                continue
            try:
                o = json.loads(ln)
            except Exception:
                continue
            if o.get("type") != "assistant":
                continue
            usage = (o.get("message") or {}).get("usage")
            if not isinstance(usage, dict):
                continue
            ctx = (
                int(usage.get("input_tokens") or 0)
                + int(usage.get("cache_creation_input_tokens") or 0)
                + int(usage.get("cache_read_input_tokens") or 0)
            )
            if ctx > 0:
                return ctx
    except Exception:
        pass
    return 0


def parse_transcript(
    transcript_path: str,
    *,
    cid: str,
    start_utc_str: str,
    cut_10m_str: str,
    cut_30m_str: str,
    cut_2h_str: str,
) -> SessionRecord | None:
    unc = cac = out = turns = over200k = 0
    tok_10m = tok_30m = tok_2h = turns_10m = 0
    read_30m = data_read_30m = code_read_30m = 0
    read_paths_30m: collections.Counter[str] = collections.Counter()
    max_ctx = 0
    models: dict[str, int] = collections.defaultdict(int)
    first_ts = last_ts = ""

    try:
        with open(transcript_path, "r", encoding="utf-8", errors="ignore") as f:
            for ln in f:
                if '"assistant"' not in ln:
                    continue
                try:
                    o = json.loads(ln)
                except Exception:
                    continue
                if o.get("type") != "assistant":
                    continue
                ts = iso_to_utc_str(str(o.get("timestamp") or ""))
                if not ts or ts < start_utc_str:
                    continue
                msg = o.get("message") or {}
                usage = msg.get("usage")
                if not isinstance(usage, dict):
                    continue
                i_tok = int(usage.get("input_tokens") or 0) + int(usage.get("cache_creation_input_tokens") or 0)
                c_tok = int(usage.get("cache_read_input_tokens") or 0)
                o_tok = int(usage.get("output_tokens") or 0)
                ctx = i_tok + c_tok
                tot = ctx + o_tok
                if tot == 0:
                    continue

                unc += i_tok
                cac += c_tok
                out += o_tok
                turns += 1
                if ctx > max_ctx:
                    max_ctx = ctx
                if ctx > 200_000:
                    over200k += 1

                m = str(msg.get("model") or "claude-unknown")
                models[m] += tot
                if not first_ts or ts < first_ts:
                    first_ts = ts
                if not last_ts or ts > last_ts:
                    last_ts = ts

                if ts >= cut_2h_str:
                    tok_2h += tot
                if ts >= cut_30m_str:
                    tok_30m += tot
                    for blk in msg.get("content") or []:
                        if isinstance(blk, dict) and blk.get("type") == "tool_use":
                            if str(blk.get("name") or "").lower() in ("read", "read_file"):
                                read_30m += 1
                                inp = blk.get("input") or {}
                                rpath = str(inp.get("file_path") or inp.get("path") or "")
                                if rpath:
                                    read_paths_30m[os.path.basename(rpath)] += 1
                                if is_data_or_log_path(rpath):
                                    data_read_30m += 1
                                else:
                                    code_read_30m += 1
                if ts >= cut_10m_str:
                    tok_10m += tot
                    turns_10m += 1
    except OSError:
        return None

    if turns == 0:
        return None

    return SessionRecord(
        cli="claude",
        cid=cid,
        root=cid,
        status="RUN" if turns_10m > 0 else "IDLE",
        tot=unc + cac + out,
        unc=unc,
        cac=cac,
        out=out,
        turns=turns,
        over200k=over200k,
        max_ctx=max_ctx,
        tok_10m=tok_10m,
        turns_10m=turns_10m,
        tok_30m=tok_30m,
        tok_2h=tok_2h,
        read_30m=read_30m,
        data_read_30m=data_read_30m,
        code_read_30m=code_read_30m,
        top_read_30m=list(read_paths_30m.most_common(1)[0]) if read_paths_30m else None,
        models=dict(models),
        first_ts=first_ts,
        last_ts=last_ts,
    )


def collect_sessions(
    start_utc_str: str,
    cutoff_epoch: float,
    cut_10m_str: str,
    cut_30m_str: str,
    cut_2h_str: str,
    projects_dir: str = "~/.claude/projects",
) -> list[SessionRecord]:
    pdir = os.path.expanduser(projects_dir)
    if not os.path.isdir(pdir):
        return []
    records: list[SessionRecord] = []
    for tp in glob.glob(os.path.join(pdir, "**", "*.jsonl"), recursive=True):
        try:
            if os.path.getmtime(tp) < cutoff_epoch:
                continue
        except OSError:
            continue
        cid = os.path.splitext(os.path.basename(tp))[0]
        rec = parse_transcript(
            tp,
            cid=cid,
            start_utc_str=start_utc_str,
            cut_10m_str=cut_10m_str,
            cut_30m_str=cut_30m_str,
            cut_2h_str=cut_2h_str,
        )
        if rec is not None:
            records.append(rec)
    return records


def handle_claude_hook(
    payload: dict[str, Any],
    cfg: dict[str, Any] | None = None,
    *,
    state_path: str | None = None,
) -> dict[str, Any]:
    """Claude Code Stop / PostToolUse hook returning systemMessage when crossing 180k/260k."""
    cid = str(payload.get("session_id") or payload.get("sessionId") or "")
    transcript_path = str(payload.get("transcript_path") or payload.get("transcriptPath") or "")
    if not cid or not transcript_path:
        return {}
    ctx = get_latest_context_tokens(transcript_path)
    if ctx <= 0:
        return {}
    kwargs: dict[str, Any] = {"is_subagent": False, "cfg": cfg}
    if state_path is not None:
        kwargs["state_path"] = state_path
    action = evaluate_context_guard(f"claude:{cid}", ctx, **kwargs)
    if not action:
        return {}
    return {"systemMessage": action["message"]}


def handle_claude_pre_tool_use(
    payload: dict[str, Any],
    cfg: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Claude Code PreToolUse hook running pluggable zero-token guards."""
    cfg = cfg or load_config()
    tool_name = str(payload.get("tool_name") or payload.get("toolName") or "")
    tool_input = payload.get("tool_input") or payload.get("toolInput") or {}
    if not isinstance(tool_input, dict):
        tool_input = {}
    decision = run_pre_tool_guards(tool_name, tool_input, cfg)
    if decision is not None:
        reason = str(decision.get("reason") or "Blocked by AgentFork guard.")
        return {
            "decision": "deny",
            "reason": reason,
            "hookSpecificOutput": {
                "hookEventName": "PreToolUse",
                "permissionDecision": "deny",
                "permissionDecisionReason": reason,
            },
        }
    return {"decision": "allow"}


def build_headless_command(prompt: str, *, model: str = "") -> list[str]:
    cmd = ["claude", "-p"]
    if model:
        cmd.extend(["--model", model])
    cmd.append(prompt)
    return cmd
