"""Antigravity CLI (agy) adapter: log parser, 4x blocker, flash router, 180k guard, headless driver."""

from __future__ import annotations

import collections
import glob
import json
import os
import re
import sqlite3
import subprocess
from typing import Any

from agentfork.adapters import is_data_or_log_path
from agentfork.core.config import load_config
from agentfork.core.context_guard import evaluate_context_guard
from agentfork.core.schema import SessionRecord
from agentfork.guards import run_pre_tool_guards

BUILTIN_SUBAGENTS = {"self", "research", "image-generator"}
TAIL_BYTES = 256 * 1024

HIGH_STAKES_RE = re.compile(
    r"(?:"
    r"\b(?:algorithm|architect|architecture|breakthrough|gold|medal|champion|"
    r"kernel|cuda|triton|core|implement|implementation|refactor|debug|debugging|"
    r"root[\s_-]?cause|fix|design|optimiz\w*|solver|hard|deep|complex|"
    r"campaign|commander|exploit|security\s+fix|migration|xhigh|pro)\b"
    r"|算法|架构|攻坚|核心|实现|重构|冲金|金牌|突破|根因|优化|设计|修复|深度"
    r")",
    re.IGNORECASE,
)

LIGHT_ROLE_RE = re.compile(
    r"(?:"
    r"\b(?:research\w*|scout|search|explor\w*|survey|log\w*|metric\w*|"
    r"summar\w*|monitor\w*|status|check\w*|verif\w*|qa|smoke|lint\w*|"
    r"screenshot\w*|ui[\s_-]?check|docs?|document\w*|cleanup|clean[\s_-]?up|"
    r"triage|inspect\w*|inventory|audit\w*|report\w*|read\w*|fetch\w*)\b"
    r"|检索|调研|日志|汇总|总结|巡检|验证|验收|监控|清理|截图|盘点|状态|文档|审计|报告"
    r")",
    re.IGNORECASE,
)

AGY_CUSTOM_AGENT_CMD_RE = re.compile(r"\bagy\b[^\n;|&]*\s--agent(?:=|\s+)\S+")


def _clean_str(val: Any) -> str:
    if val is None:
        return ""
    s = str(val).strip()
    if len(s) >= 2 and s[0] == '"' and s[-1] == '"':
        s = s[1:-1].strip()
    return s


def _extract_read_path(raw_args: Any) -> str:
    if isinstance(raw_args, str):
        try:
            raw_args = json.loads(raw_args)
        except Exception:
            return ""
    if not isinstance(raw_args, dict):
        return ""
    p = raw_args.get("Path") or raw_args.get("path") or raw_args.get("AbsolutePath") or ""
    return str(p).strip().strip('"').strip("'")


def map_open_agy_windows() -> dict[str, dict[str, Any]]:
    """Map conversation_id -> tmux pane metadata for active agy processes."""
    tty_to_tmux: dict[str, tuple[str, str]] = {}
    try:
        out = subprocess.check_output(
            ["tmux", "list-panes", "-a", "-F", "#{session_name}:#{window_index}.#{pane_index}|#{window_name}|#{pane_tty}"],
            text=True,
            timeout=2.0,
            stderr=subprocess.DEVNULL,
        )
        for ln in out.splitlines():
            parts = ln.split("|")
            if len(parts) == 3:
                loc, wname, ptty = parts
                tty_to_tmux[ptty.replace("/dev/", "")] = (loc, wname)
    except Exception:
        pass

    cid_map: dict[str, dict[str, Any]] = {}
    try:
        user = os.environ.get("USER") or ""
        cmd = ["ps", "-u", user, "-o", "pid=,tty=,comm=,args="] if user else ["ps", "-eo", "pid=,tty=,comm=,args="]
        ps_out = subprocess.check_output(cmd, text=True, timeout=2.0, stderr=subprocess.DEVNULL)
        for ln in ps_out.splitlines():
            parts = ln.split(None, 3)
            if len(parts) < 3 or parts[2] != "agy" or "--hub" in ln:
                continue
            pid = int(parts[0])
            tty = parts[1]
            tinfo = tty_to_tmux.get(tty)
            label = f"tmux {tinfo[0]} ({tinfo[1]})" if tinfo else f"tty:{tty}"
            try:
                for fd in os.listdir(f"/proc/{pid}/fd"):
                    try:
                        target = os.readlink(f"/proc/{pid}/fd/{fd}")
                        if "/presence/" in target and target.endswith(".lock"):
                            cid = os.path.basename(target)[:-5]
                            cid_map[cid] = {"pid": pid, "tty": tty, "label": label}
                    except OSError:
                        pass
            except OSError:
                pass
    except Exception:
        pass
    return cid_map


def load_summary_meta() -> dict[str, dict[str, Any]]:
    meta: dict[str, dict[str, Any]] = {}
    for label, base in [("cli", "~/.gemini/antigravity-cli"), ("hub", "~/.gemini/antigravity")]:
        db = os.path.expanduser(f"{base}/conversation_summaries.db")
        if not os.path.isfile(db):
            continue
        try:
            conn = sqlite3.connect(f"file:{db}?mode=ro", uri=True, timeout=1.0)
            rows = conn.execute(
                "SELECT conversation_id, parent_conversation_id, nesting_depth, status, not_fully_idle, title "
                "FROM conversation_summaries"
            ).fetchall()
            conn.close()
            for r in rows:
                cid = r[0]
                if cid not in meta or label == "cli":
                    meta[cid] = {
                        "parent": r[1] or "",
                        "depth": int(r[2] or 0),
                        "status": (r[3] or "").replace("CASCADE_RUN_STATUS_", ""),
                        "not_fully_idle": int(r[4] or 0),
                        "title": r[5] or "",
                    }
        except Exception:
            continue
    return meta


def is_subagent_conversation(cid: str) -> bool:
    if not cid:
        return False
    for base in ("~/.gemini/antigravity-cli", "~/.gemini/antigravity"):
        db = os.path.expanduser(f"{base}/conversation_summaries.db")
        if not os.path.isfile(db):
            continue
        try:
            conn = sqlite3.connect(f"file:{db}?mode=ro", uri=True, timeout=0.5)
            row = conn.execute(
                "SELECT parent_conversation_id, nesting_depth FROM conversation_summaries WHERE conversation_id = ?",
                (cid,),
            ).fetchone()
            conn.close()
            if row is not None:
                return bool(row[0]) or int(row[1] or 0) > 0
        except Exception:
            continue
    return False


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
            if '"PLANNER_RESPONSE"' not in ln and '"CHECKPOINT"' not in ln:
                continue
            try:
                obj = json.loads(ln)
            except Exception:
                continue
            if obj.get("type") not in ("PLANNER_RESPONSE", "CHECKPOINT"):
                continue
            ctx = int(obj.get("input_tokens") or 0) + int(obj.get("cache_read_tokens") or 0)
            if ctx > 0:
                return ctx
    except Exception:
        pass
    return 0


def collect_sessions(
    start_utc_str: str,
    cutoff_epoch: float,
    cut_10m_str: str,
    cut_30m_str: str,
    cut_2h_str: str,
    base_dirs: tuple[str, ...] = ("~/.gemini/antigravity-cli", "~/.gemini/antigravity"),
) -> list[SessionRecord]:
    meta = load_summary_meta()
    win_map = map_open_agy_windows()

    def find_root(cid: str) -> str:
        seen = set()
        cur = cid
        while cur in meta and meta[cur]["parent"] and cur not in seen:
            seen.add(cur)
            cur = meta[cur]["parent"]
        return cur

    records: list[SessionRecord] = []
    seen_cids: set[str] = set()

    for base in base_dirs:
        bdir = os.path.expanduser(f"{base}/brain")
        if not os.path.isdir(bdir):
            continue
        for tp in glob.glob(os.path.join(bdir, "*", ".system_generated", "logs", "transcript.jsonl")):
            try:
                if os.path.getmtime(tp) < cutoff_epoch:
                    continue
            except OSError:
                continue
            cid = os.path.basename(os.path.dirname(os.path.dirname(os.path.dirname(tp))))
            if cid in seen_cids:
                continue
            seen_cids.add(cid)

            rec = parse_transcript(
                tp,
                cid=cid,
                start_utc_str=start_utc_str,
                cut_10m_str=cut_10m_str,
                cut_30m_str=cut_30m_str,
                cut_2h_str=cut_2h_str,
            )
            if rec is None:
                continue
            root_id = find_root(cid)
            m_info = meta.get(cid, {})
            w_info = win_map.get(root_id) or win_map.get(cid)
            rec.root = root_id
            rec.parent = m_info.get("parent", "")
            rec.depth = m_info.get("depth", 0)
            rec.status = "RUN" if (m_info.get("status") == "RUNNING" or m_info.get("not_fully_idle")) else "IDLE"
            rec.not_fully_idle = m_info.get("not_fully_idle", 0)
            rec.title = m_info.get("title", "")
            rec.window = w_info["label"] if w_info else ""
            records.append(rec)

    return records


def parse_transcript(
    transcript_path: str,
    *,
    cid: str,
    start_utc_str: str,
    cut_10m_str: str,
    cut_30m_str: str,
    cut_2h_str: str,
) -> SessionRecord | None:
    unc = cac = out = turns = over200k = xhigh_turns = 0
    tok_10m = tok_30m = tok_2h = turns_10m = 0
    poll_30m = read_30m = data_read_30m = code_read_30m = 0
    read_paths_30m: collections.Counter[str] = collections.Counter()
    max_ctx = 0
    models: dict[str, int] = collections.defaultdict(int)
    first_ts = last_ts = ""

    try:
        with open(transcript_path, "r", encoding="utf-8", errors="ignore") as f:
            for ln in f:
                if '"PLANNER_RESPONSE"' not in ln and '"CHECKPOINT"' not in ln:
                    continue
                try:
                    o = json.loads(ln)
                except Exception:
                    continue
                otype = o.get("type")
                if otype not in ("PLANNER_RESPONSE", "CHECKPOINT"):
                    continue
                ts = str(o.get("created_at") or "")
                if ts < start_utc_str:
                    continue
                i_tok = int(o.get("input_tokens") or 0)
                c_tok = int(o.get("cache_read_tokens") or 0)
                o_tok = int(o.get("output_tokens") or 0)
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

                m = str(o.get("model") or ("checkpoint" if otype == "CHECKPOINT" else "unknown"))
                models[m] += tot
                if "xhigh" in m.lower():
                    xhigh_turns += 1

                if not first_ts or ts < first_ts:
                    first_ts = ts
                if not last_ts or ts > last_ts:
                    last_ts = ts

                if ts >= cut_2h_str:
                    tok_2h += tot
                if ts >= cut_30m_str:
                    tok_30m += tot
                    for tc in o.get("tool_calls") or []:
                        if not isinstance(tc, dict):
                            continue
                        tname = str(tc.get("name") or "")
                        if tname in ("schedule", "manage_task"):
                            poll_30m += 1
                        elif tname == "read_file":
                            read_30m += 1
                            rpath = _extract_read_path(tc.get("args"))
                            if rpath:
                                read_paths_30m[os.path.basename(rpath)] += 1
                            if is_data_or_log_path(rpath):
                                data_read_30m += 1
                            else:
                                code_read_30m += 1
                        elif tname == "run_command":
                            if "sleep " in str(tc.get("args") or ""):
                                poll_30m += 1
                if ts >= cut_10m_str:
                    tok_10m += tot
                    turns_10m += 1
    except OSError:
        return None

    if turns == 0:
        return None

    return SessionRecord(
        cli="agy",
        cid=cid,
        root=cid,
        tot=unc + cac + out,
        unc=unc,
        cac=cac,
        out=out,
        turns=turns,
        over200k=over200k,
        xhigh_turns=xhigh_turns,
        max_ctx=max_ctx,
        tok_10m=tok_10m,
        turns_10m=turns_10m,
        tok_30m=tok_30m,
        tok_2h=tok_2h,
        poll_30m=poll_30m,
        read_30m=read_30m,
        data_read_30m=data_read_30m,
        code_read_30m=code_read_30m,
        top_read_30m=list(read_paths_30m.most_common(1)[0]) if read_paths_30m else None,
        models=dict(models),
        first_ts=first_ts,
        last_ts=last_ts,
    )


def _should_route_to_flash(spec: dict[str, Any]) -> tuple[bool, str]:
    model = _clean_str(spec.get("Model") or spec.get("model")).lower()
    if model and model != "inherit":
        return False, ""

    type_name = _clean_str(spec.get("TypeName") or spec.get("typeName") or spec.get("type_name")).lower()
    role = _clean_str(spec.get("Role") or spec.get("role"))
    prompt = _clean_str(spec.get("Prompt") or spec.get("prompt"))

    if type_name == "research":
        return True, "Built-in read-only subagent `research` auto-routed to `flash`."

    if role and LIGHT_ROLE_RE.search(role):
        combined = f"{role}\n{prompt[:400]}"
        if not HIGH_STAKES_RE.search(combined):
            return True, f"Lightweight subagent role `{role}` auto-routed from `inherit` to `flash`."

    return False, ""


def handle_pre_tool_use(payload: dict[str, Any], cfg: dict[str, Any] | None = None) -> dict[str, Any]:
    """PreToolUse hook: block 4x custom agents and auto-route lightweight subagents to flash."""
    cfg = cfg or load_config()
    block_4x = bool(cfg.get("block_4x_custom_agents", True))

    tool_call = payload.get("toolCall") if isinstance(payload.get("toolCall"), dict) else {}
    tool_name = _clean_str(tool_call.get("name")).lower()
    args = tool_call.get("args") if isinstance(tool_call.get("args"), dict) else {}

    # 1. Block 4x custom agent creation / invocation
    if block_4x:
        if tool_name == "define_subagent":
            return {
                "decision": "deny",
                "reason": (
                    "[AgentFork 4x Guard] `define_subagent` creates a custom agent billed at 4x Gemini quota "
                    "in agy >= 1.5.17. Use built-in `invoke_subagent` with TypeName='self' or 'research' "
                    "and put role instructions in Prompt / SKILL.md instead (1x standard quota)."
                ),
            }
        if tool_name == "run_command":
            cmd_line = _clean_str(args.get("CommandLine") or args.get("commandLine"))
            if AGY_CUSTOM_AGENT_CMD_RE.search(cmd_line):
                return {
                    "decision": "deny",
                    "reason": (
                        "[AgentFork 4x Guard] `agy --agent <custom>` triggers 4x Gemini quota billing in agy >= 1.5.17. "
                        "Run `agy -p` without `--agent` and pass role instructions via prompt or SKILL.md (1x standard quota)."
                    ),
                }
        if tool_name == "invoke_subagent":
            tname = _clean_str(args.get("TypeName") or args.get("typeName") or args.get("type_name")).lower()
            if tname and tname not in BUILTIN_SUBAGENTS:
                return {
                    "decision": "deny",
                    "reason": (
                        f"[AgentFork 4x Guard] Custom subagent TypeName='{tname}' triggers 4x Gemini quota billing "
                        "in agy >= 1.5.17. Use built-in TypeName='self' or 'research' with Model='flash'/'pro' instead."
                    ),
                }

    # 2. Pluggable zero-token guardrails (secret leak / protected write scope)
    guard_decision = run_pre_tool_guards(tool_name, args, cfg)
    if guard_decision is not None:
        return guard_decision

    # 3. Auto-route lightweight subagents to flash (if parent isn't already flash)
    parent_model = _clean_str(payload.get("modelName")).lower()
    if tool_name == "invoke_subagent" and "flash" not in parent_model:
        if any(k in args for k in ("TypeName", "Role", "Prompt", "typeName", "role", "prompt")):
            route, reason = _should_route_to_flash(args)
            if route:
                return {"decision": "allow", "reason": reason, "overwrite": {"Model": "flash"}}

    return {"decision": "allow"}


def handle_post_invocation(
    payload: dict[str, Any],
    cfg: dict[str, Any] | None = None,
    *,
    state_path: str | None = None,
    subagent_override: bool | None = None,
) -> dict[str, Any]:
    """PostInvocation hook: 180k/260k context guardrail."""
    cid = str(payload.get("conversationId") or "")
    transcript_path = str(payload.get("transcriptPath") or "")
    if not cid or not transcript_path:
        return {}

    ctx = get_latest_context_tokens(transcript_path)
    if ctx <= 0:
        return {}

    is_sub = is_subagent_conversation(cid) if subagent_override is None else subagent_override
    kwargs: dict[str, Any] = {"is_subagent": is_sub, "cfg": cfg}
    if state_path is not None:
        kwargs["state_path"] = state_path
    action = evaluate_context_guard(cid, ctx, **kwargs)
    if not action:
        return {}

    if is_sub:
        return {"injectSteps": [{"systemMessage": {"systemMessage": action["message"]}}]}
    return {
        "injectSteps": [
            {
                "systemMessage": {
                    "systemMessage": "",
                    "metadata": {"user_markdown": action["message"]},
                }
            }
        ]
    }


def build_headless_command(prompt: str, *, model: str = "") -> list[str]:
    """Build a 1x-quota headless `agy -p` command (never passes --agent)."""
    cmd = ["agy", "-p"]
    if model:
        cmd.extend(["--model", model])
    cmd.append(prompt)
    return cmd
