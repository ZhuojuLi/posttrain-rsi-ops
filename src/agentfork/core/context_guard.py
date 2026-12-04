"""Shared 180k / 260k context-guard state machine with dedup and /compact reset."""

from __future__ import annotations

import json
import os
import time
from typing import Any

from agentfork.core.config import STATE_DIR, load_config

DEFAULT_STATE_PATH = os.path.join(STATE_DIR, "context_guard_state.json")
STATE_TTL_SEC = 7 * 86400


def load_guard_state(path: str = DEFAULT_STATE_PATH) -> dict[str, Any]:
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        if isinstance(data, dict):
            return data
    except Exception:
        pass
    return {}


def save_guard_state(state: dict[str, Any], path: str = DEFAULT_STATE_PATH) -> None:
    try:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        now = time.time()
        pruned = {
            k: v
            for k, v in state.items()
            if isinstance(v, dict) and (now - float(v.get("ts", 0))) < STATE_TTL_SEC
        }
        tmp = f"{path}.{os.getpid()}.tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(pruned, f, ensure_ascii=False)
        os.replace(tmp, path)
    except Exception:
        pass


def evaluate_context_guard(
    cid: str,
    ctx_tokens: int,
    *,
    is_subagent: bool = False,
    cfg: dict[str, Any] | None = None,
    state_path: str = DEFAULT_STATE_PATH,
) -> dict[str, Any] | None:
    """Return a guard action dict if a new tier is crossed, else None.

    Action dict:
      {"tier": 1|2, "ctx_k": float, "is_subagent": bool, "message": str}
    """
    cfg = cfg or load_config()
    if not cfg.get("context_guard_enabled", True) or not cid or ctx_tokens <= 0:
        return None

    warn_tok = int(cfg.get("context_guard_warn_k", 180)) * 1000
    urgent_tok = int(cfg.get("context_guard_urgent_k", 260)) * 1000
    reset_tok = int(cfg.get("context_guard_reset_k", 140)) * 1000

    state = load_guard_state(state_path)
    prev = state.get(cid) if isinstance(state.get(cid), dict) else {}
    prev_tier = int(prev.get("tier", 0))

    if ctx_tokens < reset_tok:
        if prev_tier != 0:
            state[cid] = {"tier": 0, "ts": time.time()}
            save_guard_state(state, state_path)
        return None

    tier = 2 if ctx_tokens >= urgent_tok else (1 if ctx_tokens >= warn_tok else 0)
    if tier == 0 or tier <= prev_tier:
        return None

    state[cid] = {"tier": tier, "ts": time.time(), "ctx": ctx_tokens}
    save_guard_state(state, state_path)

    ctx_k = ctx_tokens / 1000.0
    if is_subagent:
        if tier >= 2:
            msg = (
                f"[AgentFork Context Guard - Urgent] Current context is {ctx_k:.0f}k tokens "
                "(well above 200k). Stop exploring or starting new edits immediately: "
                "save your handoff to disk and return to the Brain now."
            )
        else:
            msg = (
                f"[AgentFork Context Guard] Current context is {ctx_k:.0f}k tokens "
                "(approaching the 200k tier). Do not start a new milestone. "
                "Finish your current atomic step/verification, write a concise handoff "
                "(changed files, verified results, remaining work), and return to the Brain "
                "so a fresh worker can continue cleanly."
            )
    else:
        if tier >= 2:
            msg = (
                f"> 🔴 **AgentFork Context Guard**：当前上下文已达 **{ctx_k:.0f}k**（大幅超过 200k 台阶），"
                "强烈建议立即执行 `/compact` 或新开会话。"
            )
        else:
            msg = (
                f"> 🟠 **AgentFork Context Guard**：当前上下文已达 **{ctx_k:.0f}k**（接近 200k 计费台阶），"
                "建议本轮结束后输入 `/compact` 或 `/compact <下一步指令>` 压缩上下文。"
            )

    return {
        "tier": tier,
        "ctx_k": round(ctx_k, 1),
        "is_subagent": is_subagent,
        "message": msg,
    }
