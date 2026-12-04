"""Zero-token write-scope and protected-path guardrail."""

from __future__ import annotations

import fnmatch
import os
import re
from typing import Any

_WRITE_TOOLS = {"write_file", "edit_file", "write", "edit", "multiedit"}
_PATH_ARG_KEYS = ("Path", "path", "file_path", "AbsolutePath", "target_file")
_SHELL_MUTATE_RE = re.compile(
    r"(?:\b(?:rm|mv|cp|chmod|chown|truncate|tee)\b|\bsed\s+-i\b|>{1,2}\s*\S)",
    re.IGNORECASE,
)


def _load_protected_patterns(cfg: dict[str, Any]) -> list[str]:
    patterns: list[str] = []
    for item in cfg.get("protected_paths") or []:
        s = str(item).strip()
        if s and s not in patterns:
            patterns.append(s)
    env_raw = os.environ.get("AGENTFORK_PROTECTED_PATHS", "").strip()
    if env_raw:
        for item in env_raw.split(os.pathsep):
            s = item.strip()
            if s and s not in patterns:
                patterns.append(s)
    return patterns


def _matches_pattern(path: str, pattern: str) -> bool:
    norm_path = os.path.normpath(os.path.expanduser(path)).replace("\\", "/")
    norm_pat = pattern.strip().replace("\\", "/")
    if not norm_pat:
        return False
    base = os.path.basename(norm_path)
    if norm_pat.startswith("**/"):
        suffix = norm_pat[3:]
        if fnmatch.fnmatch(norm_path, f"*/{suffix}") or fnmatch.fnmatch(base, suffix) or norm_path.endswith(f"/{suffix}"):
            return True
    if fnmatch.fnmatch(norm_path, norm_pat) or fnmatch.fnmatch(base, norm_pat):
        return True
    if os.path.isabs(norm_pat):
        exp_pat = os.path.normpath(os.path.expanduser(norm_pat)).replace("\\", "/")
        if norm_path == exp_pat or norm_path.startswith(exp_pat.rstrip("/") + "/"):
            return True
    return False


def _extract_target_path(args: dict[str, Any]) -> str:
    for key in _PATH_ARG_KEYS:
        val = args.get(key)
        if isinstance(val, str) and val.strip():
            return val.strip().strip('"').strip("'")
    return ""


def check_scope_guard(
    tool_name: str,
    args: dict[str, Any],
    cfg: dict[str, Any],
) -> dict[str, Any] | None:
    """Block writes/mutations targeting configured `protected_paths`."""
    if not cfg.get("scope_guard_enabled", True):
        return None
    patterns = _load_protected_patterns(cfg)
    if not patterns:
        return None

    tname = tool_name.strip().lower()
    if tname in _WRITE_TOOLS:
        target = _extract_target_path(args)
        if target:
            for pat in patterns:
                if _matches_pattern(target, pat):
                    return {
                        "decision": "deny",
                        "reason": (
                            f"[AgentFork Scope Guard] Blocked `{tool_name}` on protected path `{target}` "
                            f"(matched `{pat}`). Write proposals to your handoff or inbox instead."
                        ),
                    }

    if tname in ("run_command", "bash"):
        cmd = str(args.get("CommandLine") or args.get("commandLine") or args.get("command") or "")
        if cmd and _SHELL_MUTATE_RE.search(cmd):
            for token in re.findall(r"[^\s'\"`;&|<>]+", cmd):
                for pat in patterns:
                    if _matches_pattern(token, pat):
                        return {
                            "decision": "deny",
                            "reason": (
                                f"[AgentFork Scope Guard] Blocked mutating shell command targeting "
                                f"protected path `{token}` (matched `{pat}`)."
                            ),
                        }

    return None
