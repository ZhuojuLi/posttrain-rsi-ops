"""Unified configuration loader for AgentFork + AI Employees."""

from __future__ import annotations

import json
import os
from copy import deepcopy
from typing import Any

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
CONFIG_PATH = os.path.expanduser("~/.config/agentfork/config.json")
LEGACY_TOKEN_GUARD_CONFIG = os.path.expanduser("~/.config/token-guard/config.json")
STATE_DIR = os.path.expanduser("~/.local/state/agentfork")

DEFAULT_CONFIG: dict[str, Any] = {
    "enabled": True,
    "targets": ["agy", "claude", "codex", "pi"],
    # Watchdog & alert thresholds
    "burn_10m_warning_m": 15.0,
    "burn_10m_critical_m": 25.0,
    "daily_warning_m": 200.0,
    "daily_critical_m": 400.0,
    "over200k_turns_warning": 20,
    "subagent_xhigh_turns_warning": 120,
    "poll_calls_30m_warning": 8,
    "data_read_file_30m_warning": 20,
    "read_file_30m_warning": 80,
    "cooldown_minutes": 60,
    # Runtime context-guard thresholds (in thousands of tokens)
    "context_guard_enabled": True,
    "context_guard_warn_k": 180,
    "context_guard_urgent_k": 260,
    "context_guard_reset_k": 140,
    # 4x custom-agent billing protection (agy >= 1.5.17)
    "block_4x_custom_agents": True,
    # Pluggable zero-token PreToolUse guardrails
    "secret_guard_enabled": True,
    "secret_guard_block_paths": False,
    "scope_guard_enabled": True,
    "protected_paths": [],
    # Skill discovery & project decision ledger
    "skills_dirs": [os.path.join(REPO_ROOT, "skills")],
    "shared_dir": os.path.join(REPO_ROOT, "shared"),
    "max_skill_chars": 6000,
    "max_context_chars": 6000,
    # Heterogeneous Brain / Worker routing table
    "roles": {
        "brain": {"cli": "agy", "model": "pro"},
        "scout": {"cli": "agy", "model": "flash"},
        "coder": {"cli": "codex", "model": ""},
        "verifier": {"cli": "agy", "model": "flash"},
        "researcher_a": {"cli": "agy", "model": "pro"},
        "researcher_b": {"cli": "codex", "model": ""},
        "synthesizer": {"cli": "agy", "model": "pro"},
    },
    # Optional notification binary (e.g. ~/.local/bin/notify)
    "notify_bin": os.path.expanduser("~/.local/bin/notify"),
}


def load_config(path: str | None = None) -> dict[str, Any]:
    cfg = deepcopy(DEFAULT_CONFIG)
    candidates = [path] if path else [LEGACY_TOKEN_GUARD_CONFIG, CONFIG_PATH]
    for p in candidates:
        if not p or not os.path.isfile(p):
            continue
        try:
            with open(p, "r", encoding="utf-8") as f:
                user_cfg = json.load(f)
            if isinstance(user_cfg, dict):
                roles = user_cfg.get("roles")
                for k, v in user_cfg.items():
                    if k == "roles" and isinstance(roles, dict):
                        cfg["roles"].update(roles)
                    else:
                        cfg[k] = v
        except Exception:
            continue
    return cfg
