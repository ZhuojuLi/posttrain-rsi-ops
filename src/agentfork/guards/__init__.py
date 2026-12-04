"""Pluggable zero-token PreToolUse guardrails."""

from __future__ import annotations

from typing import Any, Callable

from agentfork.guards.scope_guard import check_scope_guard
from agentfork.guards.secret_guard import check_secret_guard

GuardFn = Callable[[str, dict[str, Any], dict[str, Any]], dict[str, Any] | None]

DEFAULT_PRE_TOOL_GUARDS: tuple[GuardFn, ...] = (
    check_secret_guard,
    check_scope_guard,
)


def run_pre_tool_guards(
    tool_name: str,
    args: dict[str, Any],
    cfg: dict[str, Any],
    *,
    guards: tuple[GuardFn, ...] = DEFAULT_PRE_TOOL_GUARDS,
) -> dict[str, Any] | None:
    """Run all enabled PreToolUse guards and return the first deny decision, or None."""
    for guard in guards:
        decision = guard(tool_name, args, cfg)
        if decision and decision.get("decision") == "deny":
            return decision
    return None
