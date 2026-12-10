"""Zero-token secret and credential leak guardrail."""

from __future__ import annotations

import re
from typing import Any

_SAFE_PLACEHOLDER_RE = re.compile(
    r"(?:xxxx|your[_-]|example|dummy|sample|placeholder|redacted|changeme|test[_-]?key|123456[7]890)",
    re.IGNORECASE,
)

_SECRET_RULES: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("private key block", re.compile(r"-----BEGIN (?:[A-Z0-9 ]+)?PRIVATE KEY-----")),
    ("OpenAI/Anthropic API key", re.compile(r"\bsk-(?:ant-|proj-)?[A-Za-z0-9_-]{20,}\b")),
    ("GitHub personal access token", re.compile(r"\b(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{20,}\b")),
    ("GitHub fine-grained PAT", re.compile(r"\bgithub_pat_[A-Za-z0-9_]{20,}\b")),
    ("AWS access key ID", re.compile(r"\bAK" r"IA[0-9A-Z]{16}\b")),
    ("Slack API token", re.compile(r"\bxox[baprs]-[A-Za-z0-9-]{16,}\b")),
)

_PERSONAL_PATH_RE = re.compile(r"(?:/(?:home)/[A-Za-z0-9._-]+/|/(?:Users)/[A-Za-z0-9._-]+/|/(?:mnt)/[A-Za-z0-9._-]+/[A-Za-z0-9._-]+/)")

_TEXT_ARG_KEYS = (
    "Content",
    "content",
    "Replacement",
    "replacement",
    "new_string",
    "newText",
    "CommandLine",
    "commandLine",
    "command",
)

_INSPECTED_TOOLS = {"write_file", "edit_file", "run_command", "write", "edit", "multiedit", "bash"}


def scan_text_for_secrets(text: str, *, block_personal_paths: bool = False) -> list[str]:
    """Return matched secret rule labels without ever echoing the secret value."""
    if not text:
        return []
    findings: list[str] = []
    for label, pattern in _SECRET_RULES:
        for m in pattern.finditer(text):
            snippet = m.group(0)
            if label != "private key block" and _SAFE_PLACEHOLDER_RE.search(snippet):
                continue
            if label not in findings:
                findings.append(label)
            break
    if block_personal_paths and _PERSONAL_PATH_RE.search(text):
        findings.append("host personal directory path")
    return findings


def check_secret_guard(
    tool_name: str,
    args: dict[str, Any],
    cfg: dict[str, Any],
) -> dict[str, Any] | None:
    """Return a deny decision dict if tool args appear to write/print live credentials."""
    if not cfg.get("secret_guard_enabled", True):
        return None
    tname = tool_name.strip().lower()
    if tname not in _INSPECTED_TOOLS:
        return None

    block_paths = bool(cfg.get("secret_guard_block_paths", False))
    texts: list[str] = []
    for key in _TEXT_ARG_KEYS:
        val = args.get(key)
        if isinstance(val, str) and val:
            texts.append(val)
    # Handle MultiEdit-style list of edits
    edits = args.get("edits")
    if isinstance(edits, list):
        for item in edits:
            if isinstance(item, dict):
                for k in ("new_string", "replacement", "Replacement"):
                    v = item.get(k)
                    if isinstance(v, str) and v:
                        texts.append(v)

    findings: list[str] = []
    for chunk in texts:
        for label in scan_text_for_secrets(chunk, block_personal_paths=block_paths):
            if label not in findings:
                findings.append(label)

    if findings:
        joined = ", ".join(findings)
        return {
            "decision": "deny",
            "reason": (
                f"[AgentFork Secret Guard] Blocked `{tool_name}`: detected potential sensitive material "
                f"({joined}). Read secrets from env/private files at runtime instead of writing or echoing them."
            ),
        }
    return None
