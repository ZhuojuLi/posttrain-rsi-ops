"""Unified data models shared across all CLI adapters."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass
class SessionRecord:
    cli: str  # "agy" | "claude" | "codex" | "pi"
    cid: str
    root: str = ""
    parent: str = ""
    depth: int = 0
    status: str = "IDLE"  # "RUN" | "IDLE" | "UNKNOWN"
    not_fully_idle: int = 0
    window: str = ""
    title: str = ""
    tot: int = 0
    unc: int = 0
    cac: int = 0
    out: int = 0
    turns: int = 0
    over200k: int = 0
    xhigh_turns: int = 0
    max_ctx: int = 0
    tok_10m: int = 0
    turns_10m: int = 0
    tok_30m: int = 0
    tok_2h: int = 0
    poll_30m: int = 0
    read_30m: int = 0
    data_read_30m: int = 0
    code_read_30m: int = 0
    top_read_30m: list[Any] | None = None
    models: dict[str, int] = field(default_factory=dict)
    first_ts: str = ""
    last_ts: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class Alert:
    key: str
    level: str  # "warning" | "critical"
    text: str
    daily_once: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class WorkerStage:
    name: str
    role: str  # "brain" | "scout" | "coder" | "verifier" | custom
    prompt: str
    cli: str = ""
    model: str = ""
    cwd: str = ""
    timeout_sec: int = 600
    handoff_out: str = ""
    depends_on: list[str] = field(default_factory=list)
    # Optional orchestration extensions (100% backward-compatible defaults)
    skills: list[str] = field(default_factory=list)
    context_files: list[str] = field(default_factory=list)
    project: str = ""
    blind: bool = False
    readonly: bool = False


@dataclass
class WorkerResult:
    stage: str
    role: str
    cli: str
    model: str
    returncode: int
    duration_sec: float
    stdout_tail: str
    stderr_tail: str
    handoff_path: str = ""
    command: list[str] = field(default_factory=list)
    skills: list[str] = field(default_factory=list)
    context_files: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
