"""Zero-token deterministic task-size triage for automatic routing (small / medium / large)."""

from __future__ import annotations

import os
import re
from dataclasses import asdict, dataclass, field
from typing import Any

LARGE_KEYWORDS_RE = re.compile(
    r"(?:"
    r"\b(?:refactor|rewrite|migrate|migration|architect|architecture|redesign|"
    r"multi[\s_-]?file|across\s+the\s+repo|entire\s+codebase|end[\s_-]?to[\s_-]?end|"
    r"full\s+audit|benchmark|overhaul|pipeline|framework)\b"
    r"|重构|重写|迁移|架构|全面审计|多文件|整个项目|端到端|全链路|彻底改造"
    r")",
    re.IGNORECASE,
)

MEDIUM_KEYWORDS_RE = re.compile(
    r"(?:"
    r"\b(?:implement|add\s+feature|fix\s+bug|debug|unit\s+test|pytest|integration\s+test|"
    r"middleware|endpoint|optimize|performance|ci|lint|verify)\b"
    r"|实现|新增功能|修\s*bug|修复|排查|单测|单元测试|集成测试|性能优化|验证"
    r")",
    re.IGNORECASE,
)

SMALL_KEYWORDS_RE = re.compile(
    r"(?:"
    r"\b(?:typo|rename|comment|docstring|explain|what\s+is|how\s+does|one[\s_-]?line|"
    r"quick\s+check|status|bump\s+version|format)\b"
    r"|拼写|错别字|注释|解释一下|什么是|怎么用|改一行|查一下状态|看下"
    r")",
    re.IGNORECASE,
)

READONLY_KEYWORDS_RE = re.compile(
    r"(?:"
    r"\b(?:explain|what\s+is|how\s+does|inspect|find|locate|search|summarize|status|check)\b"
    r"|解释|什么是|怎么用|查一下|找一下|总结|汇总|看看|排查原因"
    r")",
    re.IGNORECASE,
)

FILE_PATH_RE = re.compile(r"(?:^|[\s`'\"(])([A-Za-z0-9_./-]+\.(?:py|ts|tsx|js|jsx|go|rs|java|cpp|c|h|md|json|yaml|yml|sh))\b")


@dataclass
class TriageDecision:
    tier: str  # "small" | "medium" | "large"
    strategy: str  # "direct" | "fast-3stage" | "brain-dag"
    score: int
    readonly: bool = False
    reasons: list[str] = field(default_factory=list)
    large_files_found: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _count_lines(path: str, limit: int = 2000) -> int:
    try:
        n = 0
        with open(path, "r", encoding="utf-8", errors="ignore") as f:
            for _ in f:
                n += 1
                if n >= limit:
                    return n
        return n
    except OSError:
        return 0


def triage_task(
    prompt: str,
    *,
    work_dir: str = ".",
    verify_cmd: str = "",
    large_file_lines: int = 800,
) -> TriageDecision:
    """Classify a task into small / medium / large in <5ms with 0 LLM tokens."""
    text = prompt.strip()
    score = 0
    reasons: list[str] = []
    large_files: list[str] = []

    # 1. Inspect referenced files in work_dir
    refs = set(FILE_PATH_RE.findall(text))
    existing_refs = []
    for rel in sorted(refs):
        full = rel if os.path.isabs(rel) else os.path.join(work_dir, rel)
        if os.path.isfile(full):
            existing_refs.append(rel)
            lines = _count_lines(full)
            if lines >= large_file_lines:
                large_files.append(f"{rel} ({lines}+ lines)")

    if large_files:
        score += 3
        reasons.append(f"references giant file(s): {', '.join(large_files)}")
    if len(existing_refs) >= 3 or len(refs) >= 4:
        score += 2
        reasons.append(f"touches multiple files ({max(len(existing_refs), len(refs))})")

    # 2. Keyword signals
    if LARGE_KEYWORDS_RE.search(text):
        score += 3
        reasons.append("matches large/refactor/architecture scope keywords")
    elif MEDIUM_KEYWORDS_RE.search(text):
        score += 2
        reasons.append("matches implementation/debug/test scope keywords")

    if SMALL_KEYWORDS_RE.search(text) and not large_files and not LARGE_KEYWORDS_RE.search(text):
        score -= 2
        reasons.append("matches small/quick/single-step keywords")

    # 3. Verification & prompt length signals
    if verify_cmd:
        score += 1
        reasons.append(f"explicit verification command (`{verify_cmd}`)")
    if len(text) >= 400:
        score += 2
        reasons.append("long multi-part specification (>=400 chars)")
    elif len(text) >= 180:
        score += 1
        reasons.append("detailed specification (>=180 chars)")

    readonly = bool(READONLY_KEYWORDS_RE.search(text)) and not bool(MEDIUM_KEYWORDS_RE.search(text)) and not bool(LARGE_KEYWORDS_RE.search(text))

    if score >= 5:
        return TriageDecision(
            tier="large",
            strategy="brain-dag",
            score=score,
            readonly=readonly,
            reasons=reasons or ["high complexity score"],
            large_files_found=large_files,
        )
    if score >= 2:
        return TriageDecision(
            tier="medium",
            strategy="fast-3stage",
            score=score,
            readonly=readonly,
            reasons=reasons or ["moderate multi-step task"],
            large_files_found=large_files,
        )
    return TriageDecision(
        tier="small",
        strategy="direct",
        score=score,
        readonly=readonly,
        reasons=reasons or ["short single-step task (avoid fork overhead)"],
        large_files_found=large_files,
    )
