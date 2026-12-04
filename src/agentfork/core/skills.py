"""Skill discovery, frontmatter parsing, and bounded context injection."""

from __future__ import annotations

import os
from dataclasses import asdict, dataclass
from typing import Any


@dataclass
class SkillInfo:
    name: str
    description: str
    path: str
    root: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class ContextAttachment:
    label: str
    path: str
    content: str
    truncated: bool = False


def parse_skill_frontmatter(text: str) -> tuple[dict[str, str], str]:
    """Minimal dependency-free parser for SKILL.md YAML frontmatter."""
    lines = text.splitlines()
    if not lines or lines[0].strip() != "---":
        return {}, text.strip()

    end_idx = -1
    for i in range(1, len(lines)):
        if lines[i].strip() == "---":
            end_idx = i
            break
    if end_idx == -1:
        return {}, text.strip()

    meta: dict[str, str] = {}
    cur_key = ""
    buf: list[str] = []

    def _flush() -> None:
        nonlocal cur_key, buf
        if cur_key:
            meta[cur_key] = " ".join(part.strip() for part in buf if part.strip()).strip()
        cur_key = ""
        buf = []

    for raw in lines[1:end_idx]:
        if not raw.strip() or raw.lstrip().startswith("#"):
            continue
        if not raw.startswith((" ", "\t")) and ":" in raw:
            _flush()
            k, v = raw.split(":", 1)
            cur_key = k.strip().lower()
            val = v.strip()
            if val in (">", ">-", "|", "|-"):
                buf = []
            else:
                if len(val) >= 2 and val[0] == val[-1] and val[0] in ("'", '"'):
                    val = val[1:-1]
                buf = [val]
        elif cur_key:
            buf.append(raw.strip())
    _flush()

    body = "\n".join(lines[end_idx + 1 :]).strip()
    return meta, body


def _expand_dirs(dirs: list[str] | tuple[str, ...], work_dir: str = ".") -> list[str]:
    out: list[str] = []
    seen: set[str] = set()
    candidates = list(dirs)
    local_skills = os.path.join(os.path.abspath(work_dir), "skills")
    if local_skills not in candidates:
        candidates.append(local_skills)
    for d in candidates:
        if not d:
            continue
        exp = os.path.abspath(os.path.expanduser(d))
        if exp not in seen and os.path.isdir(exp):
            seen.add(exp)
            out.append(exp)
    return out


def discover_skills(
    skills_dirs: list[str] | tuple[str, ...],
    *,
    work_dir: str = ".",
) -> list[SkillInfo]:
    """Discover all `<dir>/<name>/SKILL.md` skills across search directories."""
    found: list[SkillInfo] = []
    seen_names: set[str] = set()
    for base in _expand_dirs(skills_dirs, work_dir=work_dir):
        try:
            entries = sorted(os.listdir(base))
        except OSError:
            continue
        for entry in entries:
            skill_md = os.path.join(base, entry, "SKILL.md")
            if not os.path.isfile(skill_md):
                continue
            try:
                raw = open(skill_md, "r", encoding="utf-8", errors="ignore").read()
            except OSError:
                continue
            meta, body = parse_skill_frontmatter(raw)
            name = meta.get("name") or entry
            if name in seen_names:
                continue
            seen_names.add(name)
            desc = meta.get("description") or ""
            if not desc:
                for ln in body.splitlines():
                    stripped = ln.strip().lstrip("#").strip()
                    if stripped:
                        desc = stripped[:160]
                        break
            found.append(SkillInfo(name=name, description=desc, path=skill_md, root=base))
    return found


def _read_bounded(path: str, max_chars: int) -> tuple[str, bool]:
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        text = f.read(max_chars + 1)
    if len(text) > max_chars:
        return text[:max_chars].rstrip() + "\n... [truncated; read full file if needed]", True
    return text.strip(), False


def resolve_skills(
    skill_specs: list[str],
    *,
    skills_dirs: list[str] | tuple[str, ...],
    work_dir: str = ".",
    max_chars: int = 6000,
) -> list[ContextAttachment]:
    """Resolve requested skill names or file/directory paths into bounded prompt attachments."""
    if not skill_specs:
        return []
    discovered = {s.name: s for s in discover_skills(skills_dirs, work_dir=work_dir)}
    by_dir = {os.path.basename(os.path.dirname(s.path)): s for s in discovered.values()}
    attachments: list[ContextAttachment] = []
    seen_paths: set[str] = set()

    for raw in skill_specs:
        spec = raw.strip()
        if not spec:
            continue
        resolved_path = ""
        label = spec
        # 1. Explicit file or directory path
        cand = os.path.expanduser(spec)
        if not os.path.isabs(cand):
            rel_cand = os.path.join(work_dir, cand)
            if os.path.exists(rel_cand):
                cand = rel_cand
        if os.path.isfile(cand):
            resolved_path = os.path.abspath(cand)
            label = os.path.basename(os.path.dirname(resolved_path)) if os.path.basename(resolved_path) == "SKILL.md" else os.path.basename(resolved_path)
        elif os.path.isdir(cand) and os.path.isfile(os.path.join(cand, "SKILL.md")):
            resolved_path = os.path.abspath(os.path.join(cand, "SKILL.md"))
            label = os.path.basename(os.path.dirname(resolved_path))
        elif spec in discovered:
            resolved_path = discovered[spec].path
            label = discovered[spec].name
        elif spec in by_dir:
            resolved_path = by_dir[spec].path
            label = by_dir[spec].name
        else:
            searched = ", ".join(_expand_dirs(skills_dirs, work_dir=work_dir)) or "(none)"
            raise FileNotFoundError(f"Skill {spec!r} not found. Searched directories: {searched}")

        if resolved_path in seen_paths:
            continue
        seen_paths.add(resolved_path)
        content, truncated = _read_bounded(resolved_path, max_chars=max_chars)
        attachments.append(ContextAttachment(label=label, path=resolved_path, content=content, truncated=truncated))

    return attachments


def resolve_context_files(
    context_files: list[str],
    *,
    work_dir: str = ".",
    shared_dir: str = "",
    project: str = "",
    max_chars: int = 6000,
) -> list[ContextAttachment]:
    """Resolve explicit context files plus optional `<shared_dir>/<project>/decisions.md`."""
    attachments: list[ContextAttachment] = []
    seen_paths: set[str] = set()

    # 1. Optional project decision ledger (injected automatically when present)
    if project and shared_dir:
        exp_shared = os.path.abspath(os.path.expanduser(shared_dir))
        dec_path = os.path.join(exp_shared, project, "decisions.md")
        if os.path.isfile(dec_path):
            seen_paths.add(dec_path)
            content, truncated = _read_bounded(dec_path, max_chars=max_chars)
            attachments.append(
                ContextAttachment(
                    label=f"project:{project}/decisions.md",
                    path=dec_path,
                    content=content,
                    truncated=truncated,
                )
            )

    # 2. Explicit context files (strict: raise if missing to catch typos early)
    for raw in context_files:
        spec = raw.strip()
        if not spec:
            continue
        cand = os.path.expanduser(spec)
        if not os.path.isabs(cand):
            cand = os.path.join(work_dir, cand)
        full = os.path.abspath(cand)
        if not os.path.isfile(full):
            raise FileNotFoundError(f"Context file not found: {spec!r} (resolved: {full})")
        if full in seen_paths:
            continue
        seen_paths.add(full)
        content, truncated = _read_bounded(full, max_chars=max_chars)
        attachments.append(
            ContextAttachment(
                label=os.path.basename(full),
                path=full,
                content=content,
                truncated=truncated,
            )
        )

    return attachments
