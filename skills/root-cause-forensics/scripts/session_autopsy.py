#!/usr/bin/env python3
"""Runtime I/O autopsy for tool-using agent runs (session.json + run.log).

Combines prompt/tool payload length inspection, silent truncation detection,
and turn-by-turn activity budgeting in a single fast command.

Usage:
  python3 session_autopsy.py --dir <workspace_or_run_dir>
  python3 session_autopsy.py --session path/to/session.json --log path/to/run.log
  python3 session_autopsy.py --session path/to/session.json --dump-system /tmp/sys.txt
"""
from __future__ import annotations

import argparse
import collections
import glob
import json
import os
import re
import sys
from pathlib import Path
from typing import Any


TRUNCATION_PATTERNS = (
    re.compile(r"\[truncated", re.I),
    re.compile(r"chars?\s+omitted", re.I),
    re.compile(r"output\s+truncated", re.I),
    re.compile(r"\.\.\.\s*\(\d+\s*(more|chars|bytes|lines)", re.I),
)

SUSPICIOUS_CAPS = (8000, 9000, 10000, 12000, 16000, 20000, 32000)


def _extract_text(content: Any) -> str:
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, dict):
                parts.append(str(item.get("text") or item.get("content") or ""))
            else:
                parts.append(str(item))
        return " ".join(parts)
    return str(content or "")


def _near_cap(length: int) -> int | None:
    for cap in SUSPICIOUS_CAPS:
        if cap - 80 <= length <= cap + 180:
            return cap
    return None


def inspect_session(session_path: Path, dump_system: Path | None, max_events: int) -> None:
    data = json.loads(session_path.read_text(encoding="utf-8", errors="replace"))
    msgs = data.get("messages") or []
    print(f"=== SESSION AUTOPSY: {session_path} ===")
    meta_keys = [k for k in ("loaded_skills", "render_rounds", "model", "status") if k in data]
    for k in meta_keys:
        print(f"  {k}: {data.get(k)}")
    if "reviews" in data:
        print(f"  reviews: {len(data.get('reviews') or [])}")
    if "generation" in data:
        print(f"  generation: {json.dumps(data['generation'], ensure_ascii=False)[:400]}")

    role_chars: dict[str, int] = collections.Counter()
    role_counts: dict[str, int] = collections.Counter()
    tool_call_map: dict[str, tuple[str, str]] = {}
    trunc_suspects: list[str] = []
    skill_reads: list[str] = []
    timeline: list[str] = []

    system_chunks: list[str] = []

    for idx, msg in enumerate(msgs):
        role = str(msg.get("role") or "unknown")
        txt = _extract_text(msg.get("content"))
        role_chars[role] += len(txt)
        role_counts[role] += 1

        if role == "system":
            system_chunks.append(txt)
            timeline.append(f"#{idx:02d} system len={len(txt)}")
        elif role == "user" and idx < 4:
            timeline.append(f"#{idx:02d} user len={len(txt)} :: {txt[:140]!r}")
        elif role == "assistant":
            tcs = msg.get("tool_calls") or []
            called = []
            for tc in tcs:
                tc_id = str(tc.get("id") or "")
                fn = tc.get("function") or {}
                name = str(fn.get("name") or tc.get("name") or "?")
                raw_args = fn.get("arguments") or tc.get("arguments") or ""
                try:
                    aj = json.loads(raw_args) if isinstance(raw_args, str) else (raw_args or {})
                except Exception:
                    aj = {}
                key = ""
                if isinstance(aj, dict):
                    key = str(
                        aj.get("path")
                        or aj.get("name")
                        or aj.get("skill")
                        or aj.get("command", "")[:80]
                        or aj.get("query", "")[:80]
                        or ""
                    )
                if tc_id:
                    tool_call_map[tc_id] = (name, key)
                called.append(f"{name}({key[:60]}|{len(str(raw_args))})")
            timeline.append(f"#{idx:02d} A text={len(txt)} :: {'; '.join(called)}")
        elif role == "tool":
            tc_id = str(msg.get("tool_call_id") or "")
            tname, tkey = tool_call_map.get(tc_id, (str(msg.get("name") or "tool"), ""))
            cap = _near_cap(len(txt))
            matched_pat = any(p.search(txt) for p in TRUNCATION_PATTERNS)
            if cap is not None or matched_pat:
                reason = f"near_cap={cap}" if cap else "marker"
                if cap and matched_pat:
                    reason = f"near_cap={cap}+marker"
                trunc_suspects.append(
                    f"  [!] msg#{idx} {tname}({tkey[:50]}) len={len(txt)} ({reason}) tail={txt[-100:]!r}"
                )
            if "skill" in tname.lower() or tkey.endswith(".md"):
                skill_reads.append(f"  msg#{idx:02d} {tname}({tkey}) -> len={len(txt)}")
            timeline.append(f"    tool[{tname}] len={len(txt)} :: {txt[:140]!r}")

    print("\n--- Payload Summary by Role ---")
    for r, cnt in sorted(role_counts.items()):
        print(f"  {r:10s}: count={cnt:3d}  total_chars={role_chars[r]:8d}")

    if skill_reads:
        print("\n--- Skill / Markdown Tool Returns ---")
        for line in skill_reads:
            print(line)

    print("\n--- Silent Truncation Suspects ---")
    if trunc_suspects:
        for s in trunc_suspects:
            print(s)
    else:
        print("  None detected.")

    print(f"\n--- Message Timeline (first {max_events} of {len(timeline)}) ---")
    for line in timeline[:max_events]:
        print(" ", line)
    if len(timeline) > max_events:
        print(f"  ... ({len(timeline) - max_events} more messages; pass --max-events to expand)")

    if dump_system and system_chunks:
        dump_system.write_text("\n\n---\n\n".join(system_chunks), encoding="utf-8")
        print(f"\n[saved system prompt ({sum(len(c) for c in system_chunks)} chars) -> {dump_system}]")


def _categorize_turn(tools: list[str]) -> str:
    st = set(tools)
    if not st:
        return "no-tool"
    if st <= {"read_skill", "read_file", "list_files"}:
        return "setup/read"
    if "deliver" in st or "finish" in st:
        return "deliver"
    if "record_review" in st:
        return "review ceremony"
    if "view_image" in st:
        return "visual QA"
    if st & {"render_pptd", "check_pptd", "render_project"}:
        return "check/render"
    if st & {"write_file", "edit_file", "patch_pptd", "add_component"}:
        return "authoring"
    if "init_deck" in st:
        return "init_deck"
    if "update_notes" in st:
        return "framing notes"
    if st & {"web_search", "fetch_url", "generate_image"}:
        return "research/assets"
    if "shell" in st or "run_command" in st:
        return "shell"
    return "other:" + ",".join(sorted(st))


def inspect_log(log_path: Path) -> None:
    lines = log_path.read_text(encoding="utf-8", errors="replace").splitlines()
    turns: list[list[str]] = []
    cur: list[str] | None = None
    warn_counter: collections.Counter[str] = collections.Counter()

    for line in lines:
        if re.match(r"\[model\]\s+turn\s+(\d+)/", line):
            cur = []
            turns.append(cur)
            continue
        m_tool = re.match(r"\[tool\]\s+(\w+)", line)
        if m_tool and cur is not None:
            cur.append(m_tool.group(1))
        for code in re.findall(r"\b([a-z]+_[a-z0-9_]{3,})\b", line):
            if any(
                k in code
                for k in ("overflow", "underfill", "overlap", "contrast", "crop", "small_text", "card_grid", "error")
            ):
                warn_counter[code] += 1

    print(f"\n=== LOG TURN BUDGET: {log_path} ===")
    if not turns:
        print("  No `[model] turn N/` markers found in log.")
        return

    counts: collections.Counter[str] = collections.Counter()
    seq: list[str] = []
    for i, ts in enumerate(turns, 1):
        cat = _categorize_turn(ts)
        counts[cat] += 1
        seq.append(f"{i}:{cat}")

    total = len(turns)
    print(f"  total_turns: {total}")
    for cat, cnt in counts.most_common():
        print(f"  {cat:18s}: {cnt:3d} ({cnt * 100.0 / total:4.1f}%)")
    print("  sequence:", " | ".join(seq))

    if warn_counter:
        print("\n--- Top Warning/Error Tokens in Log ---")
        for code, cnt in warn_counter.most_common(12):
            print(f"  {code:28s}: {cnt}")


def discover_files(base_dir: Path) -> tuple[Path | None, Path | None]:
    sess = None
    for pat in ("session.json", "**/session.json"):
        matches = sorted(base_dir.glob(pat))
        if matches:
            sess = matches[0]
            break
    log = None
    for pat in ("run.log", "**/run.log", "*.log"):
        matches = sorted(base_dir.glob(pat))
        if matches:
            log = matches[0]
            break
    return sess, log


def main() -> int:
    ap = argparse.ArgumentParser(description="Autopsy agent session.json and run.log in one pass.")
    ap.add_argument("--dir", type=Path, help="Run/workspace directory to auto-discover session.json and run.log")
    ap.add_argument("--session", type=Path, help="Explicit path to session.json")
    ap.add_argument("--log", type=Path, help="Explicit path to run.log")
    ap.add_argument("--dump-system", type=Path, help="Optional output path to dump full system prompt text")
    ap.add_argument("--max-events", type=int, default=40, help="Max timeline entries to print (default: 40)")
    args = ap.parse_args()

    sess_path = args.session
    log_path = args.log
    if args.dir:
        d_sess, d_log = discover_files(args.dir)
        sess_path = sess_path or d_sess
        log_path = log_path or d_log

    if not sess_path and not log_path:
        ap.error("Provide --dir, --session, or --log (no session.json/run.log discovered).")

    if sess_path and sess_path.exists():
        inspect_session(sess_path, args.dump_system, args.max_events)
    elif sess_path:
        print(f"[warn] session file not found: {sess_path}", file=sys.stderr)

    if log_path and log_path.exists():
        inspect_log(log_path)
    elif log_path:
        print(f"[warn] log file not found: {log_path}", file=sys.stderr)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
