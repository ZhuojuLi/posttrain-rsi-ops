#!/usr/bin/env python3
"""Stage 1: Isolated-sandbox Reference Label validation, preamble/leak cleaning, and usable problem extraction.

Run inside a locked-down offline scientific Python 3.12 container (--network none --read-only).
"""

from __future__ import annotations

import argparse
import ast
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
from pathlib import Path
import re
import resource
import selectors
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from typing import Any
import warnings

warnings.filterwarnings("ignore", category=SyntaxWarning)

HEADING = re.compile(r"^ {0,3}(#{1,6})[ \t]+(.+?)\s*#*\s*$")
SOLUTION_TITLE = re.compile(r"(?:section\s+\d+\s*:\s*)?solution(?:\s*\(python\))?", re.I)
FENCE = re.compile(r"^( {0,3})(`{3,}|~{3,})(.*)$")
PYTHON_TAGS = {"python", "python3", "py"}
PREAMBLE_ANCHOR_RE = re.compile(r"(?:^|\n)(#{1,4}\s*\[?\s*Problem Description\s*\]?)", re.I)
SYNTH_PREAMBLE_RE = re.compile(
    r"let'?s craft|provided snippet|given snippet|inspired by the .*snippet|here'?s a problem|here is a problem",
    re.I,
)
META_LEAK_RE = re.compile(
    r"(?:original code snippet|provided code snippet|inspiration snippet|"
    r"example output is wrong|given the discrepancy,\s*i will provide)",
    re.I,
)
MISSING_MOD_RE = re.compile(r"ModuleNotFoundError:\s*No module named ['\"]([^'\"]+)['\"]")
STDOUT_LIMIT = 12288
STDERR_LIMIT = 4096
THREAD_ENV = {
    "MPLBACKEND": "Agg",
    "OPENBLAS_NUM_THREADS": "1",
    "OMP_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
    "NUMEXPR_NUM_THREADS": "1",
    "PYTHONHASHSEED": "0",
    "PYTHONDONTWRITEBYTECODE": "1",
}


def strip_synthetic_preamble(text: str) -> tuple[str, bool]:
    """Strip generator chatter before `## Problem Description` if present."""
    if not text:
        return "", False
    m = PREAMBLE_ANCHOR_RE.search(text)
    if m and m.start() > 0 and SYNTH_PREAMBLE_RE.search(text[: m.start()]):
        return text[m.start() :].lstrip("\n"), True
    return text, False


def extract_label(response: str) -> tuple[str | None, str]:
    solution_seen = False
    solution_level = None
    fallback_count = 0
    fallback = None
    fence = None
    block: list[str] = []
    for raw_line in response.splitlines(keepends=True):
        line = raw_line.rstrip("\r\n")
        if fence:
            marker, indent, is_python = fence
            trimmed = line.lstrip(" ")
            closing = trimmed.rstrip(" \t")
            if len(line) - len(trimmed) <= 3 and closing.startswith(marker) and not closing.strip(marker[0]):
                if is_python:
                    code = "".join(block)
                    if solution_level is not None:
                        return code, "solution_heading"
                    fallback_count += 1
                    if fallback_count == 1:
                        fallback = code
                fence = None
            elif is_python:
                leading = len(raw_line) - len(raw_line.lstrip(" "))
                block.append(raw_line[min(indent, leading) :])
            continue
        opening = FENCE.fullmatch(line)
        if opening:
            indent, marker, info = opening.groups()
            if marker[0] == "`" and "`" in info:
                continue
            words = info.lower().split()
            fence = marker, len(indent), bool(words and words[0] in PYTHON_TAGS)
            block = []
            continue
        heading = HEADING.fullmatch(line)
        if heading:
            level = len(heading[1])
            title = heading[2]
            if solution_level is not None and level <= solution_level:
                solution_level = None
        else:
            title = line.strip()
            if not title.startswith(("[", "**", "__")):
                continue
            level = 1
        if SOLUTION_TITLE.fullmatch(title.strip("[]*_: \t")):
            solution_level = level
            solution_seen = True
    if fence and fence[2] and (solution_level is not None or not solution_seen):
        return None, "unclosed_python_fence"
    if not solution_seen:
        if fallback_count == 1:
            return fallback, "only_python_block"
        if fallback_count > 1:
            return None, "ambiguous_python_blocks"
    return None, "missing_python_block"


def extract_problem_description(response: str, do_strip_preamble: bool = True) -> tuple[str | None, str, bool]:
    lines = response.splitlines(keepends=True)
    fence_marker: str | None = None
    sol_idx: int | None = None
    for idx, raw_line in enumerate(lines):
        line = raw_line.rstrip("\r\n")
        if fence_marker is not None:
            trimmed = line.lstrip(" ")
            closing = trimmed.rstrip(" \t")
            if len(line) - len(trimmed) <= 3 and closing.startswith(fence_marker) and not closing.strip(fence_marker[0]):
                fence_marker = None
            continue
        m = FENCE.fullmatch(line)
        if m:
            if m.group(2)[0] == "`" and "`" in m.group(3):
                continue
            fence_marker = m.group(2)
            continue
        h = HEADING.fullmatch(line)
        title = h[2] if h else (line.strip() if line.strip().startswith(("[", "**", "__")) else "")
        if title and SOLUTION_TITLE.fullmatch(title.strip("[]*_: \t")):
            sol_idx = idx
            break
    if sol_idx is None:
        return None, "missing_solution_heading", False
    pdesc = "".join(lines[:sol_idx]).strip()
    stripped = False
    if do_strip_preamble:
        pdesc, stripped = strip_synthetic_preamble(pdesc)
    if META_LEAK_RE.search(pdesc):
        return None, "problem_meta_leak", stripped
    # Reject huge code blocks leaked into problem description (>40 lines of fenced python)
    for m_blk in re.finditer(r"```(?:python|py)?\n(.*?)```", pdesc, re.S | re.I):
        if len(m_blk.group(1).splitlines()) > 40:
            return None, "problem_long_code_leak", stripped
    if len(pdesc) < 80:
        return None, "problem_too_short", stripped
    return pdesc, "clean", stripped


def analyze_ast(code: str) -> dict[str, Any]:
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return {}
    imports: set[str] = set()
    top_funcs, top_classes = [], []
    has_assert = False
    for node in ast.walk(tree):
        if isinstance(node, ast.Assert):
            has_assert = True
        elif isinstance(node, ast.Import):
            for a in node.names:
                imports.add(a.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom) and node.module:
            imports.add(node.module.split(".")[0])
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            top_funcs.append({"name": node.name, "args": [a.arg for a in node.args.args]})
        elif isinstance(node, ast.ClassDef):
            top_classes.append({"name": node.name})
    return {
        "imports": sorted(imports),
        "top_functions": top_funcs,
        "top_classes": top_classes,
        "has_assert": has_assert,
    }


def _set_child_limits() -> None:
    os.setsid()
    mem_bytes = 3 * 1024 * 1024 * 1024
    try:
        resource.setrlimit(resource.RLIMIT_AS, (mem_bytes, mem_bytes))
    except (ValueError, OSError):
        pass


def run_python_sandboxed(
    source_bytes: bytes,
    python_exe: str,
    timeout: float,
) -> tuple[int | None, str, str, bool, list[dict[str, Any]]]:
    workdir = tempfile.mkdtemp(prefix="refinery-val-")
    try:
        code_path = os.path.join(workdir, "solution.py")
        with open(code_path, "wb") as f:
            f.write(source_bytes)
        env = {"PATH": os.environ.get("PATH", "/usr/local/bin:/usr/bin:/bin"), "HOME": workdir, "TMPDIR": workdir, **THREAD_ENV}
        deadline = time.monotonic() + timeout
        out_buf, err_buf = bytearray(), bytearray()
        proc = subprocess.Popen(
            [python_exe, "-I", code_path],
            cwd=workdir, env=env, stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, preexec_fn=_set_child_limits,
        )
        sel = selectors.DefaultSelector()
        assert proc.stdout is not None and proc.stderr is not None
        sel.register(proc.stdout, selectors.EVENT_READ, data="out")
        sel.register(proc.stderr, selectors.EVENT_READ, data="err")
        timed_out = False
        try:
            while sel.get_map():
                rem = deadline - time.monotonic()
                if rem <= 0:
                    timed_out = True
                    break
                events = sel.select(rem)
                if not events:
                    timed_out = True
                    break
                for key, _ in events:
                    chunk = os.read(key.fd, 4096)
                    if not chunk:
                        sel.unregister(key.fileobj)
                        continue
                    buf = out_buf if key.data == "out" else err_buf
                    lim = STDOUT_LIMIT if key.data == "out" else STDERR_LIMIT
                    buf.extend(chunk)
                    if len(buf) > lim:
                        del buf[:-lim]
            if timed_out:
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                proc.wait(timeout=2)
                rc = None
            else:
                rc = proc.wait(timeout=max(0.1, deadline - time.monotonic()))
        finally:
            sel.close()
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        gen_files = [{"name": fn} for _, _, files in os.walk(workdir) for fn in sorted(files) if fn != "solution.py"]
        return rc, out_buf.decode("utf-8", "replace"), err_buf.decode("utf-8", "replace"), timed_out, gen_files
    finally:
        shutil.rmtree(workdir, ignore_errors=True)


def validate_one(row_idx: int, raw_row: dict[str, Any], text_field: str, id_prefix: str, timeout: float, do_strip_preamble: bool) -> dict[str, Any]:
    pid = str(raw_row.get("problem_id") or raw_row.get("id") or f"{id_prefix}_L{row_idx}")
    text = str(raw_row.get(text_field) or raw_row.get("response") or raw_row.get("text") or "")
    code, code_src = extract_label(text)
    base: dict[str, Any] = {"problem_id": pid, "line_number": row_idx, "label_extraction": code_src}
    if not code:
        return {**base, "status": "extraction_error", "usable": False}
    src_bytes = code.encode("utf-8")
    try:
        compile(src_bytes, "label.py", "exec")
    except SyntaxError as e:
        return {**base, "status": "compile_error", "usable": False, "stderr": f"{type(e).__name__}: {e}"}
    t0 = time.monotonic()
    rc, stdout, stderr, timed_out, _ = run_python_sandboxed(src_bytes, sys.executable, timeout)
    dur = round(time.monotonic() - t0, 3)
    if timed_out:
        return {**base, "status": "timeout", "usable": False, "duration_sec": dur, "stderr": stderr[:1500]}
    if rc != 0:
        m = MISSING_MOD_RE.search(stderr or "")
        st = "missing_dependency" if m else "runtime_error"
        return {**base, "status": st, "usable": False, "duration_sec": dur, "missing_module": m.group(1) if m else None, "stderr": stderr[:2000]}
    pdesc, p_status, stripped = extract_problem_description(text, do_strip_preamble=do_strip_preamble)
    return {
        **base,
        "status": "passed",
        "problem_split_status": p_status,
        "preamble_stripped": stripped,
        "usable": p_status == "clean",
        "duration_sec": dur,
        "problem_description": pdesc,
        "label_code": code,
        "label_stdout": stdout[:6000],
        "label_stderr": stderr[:2000],
        "ast_info": analyze_ast(code),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="Raw corpus JSONL")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--text-field", default="response", help="JSON field containing combined problem+solution markdown")
    parser.add_argument("--id-prefix", default="corpus")
    parser.add_argument("--jobs", type=int, default=24)
    parser.add_argument("--timeout", type=float, default=15.0)
    parser.add_argument("--strip-preamble", action="store_true", help="Strip synthetic preambles before ## Problem Description")
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()

    rows: list[tuple[int, dict[str, Any]]] = []
    with args.input.open("r", encoding="utf-8") as f:
        for i, ln in enumerate(f, 1):
            if not ln.strip():
                continue
            rows.append((i, json.loads(ln)))
            if args.limit and len(rows) >= args.limit:
                break

    args.out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()
    st_cnt, ps_cnt, mod_cnt = Counter(), Counter(), Counter()
    usable_rows, all_rows = [], []

    with ThreadPoolExecutor(max_workers=args.jobs) as ex:
        futs = [ex.submit(validate_one, i, r, args.text_field, args.id_prefix, args.timeout, args.strip_preamble) for i, r in rows]
        done = 0
        for fut in as_completed(futs):
            res = fut.result()
            all_rows.append(res)
            st_cnt[res["status"]] += 1
            if res["status"] == "passed":
                ps_cnt[res["problem_split_status"]] += 1
            if res.get("missing_module"):
                mod_cnt[res["missing_module"]] += 1
            if res.get("usable"):
                usable_rows.append(res)
            done += 1
            if done % 500 == 0 or done == len(rows):
                print(f"[validate] {done}/{len(rows)} usable={len(usable_rows)} elapsed={time.monotonic()-t0:.1f}s", flush=True)

    all_rows.sort(key=lambda x: x["line_number"])
    usable_rows.sort(key=lambda x: x["line_number"])
    with (args.out_dir / "label_validation_all.jsonl").open("w", encoding="utf-8") as f:
        for r in all_rows:
            f.write(json.dumps({k: v for k, v in r.items() if k not in ("problem_description", "label_code")}, ensure_ascii=False) + "\n")
    with (args.out_dir / "usable_problems.jsonl").open("w", encoding="utf-8") as f:
        for r in usable_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    summary = {
        "total_raw_rows": len(all_rows),
        "label_execution_statuses": dict(st_cnt),
        "problem_split_among_passed": dict(ps_cnt),
        "final_usable_problems": len(usable_rows),
        "preambles_stripped": sum(1 for r in usable_rows if r.get("preamble_stripped")),
        "top_missing_modules": mod_cnt.most_common(15),
        "elapsed_sec": round(time.monotonic() - t0, 2),
    }
    (args.out_dir / "validation_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[validate] DONE: {json.dumps(summary, ensure_ascii=False)}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
