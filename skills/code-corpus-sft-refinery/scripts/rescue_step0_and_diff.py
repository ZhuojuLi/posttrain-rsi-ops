#!/usr/bin/env python3
"""Stage 7B · Step 0 (4-Way Dual-Fail Seed Filter) & Step 1 (Locked-Down Sandbox exec_diff + AST IDs).

Modes:
  --mode filter    : Host mode. Deterministic pre-filter + fast cross-family audit classifying dual-failed seeds into:
                     false_fail | label_buggy_or_conflict | missing_convention_underspecified | clean_rescue_seed.
  --mode exec-diff : Sandbox mode (run inside locked-down --network none --read-only container).
                     Executes label.py vs failed student/teacher codes, computes numeric abs/rel diffs,
                     detects constant physical/normalization scale ratios (-1, 2*pi, pi, 1/N, 10^k),
                     and extracts label_unique_identifiers via AST.
"""

from __future__ import annotations

import argparse
import ast
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import math
import os
from pathlib import Path
import queue
import re
import sys
import threading
import time
from typing import Any
import urllib.parse
import warnings

warnings.filterwarnings("ignore", category=SyntaxWarning)

NUM_RE = re.compile(r"(?<![A-Za-z0-9_])[+-]?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][+-]?\d+)?(?![A-Za-z0-9_])")
EXC_RE = re.compile(r"^([A-Za-z_][A-Za-z0-9_]*(?:Error|Exception|Warning))\s*:?\s*(.*)$", re.M)
LINE_RE = re.compile(r'File "[^"]+", line (\d+)')
BAD_NUM_RE = re.compile(r"(?<![A-Za-z0-9_])(?:nan|inf|-inf)(?![A-Za-z0-9_])", re.I)

COMMON_WORDS = {
    "self", "args", "kwargs", "main", "data", "result", "results", "value", "values", "index", "indices",
    "count", "counts", "step", "steps", "time", "times", "temp", "grid", "plot", "array", "shape", "dtype",
    "size", "length", "width", "height", "name", "names", "path", "file", "line", "lines", "text", "item",
    "items", "node", "nodes", "edge", "edges", "graph", "state", "states", "model", "score", "scores",
    "mean", "std", "var", "min", "max", "sum", "norm", "dist", "angle", "point", "points", "coord", "coords",
    "label", "labels", "output", "input", "params", "config", "matrix", "vector", "true", "false", "none",
}

KNOWN_RATIOS = [
    ("-1", -1.0), ("2", 2.0), ("0.5", 0.5), ("-2", -2.0), ("-0.5", -0.5),
    ("pi", math.pi), ("1/pi", 1.0 / math.pi), ("2*pi", 2.0 * math.pi), ("1/(2*pi)", 1.0 / (2.0 * math.pi)),
    ("4*pi", 4.0 * math.pi), ("sqrt(2)", math.sqrt(2.0)), ("1/sqrt(2)", 1.0 / math.sqrt(2.0)),
    ("10", 10.0), ("0.1", 0.1), ("100", 100.0), ("0.01", 0.01), ("1000", 1000.0), ("1e-3", 1e-3),
    ("1e6", 1e6), ("1e-6", 1e-6), ("180/pi", 180.0 / math.pi), ("pi/180", math.pi / 180.0),
]

STEP0_SYSTEM = """You are a strict scientific-computing benchmark quality auditor.
Both a strong Student model and a strong Teacher model failed this problem independently.
Given the Problem Description, Reference Solution (`label.py`), and failed attempts, classify into ONE exact bucket:
1. `label_buggy_or_conflict`: `label.py` itself has a scientific/math/coding bug, uses hard-coded/placeholder logic, or contradicts explicit requirements/examples in the Problem Description.
2. `missing_convention_underspecified`: The problem omits critical physical constants, sign/normalization conventions, or exact output specifications such that a competent solver cannot infer them without seeing `label.py`.
3. `false_fail`: Only a harness timeout, missing package, or regex/judge formatting glitch caused failure; the problem & label are fine.
4. `clean_rescue_seed`: The Problem Description is self-contained and unambiguous, `label.py` is scientifically sound and faithfully matches the spec, and both models genuinely reasoned or implemented incorrectly.

Return ONLY JSON:
{
  "bucket": "label_buggy_or_conflict | missing_convention_underspecified | false_fail | clean_rescue_seed",
  "domain": "physics_md | math_numerical | chem_materials | bio_med | cs_ml_graph | geo_astro | other",
  "brief_reason": "1-2 concise sentences citing concrete evidence."
}"""


def extract_unique_label_identifiers(label_code: str, problem_desc: str) -> list[str]:
    """Extract AST function/class/variable names unique to label.py (absent from problem_desc)."""
    ids: set[str] = set()
    try:
        tree = ast.parse(label_code or "")
    except SyntaxError:
        return []
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            ids.add(node.name)
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                for a in node.args.args + node.args.kwonlyargs:
                    ids.add(a.arg)
        elif isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
            ids.add(node.id)
    pdesc = problem_desc or ""
    uniq = sorted(
        x for x in ids
        if len(x) >= 6 and not x.startswith("__") and x.lower() not in COMMON_WORDS and x not in pdesc
    )
    return uniq[:80]


def detect_constant_ratio(cand_nums: list[float], ref_nums: list[float]) -> dict[str, Any] | None:
    """Detect constant multiplicative scale ratio between candidate and reference numeric outputs."""
    n = min(len(cand_nums), len(ref_nums))
    if n < 2:
        return None
    ratios = []
    for c, r in zip(cand_nums[:n], ref_nums[:n]):
        if not (math.isfinite(c) and math.isfinite(r)):
            continue
        if abs(r) > 1e-12 and abs(c) > 1e-12:
            ratios.append(c / r)
    if len(ratios) < 2:
        return None
    med = sorted(ratios)[len(ratios) // 2]
    if abs(med) < 1e-12 or abs(med - 1.0) < 1e-3:
        return None
    spread = max(abs(x - med) / max(abs(med), 1e-12) for x in ratios)
    if spread > 0.02:
        return None
    matched_name = None
    for name, val in KNOWN_RATIOS:
        if abs(med - val) / max(abs(val), 1e-12) < 0.02:
            matched_name = name
            break
    return {
        "n_pairs": len(ratios),
        "median_ratio": round(med, 6),
        "max_rel_spread": round(spread, 5),
        "known_constant": matched_name,
    }


def extract_numbers(text: str, limit: int = 40) -> list[float]:
    vals = []
    for m in NUM_RE.finditer(text or ""):
        try:
            vals.append(float(m.group(0)))
        except ValueError:
            continue
        if len(vals) >= limit:
            break
    return vals


def parse_exc_summary(stderr: str) -> dict[str, Any]:
    if not stderr:
        return {"exc_type": None, "exc_msg": "", "crash_line": None}
    m_exc = list(EXC_RE.finditer(stderr))
    m_ln = list(LINE_RE.finditer(stderr))
    return {
        "exc_type": m_exc[-1].group(1) if m_exc else None,
        "exc_msg": (m_exc[-1].group(2) or "")[:240] if m_exc else stderr.strip().splitlines()[-1][:240],
        "crash_line": int(m_ln[-1].group(1)) if m_ln else None,
    }


def run_filter_mode(args: argparse.Namespace) -> int:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from screen_toxic_multimodel import parse_json_obj
    from sweep_student_sse import open_http_connection, resolve_secret_from_env

    api_key = resolve_secret_from_env(args.env_file, args.api_key_env, "EMPTY")
    rows = [json.loads(l) for l in args.input_jsonl.read_text(encoding="utf-8").splitlines() if l.strip()]
    args.out_dir.mkdir(parents=True, exist_ok=True)

    det_dropped: list[dict[str, Any]] = []
    to_audit: list[dict[str, Any]] = []
    for r in rows:
        lbl = (r.get("label_code") or "").strip()
        if not lbl or r.get("fail_stage") == "problem_broken" or BAD_NUM_RE.search(r.get("label_stdout") or ""):
            det_dropped.append({
                "problem_id": r["problem_id"],
                "bucket": "label_buggy_or_conflict",
                "domain": "other",
                "source": "deterministic_prefilter",
                "brief_reason": "Missing/broken label or problem_broken/NaN label_stdout.",
            })
        else:
            to_audit.append(r)

    u = urllib.parse.urlparse(args.base_url.rstrip("/") + "/chat/completions")
    q: queue.Queue[dict[str, Any] | None] = queue.Queue()
    for r in to_audit:
        q.put(r)
    for _ in range(args.workers):
        q.put(None)

    audit_map: dict[str, dict[str, Any]] = {}
    lock = threading.Lock()
    t0 = time.monotonic()

    def worker() -> None:
        while True:
            r = q.get()
            if r is None:
                q.task_done()
                return
            pid = r["problem_id"]
            prompt = (
                f"## Problem Description\n{(r.get('problem_description') or '')[:10000]}\n\n"
                f"## Reference Solution (label.py)\n```python\n{(r.get('label_code') or '')[:10000]}\n```\n"
                f"## Reference Stdout\n```\n{(r.get('label_stdout') or '(empty)')[:2000]}\n```\n\n"
                f"## Failed Student Code\n```python\n{(r.get('student_code') or r.get('candidate_code') or '')[:5000]}\n```\n"
                f"## Failed Teacher Code\n```python\n{(r.get('teacher_code') or '')[:5000]}\n```\n"
            )
            payload: dict[str, Any] = {
                "model": args.model,
                "messages": [{"role": "system", "content": STEP0_SYSTEM}, {"role": "user", "content": prompt}],
                "max_tokens": 384,
                "temperature": 0.0,
                "thinking": {"type": "disabled"},
                "response_format": {"type": "json_object"},
            }
            parsed = None
            for att in range(5):
                try:
                    conn = open_http_connection(u, 90.0)
                    try:
                        conn.request(
                            "POST",
                            u.path,
                            body=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
                            headers={"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"},
                        )
                        resp = conn.getresponse()
                        raw = resp.read().decode("utf-8", "replace")
                    finally:
                        conn.close()
                    if resp.status == 200:
                        msg = ((json.loads(raw).get("choices") or [{}])[0]).get("message") or {}
                        parsed = parse_json_obj(msg.get("content") or "")
                        if parsed and parsed.get("bucket"):
                            break
                except Exception:
                    time.sleep(min(20.0, 2.0 * (att + 1)))
            with lock:
                audit_map[pid] = {
                    "problem_id": pid,
                    "source": args.model,
                    **(parsed or {"bucket": "label_buggy_or_conflict", "domain": "other", "brief_reason": "audit_failed"}),
                }
                if len(audit_map) % 25 == 0 or len(audit_map) == len(to_audit):
                    print(f"[step0-filter] {len(audit_map)}/{len(to_audit)} elapsed={time.monotonic()-t0:.1f}s", flush=True)
            q.task_done()

    ts = [threading.Thread(target=worker, daemon=True) for _ in range(args.workers)]
    for t in ts:
        t.start()
    for t in ts:
        t.join()

    all_audits = det_dropped + [audit_map[r["problem_id"]] for r in to_audit]
    counts = Counter(x["bucket"] for x in all_audits)
    clean_ids = {x["problem_id"]: x for x in all_audits if x["bucket"] == "clean_rescue_seed"}

    (args.out_dir / "step0_audit.json").write_text(
        json.dumps({"total": len(rows), "bucket_counts": dict(counts), "items": all_audits}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    with (args.out_dir / "clean_rescue_seeds.jsonl").open("w", encoding="utf-8") as f:
        for r in rows:
            if r["problem_id"] in clean_ids:
                f.write(json.dumps({**r, "domain": clean_ids[r["problem_id"]].get("domain", "other")}, ensure_ascii=False) + "\n")
    print(f"[step0-filter] DONE total={len(rows)} counts={dict(counts)} clean_exported={len(clean_ids)}", flush=True)
    return 0


def run_exec_diff_mode(args: argparse.Namespace) -> int:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from validate_code_corpus import run_python_sandboxed

    seeds = [json.loads(l) for l in args.seeds_jsonl.read_text(encoding="utf-8").splitlines() if l.strip()]
    t0 = time.monotonic()

    def eval_seed(s: dict[str, Any]) -> dict[str, Any]:
        pid = s["problem_id"]
        lbl_code = s.get("label_code") or ""
        stu_code = s.get("student_code") or s.get("candidate_code") or ""
        tea_code = s.get("teacher_code") or ""

        l_rc, l_out, l_err, l_to, _ = run_python_sandboxed(lbl_code.encode("utf-8"), sys.executable, args.timeout)
        ref_nums = extract_numbers(l_out)

        def probe(code: str) -> dict[str, Any]:
            if not code.strip():
                return {"exec_status": "no_code"}
            rc, out, err, to, _ = run_python_sandboxed(code.encode("utf-8"), sys.executable, args.timeout)
            c_nums = extract_numbers(out)
            ratio = detect_constant_ratio(c_nums, ref_nums) if rc == 0 and not to else None
            max_abs = max_rel = None
            n_cmp = min(len(c_nums), len(ref_nums))
            if n_cmp > 0:
                abs_d = [abs(c - r) for c, r in zip(c_nums[:n_cmp], ref_nums[:n_cmp])]
                rel_d = [abs(c - r) / max(abs(r), 1e-12) for c, r in zip(c_nums[:n_cmp], ref_nums[:n_cmp])]
                max_abs, max_rel = round(max(abs_d), 6), round(max(rel_d), 6)
            return {
                "exec_status": "timeout" if to else ("passed" if rc == 0 else "runtime_error"),
                "has_nan_inf": bool(BAD_NUM_RE.search(out or "")),
                "n_nums_compared": n_cmp,
                "max_abs_err": max_abs,
                "max_rel_err": max_rel,
                "constant_ratio": ratio,
                "exc": parse_exc_summary(err) if rc != 0 else None,
                "stdout_head": (out or "")[:1200],
            }

        return {
            "problem_id": pid,
            "label_passed": (l_rc == 0 and not l_to),
            "label_stdout": (l_out or "")[:3000],
            "label_stderr": (l_err or "")[-800:],
            "student_diff": probe(stu_code),
            "teacher_diff": probe(tea_code),
            "label_unique_identifiers": extract_unique_label_identifiers(lbl_code, s.get("problem_description") or ""),
        }

    results = []
    with ThreadPoolExecutor(max_workers=args.jobs) as ex:
        for fut in as_completed([ex.submit(eval_seed, s) for s in seeds]):
            results.append(fut.result())
    order = {s["problem_id"]: i for i, s in enumerate(seeds)}
    results.sort(key=lambda x: order[x["problem_id"]])
    args.out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with args.out_jsonl.open("w", encoding="utf-8") as f:
        for r in results:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    lp = sum(1 for r in results if r["label_passed"])
    cr = sum(1 for r in results if (r["student_diff"].get("constant_ratio") or r["teacher_diff"].get("constant_ratio")))
    print(f"[step1-exec_diff] done={len(results)} label_passed={lp}/{len(results)} constant_ratios={cr} elapsed={time.monotonic()-t0:.1f}s", flush=True)
    return 0


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode", required=True, choices=["filter", "exec-diff"])
    p.add_argument("--input-jsonl", type=Path, help="Dual-failed input JSONL (for --mode filter)")
    p.add_argument("--out-dir", type=Path, help="Output directory (for --mode filter)")
    p.add_argument("--seeds-jsonl", type=Path, help="Clean seeds JSONL (for --mode exec-diff)")
    p.add_argument("--out-jsonl", type=Path, help="Output exec_diff JSONL (for --mode exec-diff)")
    p.add_argument("--base-url", default=os.environ.get("LLM_BASE_URL") or "http://127.0.0.1:8000/v1")
    p.add_argument("--model", default=os.environ.get("JUDGE_MODEL") or "cross-family-judge")
    p.add_argument("--api-key-env", default="LLM_API_KEY")
    p.add_argument("--env-file", type=Path, default=None)
    p.add_argument("--workers", type=int, default=32)
    p.add_argument("--jobs", type=int, default=16)
    p.add_argument("--timeout", type=float, default=15.0)
    args = p.parse_args()
    if args.mode == "filter":
        if not (args.input_jsonl and args.out_dir):
            p.error("--mode filter requires --input-jsonl and --out-dir")
        return run_filter_mode(args)
    if not (args.seeds_jsonl and args.out_jsonl):
        p.error("--mode exec-diff requires --seeds-jsonl and --out-jsonl")
    return run_exec_diff_mode(args)


if __name__ == "__main__":
    sys.exit(main())
