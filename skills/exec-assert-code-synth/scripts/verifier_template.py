#!/usr/bin/env python3
"""Unified SFT/RLVR Executable-Assert Verifier Template (CLI + Python API, zero external deps).

Designed to sit alongside `dataset_sft_*.jsonl` and `verifiers.jsonl` (1-to-1 aligned via `uuid`, `id`, and `row_idx`):
  - `verify_mode == "executable_assert"`: Loads candidate code in module namespace (`__name__='candidate_solution'`)
    so optional `__main__` demos never false-fail official `test_suite` asserts, preserving `err[-800:]` traceback tails.
  - `verify_mode == "sandbox_exec_only"`: Legacy fallback verifying syntax, clean execution (rc==0, no timeout),
    zero NaN/Inf stdout, and explicitly requested function/class signatures.

Python API:
    from verifier import load_verifiers, verify_one
    verifiers = load_verifiers()               # indexed by uuid (and id via load_verifiers(key="id"))
    res = verify_one(model_output_text, verifiers[item_uuid])
"""

from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import time
from typing import Any

HERE = Path(__file__).resolve().parent
DEFAULT_VERIFIERS = HERE / "verifiers.jsonl"

BAD_NUM_RE = re.compile(r"(?<![A-Za-z0-9_])(?:nan|inf|-inf)(?![A-Za-z0-9_])", re.I)
FENCE_PY_RE = re.compile(r"```(?:python|py)\s*\n(.*?)```", re.S | re.I)
FENCE_ANY_RE = re.compile(r"```[a-zA-Z0-9_-]*\s*\n(.*?)```", re.S)


def _find_default_dataset() -> Path:
    cands = sorted(HERE.glob("dataset_sft_*.jsonl"))
    return cands[-1] if cands else (HERE / "dataset_sft.jsonl")


def extract_python_code(text: str) -> str:
    s = (text or "").strip()
    if not s:
        return ""
    py_blocks = FENCE_PY_RE.findall(s)
    if py_blocks:
        return py_blocks[-1].strip()
    any_blocks = FENCE_ANY_RE.findall(s)
    if any_blocks:
        return any_blocks[-1].strip()
    if any(kw in s for kw in ("def ", "import ", "class ")):
        return s
    return ""


def _run_isolated(code_bytes: bytes, python_bin: str, timeout: float) -> tuple[int, str, str, bool]:
    with tempfile.TemporaryDirectory(prefix="code_ver_") as td:
        script_path = Path(td) / "run_verify.py"
        script_path.write_bytes(code_bytes)
        env = os.environ.copy()
        env["MPLBACKEND"] = "Agg"
        env.setdefault("MPLCONFIGDIR", td)
        env["OMP_NUM_THREADS"] = "1"
        env["OPENBLAS_NUM_THREADS"] = "1"
        env["MKL_NUM_THREADS"] = "1"
        try:
            proc = subprocess.run(
                [python_bin, str(script_path)],
                cwd=td,
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                timeout=timeout,
            )
            return proc.returncode, proc.stdout.decode("utf-8", "replace"), proc.stderr.decode("utf-8", "replace"), False
        except subprocess.TimeoutExpired as exc:
            out = (exc.stdout or b"").decode("utf-8", "replace") if isinstance(exc.stdout, bytes) else (exc.stdout or "")
            err = (exc.stderr or b"").decode("utf-8", "replace") if isinstance(exc.stderr, bytes) else (exc.stderr or "")
            return -1, out, err, True


def load_verifiers(path: Path | str | None = None, key: str = "uuid") -> dict[str, dict[str, Any]]:
    """Load `verifiers.jsonl` indexed by `uuid` (default) or `id`."""
    p = Path(path) if path else DEFAULT_VERIFIERS
    out: dict[str, dict[str, Any]] = {}
    with p.open("r", encoding="utf-8") as f:
        for ln in f:
            if ln.strip():
                o = json.loads(ln)
                kval = o.get(key) or o.get("id")
                if kval is not None:
                    out[str(kval)] = o
    return out


def verify_one(prediction: str, verifier_record: dict[str, Any], timeout: float = 12.0, python_bin: str | None = None) -> dict[str, Any]:
    py = python_bin or sys.executable
    v = verifier_record
    vmode = v.get("verify_mode", "executable_assert" if v.get("test_suite") else "sandbox_exec_only")
    base = {
        "uuid": v.get("uuid"),
        "id": str(v.get("id") or ""),
        "row_idx": v.get("row_idx"),
        "verify_mode": vmode,
        "bucket": v.get("bucket"),
        "assert_count": v.get("assert_count", 0),
    }

    code = extract_python_code(prediction)
    if not code:
        return {**base, "passed": False, "score": 0.0, "status": "no_code", "duration_sec": 0.0, "stderr": "no_code"}
    try:
        compile(code, "candidate_solution.py", "exec")
    except SyntaxError as e:
        return {**base, "passed": False, "score": 0.0, "status": "syntax_error", "duration_sec": 0.0, "stderr": str(e)}

    t0 = time.monotonic()
    if vmode == "executable_assert" and v.get("test_suite"):
        test_suite = str(v["test_suite"])
        driver = (
            "__ns = {'__name__': 'candidate_solution'}\n"
            f"exec(compile({code!r}, 'candidate_solution.py', 'exec'), __ns)\n"
            f"exec(compile({test_suite!r}, 'test_suite.py', 'exec'), __ns)\n"
        ).encode("utf-8")
        rc, out, err, to = _run_isolated(driver, py, timeout)
        dt = round(time.monotonic() - t0, 3)
        has_nan = bool(BAD_NUM_RE.search(out or ""))
        ok = (not to) and (rc == 0) and (not has_nan)
        status = "timeout" if to else ("nan_inf_stdout" if (rc == 0 and has_nan) else ("passed" if rc == 0 else "failed"))
        return {**base, "passed": ok, "score": 1.0 if ok else 0.0, "status": status, "duration_sec": dt, "stderr": err[-800:]}

    pdesc = str(v.get("problem_description") or "")
    explicit_syms = [s for s in (v.get("required_symbols") or []) if s and re.search(rf"\b{re.escape(s)}\b", pdesc)]
    missing_syms = [s for s in explicit_syms if not re.search(rf"\b(?:def|class)\s+{re.escape(s)}\b", code)]
    rc, out, err, to = _run_isolated(code.encode("utf-8"), py, max(timeout, 15.0))
    dt = round(time.monotonic() - t0, 3)
    has_nan = bool(BAD_NUM_RE.search(out or ""))
    ok = (not to) and (rc == 0) and (not has_nan) and (not missing_syms)
    status = (
        "timeout"
        if to
        else (
            "runtime_error"
            if rc != 0
            else ("nan_inf_stdout" if has_nan else (f"missing_symbols:{','.join(missing_syms[:5])}" if missing_syms else "passed"))
        )
    )
    return {**base, "passed": ok, "score": 1.0 if ok else 0.0, "status": status, "duration_sec": dt, "stderr": err[-800:]}


def _extract_pred_text(rec: dict[str, Any]) -> str:
    for k in ("code", "candidate_code", "python_code", "teacher_code", "response", "content", "completion", "prediction", "output"):
        if rec.get(k):
            return str(rec[k])
    msgs = rec.get("messages")
    if isinstance(msgs, list) and msgs and isinstance(msgs[-1], dict) and msgs[-1].get("content"):
        return str(msgs[-1]["content"])
    return ""


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Verify predictions (or dataset self-test) via uuid / id / row_idx against verifiers.jsonl.")
    p.add_argument("--verifiers", type=Path, default=DEFAULT_VERIFIERS)
    p.add_argument("--dataset", type=Path, default=_find_default_dataset())
    p.add_argument("--preds", type=Path, default=None, help="Predictions JSONL with {uuid|id|row_idx, response|content|code|messages}")
    p.add_argument("--self-test", action="store_true", help="Verify assistant answers inside --dataset itself")
    p.add_argument("--mode", choices=["assert_only", "all"], default="assert_only")
    p.add_argument("--out-dir", type=Path, default=None)
    p.add_argument("--jobs", type=int, default=24)
    p.add_argument("--timeout", type=float, default=12.0)
    p.add_argument("--limit", type=int, default=0)
    args = p.parse_args(argv)

    if not args.self_test and args.preds is None:
        raise SystemExit("Provide --preds /path/to/preds.jsonl or --self-test")

    by_uuid, by_id, by_row = {}, {}, {}
    with args.verifiers.open("r", encoding="utf-8") as f:
        for ln in f:
            if not ln.strip():
                continue
            o = json.loads(ln)
            if o.get("uuid"):
                by_uuid[str(o["uuid"])] = o
            if o.get("id"):
                by_id[str(o["id"])] = o
            if o.get("row_idx") is not None:
                by_row[int(o["row_idx"])] = o

    tasks: list[tuple[dict[str, Any], str]] = []
    if args.self_test:
        with args.dataset.open("r", encoding="utf-8") as f:
            for row_idx, ln in enumerate(f):
                if not ln.strip():
                    continue
                rec = json.loads(ln)
                v = by_uuid.get(str(rec.get("uuid"))) if rec.get("uuid") else by_row.get(row_idx)
                if not v or (args.mode == "assert_only" and v["verify_mode"] != "executable_assert"):
                    continue
                tasks.append((v, _extract_pred_text(rec)))
    else:
        with args.preds.open("r", encoding="utf-8") as f:
            for ln in f:
                if not ln.strip():
                    continue
                rec = json.loads(ln)
                v = None
                if rec.get("uuid") is not None and str(rec["uuid"]) in by_uuid:
                    v = by_uuid[str(rec["uuid"])]
                if v is None:
                    for k in ("id", "synth_id", "problem_id"):
                        if rec.get(k) is not None and str(rec[k]) in by_id:
                            v = by_id[str(rec[k])]
                            break
                if v is None and rec.get("row_idx") is not None and int(rec["row_idx"]) in by_row:
                    v = by_row[int(rec["row_idx"])]
                if not v or (args.mode == "assert_only" and v["verify_mode"] != "executable_assert"):
                    continue
                tasks.append((v, _extract_pred_text(rec)))

    if args.limit > 0:
        tasks = tasks[: args.limit]

    t0 = time.monotonic()
    graded = []
    with ThreadPoolExecutor(max_workers=args.jobs) as ex:
        for fut in as_completed([ex.submit(verify_one, pred, v, args.timeout) for v, pred in tasks]):
            graded.append(fut.result())
    graded.sort(key=lambda x: (x["row_idx"] if x["row_idx"] is not None else 10**9, x["id"]))

    n_pass = sum(1 for g in graded if g["passed"])
    by_mode = {}
    for m in sorted({g["verify_mode"] for g in graded}):
        sub = [g for g in graded if g["verify_mode"] == m]
        mp = sum(1 for g in sub if g["passed"])
        by_mode[m] = {"evaluated": len(sub), "passed": mp, "pass_rate_pct": round(mp / max(len(sub), 1) * 100, 2)}

    summary = {
        "mode": args.mode,
        "evaluated": len(graded),
        "passed": n_pass,
        "pass_rate_pct": round(n_pass / max(len(graded), 1) * 100, 2),
        "by_verify_mode": by_mode,
        "status_counts": dict(Counter(g["status"] for g in graded)),
        "elapsed_sec": round(time.monotonic() - t0, 1),
    }
    if args.out_dir:
        args.out_dir.mkdir(parents=True, exist_ok=True)
        with (args.out_dir / "graded_details.jsonl").open("w", encoding="utf-8") as f:
            for g in graded:
                f.write(json.dumps(g, ensure_ascii=False) + "\n")
        (args.out_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
