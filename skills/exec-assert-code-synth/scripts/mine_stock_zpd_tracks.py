#!/usr/bin/env python3
"""Stock Deep-Mining Utilities (Track A1 Pass@4 Fragile ZPD + Track A2 Zero-Label Clean Salvage).

Modes:
  --mode eval-a1  : Execute Track A1 Pass@4 rollouts inside isolated sandbox, strictly EXCLUDING
                    `finish_reason not in ("stop", "length")` infra_errors from fragile counts,
                    and export both `track_a1_fragile_zpd.jsonl` and `fragile_ids.json` (for replay exclusion).
  --mode audit-a2 : Audit previously discarded `label_buggy` problems strictly on `problem_description`
                    alone (ZERO `label.py` input) using no-think fast screening to salvage self-contained prompts.
"""

from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
import http.client
import json
import os
from pathlib import Path
import queue
import re
import subprocess
import sys
import tempfile
import threading
import time
from typing import Any
import urllib.parse

BAD_NUM_RE = re.compile(r"(?<![A-Za-z0-9_])(?:nan|inf|-inf)(?![A-Za-z0-9_])", re.I)

A2_AUDIT_SYSTEM = """You are a strict scientific benchmark quality auditor.
You are given ONLY a `problem_description` (do NOT guess or assume any hidden reference code).
Determine whether this problem statement is CLEAN, WELL-SPECIFIED, and SELF-CONTAINED enough for an expert scientific programmer to write a single unambiguous Python 3 solution.
Reject if: missing critical constants/conventions/formulas, depends on missing external files/stdin, or is incoherent/truncated.
Reply ONLY with JSON: {"salvageable": true/false, "reason": "concise 1-sentence justification"}"""


def _run_isolated(code_bytes: bytes, timeout: float) -> tuple[int, str, str, bool]:
    with tempfile.TemporaryDirectory(prefix="a1_sb_") as td:
        sp = Path(td) / "sol.py"
        sp.write_bytes(code_bytes)
        env = os.environ.copy()
        env["MPLBACKEND"] = "Agg"
        env.setdefault("MPLCONFIGDIR", td)
        env["OMP_NUM_THREADS"] = "1"
        env["OPENBLAS_NUM_THREADS"] = "1"
        try:
            proc = subprocess.run([sys.executable, str(sp)], cwd=td, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=timeout)
            return proc.returncode, proc.stdout.decode("utf-8", "replace"), proc.stderr.decode("utf-8", "replace"), False
        except subprocess.TimeoutExpired:
            return -1, "", "timeout", True


def run_eval_a1(args: argparse.Namespace) -> int:
    pool = {str(json.loads(l)["problem_id"]): json.loads(l) for l in args.pool_jsonl.read_text(encoding="utf-8").splitlines() if l.strip()}
    dedup: dict[tuple[str, int], dict[str, Any]] = {}
    for ln in args.rollouts_jsonl.read_text(encoding="utf-8").splitlines():
        if ln.strip():
            o = json.loads(ln)
            dedup[(str(o["problem_id"]), int(o["sample_idx"]))] = o
    rows = [dedup[k] for k in sorted(dedup)]
    t0 = time.monotonic()

    def eval_one(r: dict[str, Any]) -> dict[str, Any]:
        pid = str(r["problem_id"])
        pr = pool[pid]
        code = r.get("candidate_code") or ""
        fr = r.get("finish_reason")
        base = {"problem_id": pid, "zpd_stratum": pr.get("zpd_stratum"), "sample_idx": r["sample_idx"], "finish_reason": fr}
        # Strictly exclude infra errors from fragile failure counts!
        if fr not in ("stop", "length"):
            return {**base, "exec_pass": None, "status": "infra_error"}
        if not code.strip():
            return {**base, "exec_pass": False, "status": "length_trunc" if fr == "length" else "no_code"}
        missing_sym = [sym for sym in (pr.get("required_symbols") or []) if not re.search(rf"\b(?:def|class)\s+{re.escape(sym)}\b", code)]
        try:
            compile(code, "cand.py", "exec")
        except SyntaxError:
            return {**base, "exec_pass": False, "status": "syntax_error", "missing_sym": missing_sym}
        rc, out, _, to = _run_isolated(code.encode("utf-8"), args.timeout)
        has_nan = bool(BAD_NUM_RE.search(out or ""))
        ok = (not to) and (rc == 0) and (not has_nan) and (not missing_sym) and (fr == "stop")
        return {**base, "exec_pass": ok, "status": "timeout" if to else ("passed" if rc == 0 else "runtime_error"), "has_nan_inf": has_nan, "missing_sym": missing_sym}

    graded = []
    with ThreadPoolExecutor(max_workers=args.jobs) as ex:
        for fut in as_completed([ex.submit(eval_one, r) for r in rows]):
            graded.append(fut.result())
    graded.sort(key=lambda x: (x["problem_id"], x["sample_idx"]))
    args.out_dir.mkdir(parents=True, exist_ok=True)
    with (args.out_dir / "zpd_pass4_sandbox_graded.jsonl").open("w", encoding="utf-8") as f:
        for g in graded:
            f.write(json.dumps(g, ensure_ascii=False) + "\n")

    by_pid: dict[str, list[dict[str, Any]]] = {}
    for g in graded:
        by_pid.setdefault(g["problem_id"], []).append(g)

    fragile, fail_dist = [], Counter()
    for pid, xs in sorted(by_pid.items()):
        valid_xs = [x for x in xs if x["exec_pass"] is not None]
        if not valid_xs:
            continue
        n_fail = sum(1 for x in valid_xs if x["exec_pass"] is False)
        fail_dist[n_fail] += 1
        if n_fail >= 1:
            fragile.append({**pool[pid], "new3_valid_draws": len(valid_xs), "new3_exec_fails": n_fail})

    with (args.out_dir / "track_a1_fragile_zpd.jsonl").open("w", encoding="utf-8") as f:
        for x in fragile:
            f.write(json.dumps(x, ensure_ascii=False) + "\n")
    (args.out_dir / "fragile_ids.json").write_text(json.dumps(sorted(x["problem_id"] for x in fragile), indent=2), encoding="utf-8")
    summary = {
        "evaluated_problems": len(by_pid),
        "fragile_zpd_count": len(fragile),
        "fragile_rate_pct": round(len(fragile) / max(len(by_pid), 1) * 100, 1),
        "fail_dist": dict(fail_dist),
        "elapsed_sec": round(time.monotonic() - t0, 1),
    }
    (args.out_dir / "track_a1_zpd_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


def _load_key(env_file: Path | None, key_var: str, fallback: str = "EMPTY") -> str:
    if os.environ.get(key_var):
        return os.environ[key_var].strip()
    if env_file is not None and env_file.exists():
        for ln in env_file.read_text(encoding="utf-8").splitlines():
            s = ln.strip()
            if s.startswith("export "):
                s = s[7:].strip()
            if s.startswith(f"{key_var}="):
                return s.split("=", 1)[1].strip().strip("\"'")
    return fallback


def run_audit_a2(args: argparse.Namespace) -> int:
    api_key = _load_key(args.env_file, args.key_var)
    items = [json.loads(l) for l in args.input_jsonl.read_text(encoding="utf-8").splitlines() if l.strip()]
    args.out_dir.mkdir(parents=True, exist_ok=True)
    u = urllib.parse.urlparse(args.base_url.rstrip("/") + "/chat/completions")

    q: queue.Queue[dict[str, Any] | None] = queue.Queue()
    for x in items:
        q.put(x)
    for _ in range(args.workers):
        q.put(None)
    results, lock = [], threading.Lock()

    def worker() -> None:
        while True:
            x = q.get()
            if x is None:
                q.task_done()
                return
            pdesc = str(x.get("problem_description") or "")
            payload = {
                "model": args.model,
                "messages": [{"role": "system", "content": A2_AUDIT_SYSTEM}, {"role": "user", "content": pdesc[:8000]}],
                "max_tokens": 256,
                "temperature": 0.0,
                "thinking": {"type": "disabled"},
            }
            verdict = {"salvageable": False, "reason": "api_err"}
            for att in range(3):
                conn = (
                    http.client.HTTPSConnection(u.hostname, u.port or 443, timeout=60)
                    if u.scheme == "https"
                    else http.client.HTTPConnection(u.hostname, u.port or 80, timeout=60)
                )
                try:
                    conn.request(
                        "POST",
                        u.path,
                        body=json.dumps(payload).encode("utf-8"),
                        headers={"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"},
                    )
                    resp = conn.getresponse()
                    raw = resp.read().decode("utf-8", "replace")
                    if resp.status == 200:
                        txt = ((json.loads(raw).get("choices") or [{}])[0].get("message") or {}).get("content") or ""
                        verdict = json.loads(txt[txt.find("{") : txt.rfind("}") + 1])
                        break
                except Exception:
                    time.sleep(2.0 * (att + 1))
                finally:
                    conn.close()
            with lock:
                results.append({"problem_id": str(x["problem_id"]), "salvageable": bool(verdict.get("salvageable")), "reason": str(verdict.get("reason") or ""), "problem_description": pdesc})
            q.task_done()

    ts = [threading.Thread(target=worker, daemon=True) for _ in range(args.workers)]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    salvaged = [r for r in results if r["salvageable"]]
    with (args.out_dir / "track_a2_clean_problems_no_label.jsonl").open("w", encoding="utf-8") as f:
        for s in salvaged:
            f.write(json.dumps({"problem_id": s["problem_id"], "problem_description": s["problem_description"]}, ensure_ascii=False) + "\n")
    print(json.dumps({"audited": len(results), "salvaged_clean": len(salvaged), "rate_pct": round(len(salvaged) / max(len(results), 1) * 100, 1)}, indent=2))
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Stock deep-mining: Track A1 Pass@4 sandbox eval and Track A2 zero-label audit.")
    p.add_argument("--mode", required=True, choices=["eval-a1", "audit-a2"])
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--pool-jsonl", type=Path, default=None)
    p.add_argument("--rollouts-jsonl", type=Path, default=None)
    p.add_argument("--input-jsonl", type=Path, default=None)
    p.add_argument("--base-url", type=str, default=os.environ.get("LLM_BASE_URL") or "http://127.0.0.1:8000/v1")
    p.add_argument("--model", type=str, default=os.environ.get("JUDGE_MODEL") or "cross-family-judge")
    p.add_argument("--env-file", type=Path, default=None)
    p.add_argument("--key-var", type=str, default="LLM_API_KEY")
    p.add_argument("--workers", type=int, default=32)
    p.add_argument("--jobs", type=int, default=24)
    p.add_argument("--timeout", type=float, default=15.0)
    args = p.parse_args(argv)
    if args.mode == "eval-a1":
        if not (args.pool_jsonl and args.rollouts_jsonl):
            raise SystemExit("eval-a1 requires --pool-jsonl and --rollouts-jsonl")
        return run_eval_a1(args)
    if not args.input_jsonl:
        raise SystemExit("audit-a2 requires --input-jsonl")
    return run_audit_a2(args)


if __name__ == "__main__":
    sys.exit(main())
