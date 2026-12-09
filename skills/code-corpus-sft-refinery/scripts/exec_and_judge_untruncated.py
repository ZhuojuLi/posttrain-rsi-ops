#!/usr/bin/env python3
"""Stage 3: Low-contention sandbox execution + backtick/AST-strict symbol extraction + full untruncated judge.

Key fixes baked in from empirical forensics:
  1. Default --sandbox-jobs 24 (prevents high-worker CPU-contention false timeouts).
  2. Strict required_symbols extraction: requires backticks (`Sym`) or explicit `def/class Sym` signature
     in problem_description — eliminates the bare `Sym` prose-word false positive bug.
  3. FULL untruncated code & problem description sent to the judge (never slices arbitrarily at [:9000]).
  4. Cross-family calibration defaults to max_tokens=8192 (prevents thinking truncation on short limits).
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
from pathlib import Path
import queue
import random
import re
import sys
import threading
import time
from typing import Any
import urllib.parse

sys.path.insert(0, str(Path(__file__).resolve().parent))
from screen_toxic_multimodel import parse_json_obj
from sweep_student_sse import EndpointSpec, open_http_connection, resolve_secret_from_env
from validate_code_corpus import MISSING_MOD_RE, analyze_ast, run_python_sandboxed

EXC_RE = re.compile(r"^([A-Za-z_][A-Za-z0-9_]*(?:Error|Exception|Warning|Interrupt))\b", re.M)

UNTRUNCATED_JUDGE_SYSTEM = """You are an expert scientific-computing code judge.
Both the Reference Label and Candidate solutions below are COMPLETE Python 3.12 files that ALREADY executed with exit code 0.
Compare the Candidate against the Problem Description and Reference Label.

Rules:
- Mark `correct=true` if the Candidate faithfully implements the problem's formulas, algorithms, and explicitly mandated API signatures, even if synthetic demo parameters/random seeds produce different numbers or the implementation is vectorized/cleanly refactored.
- Mark `correct=false` for genuine formula/math/sign/unit/logic bugs, stub/incomplete implementations, or violations of explicitly mandated signatures.
- Return ONLY JSON: {"correct": true|false, "category": "correct_equivalent"|"wrong_formula_or_algorithm"|"wrong_numerical_output"|"wrong_signature_or_spec"|"wrong_incomplete_or_stub", "reason": "1-2 concise sentences"}
"""


def find_required_symbols_strict(problem_desc: str, label_ast: dict[str, Any]) -> list[str]:
    """Require backticks (`Sym`), `def Sym(`, `class Sym`, or `Sym(` call context — NEVER bare prose words."""
    candidates: list[str] = []
    for f in label_ast.get("top_functions") or []:
        name = str(f.get("name") or "")
        if name and not name.startswith("_") and name != "main":
            candidates.append(name)
    for c in label_ast.get("top_classes") or []:
        name = str(c.get("name") or "")
        if name and not name.startswith("_"):
            candidates.append(name)
    required: list[str] = []
    for sym in candidates:
        esc = re.escape(sym)
        if re.search(rf"`{esc}`|\b(?:def|class)\s+{esc}\b|\b{esc}\s*\(", problem_desc):
            required.append(sym)
    return required


def extract_exc_type(stderr: str) -> str:
    matches = EXC_RE.findall(stderr or "")
    return matches[-1] if matches else "UnknownError"


def exec_one(prob: dict[str, Any], rollout: dict[str, Any] | None, timeout: float) -> dict[str, Any]:
    pid = str(prob["problem_id"])
    req_syms = find_required_symbols_strict(str(prob.get("problem_description") or ""), prob.get("ast_info") or {})
    base: dict[str, Any] = {"problem_id": pid, "required_symbols": req_syms}
    if not rollout or not rollout.get("ok"):
        return {**base, "exec_status": "api_error", "exec_passed": False}
    code = rollout.get("candidate_code") or rollout.get("student_code") or rollout.get("qwen_code")
    if not code or not str(code).strip():
        st = "truncated_no_code" if rollout.get("finish_reason") == "length" else "extraction_error"
        return {**base, "exec_status": st, "exec_passed": False}
    src = str(code).encode("utf-8")
    try:
        compile(src, "candidate.py", "exec")
    except SyntaxError as e:
        return {**base, "exec_status": "compile_error", "exec_passed": False, "exc_type": type(e).__name__, "stderr": str(e)}
    t0 = time.monotonic()
    rc, stdout, stderr, timed_out, _ = run_python_sandboxed(src, sys.executable, timeout)
    dur = round(time.monotonic() - t0, 3)
    if timed_out:
        return {**base, "exec_status": "timeout", "exec_passed": False, "duration_sec": dur, "stdout": stdout[:3000], "stderr": stderr[:3000]}
    if rc == 0:
        cand_ast = analyze_ast(str(code))
        defined = {f["name"] for f in (cand_ast.get("top_functions") or [])} | {c["name"] for c in (cand_ast.get("top_classes") or [])}
        missing = [s for s in req_syms if s not in defined]
        return {**base, "exec_status": "passed", "exec_passed": True, "duration_sec": dur, "missing_required_symbols": missing, "stdout": stdout[:6000], "stderr": stderr[:3000]}
    m = MISSING_MOD_RE.search(stderr or "")
    st = "missing_dependency" if m else "runtime_error"
    return {**base, "exec_status": st, "exec_passed": False, "duration_sec": dur, "exc_type": extract_exc_type(stderr), "stdout": stdout[:3000], "stderr": stderr[:4000]}


def call_judge(
    ep: EndpointSpec,
    prompt: str,
    *,
    nothink_mode: str = "enable_thinking_false",
    max_tokens: int = 1024,
    timeout: float = 120.0,
) -> dict[str, Any] | None:
    u = urllib.parse.urlparse(ep.base_url + "/chat/completions")
    payload: dict[str, Any] = {
        "model": ep.model,
        "messages": [{"role": "system", "content": UNTRUNCATED_JUDGE_SYSTEM}, {"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "response_format": {"type": "json_object"},
    }
    if nothink_mode == "enable_thinking_false":
        payload["chat_template_kwargs"] = {"enable_thinking": False}
    elif nothink_mode == "thinking_disabled":
        payload["thinking"] = {"type": "disabled"}

    conn = open_http_connection(u, timeout)
    try:
        conn.request(
            "POST",
            u.path,
            body=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            headers={"Content-Type": "application/json", "Authorization": f"Bearer {ep.api_key}"},
        )
        resp = conn.getresponse()
        raw = resp.read().decode("utf-8", "replace")
        if resp.status != 200:
            raise RuntimeError(f"HTTP {resp.status}: {raw[:200]}")
        msg = ((json.loads(raw).get("choices") or [{}])[0]).get("message") or {}
        return parse_json_obj(msg.get("content") or "")
    finally:
        conn.close()


def build_judge_prompt(prob: dict[str, Any], rollout: dict[str, Any], ex: dict[str, Any]) -> str:
    lcode = str(prob.get("label_code") or "")
    cand_code = str(rollout.get("candidate_code") or rollout.get("student_code") or rollout.get("qwen_code") or "")
    return (
        f"## Problem Description\n{prob.get('problem_description') or ''}\n\n"
        f"## Required Symbols (Backtick/Signature Strict)\n"
        f"- Required: {ex.get('required_symbols') or []}\n- Missing: {ex.get('missing_required_symbols') or []}\n\n"
        f"## Reference Label ({len(lcode)} chars, Exit Code 0)\n```python\n{lcode}\n```\n"
        f"### Reference Stdout\n```\n{(prob.get('label_stdout') or '(empty)')[:6000]}\n```\n\n"
        f"## Candidate Solution ({len(cand_code)} chars, Exit Code 0)\n```python\n{cand_code}\n```\n"
        f"### Candidate Stdout\n```\n{(ex.get('stdout') or '(empty)')[:6000]}\n```\n"
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--problems", type=Path, required=True)
    parser.add_argument("--rollouts", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--sandbox-jobs", type=int, default=24)
    parser.add_argument("--sandbox-timeout", type=float, default=15.0)
    parser.add_argument("--skip-judge", action="store_true", help="Only execute in sandbox (useful inside network-disabled Docker)")
    parser.add_argument("--exec-jsonl", type=Path, default=None, help="Reuse precomputed sandbox exec JSONL when judging on host")
    parser.add_argument("--judge-base-url", default=os.environ.get("JUDGE_BASE_URL") or os.environ.get("LLM_BASE_URL") or "http://127.0.0.1:8000/v1")
    parser.add_argument("--judge-model", default=os.environ.get("JUDGE_MODEL") or os.environ.get("LLM_MODEL") or "judge-model")
    parser.add_argument("--judge-env", type=Path, default=None)
    parser.add_argument("--judge-key-var", default="LLM_API_KEY")
    parser.add_argument("--judge-nothink-mode", choices=["enable_thinking_false", "thinking_disabled", "none"], default="enable_thinking_false")
    parser.add_argument("--judge-workers", type=int, default=32)
    parser.add_argument("--calibrate-cross-family", type=int, default=0, help="Sample N passed cases for cross-family calibration (max_tokens=8192)")
    parser.add_argument("--cal-base-url", default=os.environ.get("CAL_BASE_URL") or os.environ.get("LLM_BASE_URL") or "http://127.0.0.1:8000/v1")
    parser.add_argument("--cal-model", default=os.environ.get("CAL_MODEL") or os.environ.get("RSI_DEEPSEEK_MODEL") or "deepseek-v4.1-flash-1017")
    parser.add_argument("--cal-env", type=Path, default=None)
    parser.add_argument("--cal-key-var", default="LLM_API_KEY")
    args = parser.parse_args()

    probs = {str(o["problem_id"]): o for o in (json.loads(l) for l in args.problems.read_text().splitlines() if l.strip())}
    rollouts: dict[str, dict[str, Any]] = {}
    for ln in args.rollouts.read_text().splitlines():
        if ln.strip():
            o = json.loads(ln)
            pid = str(o["problem_id"])
            if pid not in rollouts or o.get("ok"):
                rollouts[pid] = o

    args.out_dir.mkdir(parents=True, exist_ok=True)
    exec_path = args.exec_jsonl or (args.out_dir / "exec_results.jsonl")
    execs: dict[str, dict[str, Any]] = {}
    if args.exec_jsonl and args.exec_jsonl.exists():
        execs = {str(o["problem_id"]): o for o in (json.loads(l) for l in args.exec_jsonl.read_text().splitlines() if l.strip())}
    else:
        with ThreadPoolExecutor(max_workers=args.sandbox_jobs) as ex:
            futs = [ex.submit(exec_one, p, rollouts.get(pid), args.sandbox_timeout) for pid, p in probs.items()]
            for fut in as_completed(futs):
                r = fut.result()
                execs[r["problem_id"]] = r
        with exec_path.open("w", encoding="utf-8") as f:
            for r in execs.values():
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"[exec] {len(execs)} executed | passed={sum(1 for r in execs.values() if r.get('exec_passed'))}", flush=True)

    if args.skip_judge:
        return 0

    judge_key = resolve_secret_from_env(args.judge_env, args.judge_key_var, "EMPTY")
    ep = EndpointSpec("primary-judge", args.judge_base_url, args.judge_model, judge_key, args.judge_workers)

    passed_ids = [pid for pid, e in execs.items() if e.get("exec_passed")]
    q: queue.Queue[str | None] = queue.Queue()
    for pid in passed_ids:
        q.put(pid)
    for _ in range(args.judge_workers):
        q.put(None)

    judgments: dict[str, dict[str, Any]] = {}
    for pid, e in execs.items():
        if not e.get("exec_passed"):
            judgments[pid] = {"problem_id": pid, "correct": False, "verdict_category": f"exec_{e['exec_status']}", "judge_reason": f"Failed sandbox execution: {e['exec_status']}"}

    lock = threading.Lock()

    def worker() -> None:
        while True:
            pid = q.get()
            if pid is None:
                q.task_done()
                return
            prompt = build_judge_prompt(probs[pid], rollouts[pid], execs[pid])
            parsed = None
            for _ in range(3):
                try:
                    parsed = call_judge(ep, prompt, nothink_mode=args.judge_nothink_mode)
                    if parsed and "correct" in parsed:
                        break
                except Exception:
                    time.sleep(1.5)
            with lock:
                if parsed and "correct" in parsed:
                    judgments[pid] = {"problem_id": pid, "correct": bool(parsed["correct"]), "verdict_category": str(parsed.get("category") or "other"), "judge_reason": str(parsed.get("reason") or "")}
                else:
                    judgments[pid] = {"problem_id": pid, "correct": None, "verdict_category": "judge_unparsed", "judge_reason": ""}
            q.task_done()

    threads = [threading.Thread(target=worker, daemon=True) for _ in range(args.judge_workers)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    with (args.out_dir / "label_judgments.jsonl").open("w", encoding="utf-8") as f:
        for r in judgments.values():
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    corr = sum(1 for r in judgments.values() if r.get("correct") is True)
    wrong = sum(1 for r in judgments.values() if r.get("correct") is False)
    print(f"[judge] total={len(judgments)} correct={corr} ({corr/max(len(judgments),1)*100:.2f}%) wrong={wrong}", flush=True)

    if args.calibrate_cross_family > 0 and passed_ids:
        cal_key = resolve_secret_from_env(args.cal_env, args.cal_key_var, "EMPTY")
        cal_ep = EndpointSpec("cross-family-cal", args.cal_base_url, args.cal_model, cal_key, 8)
        rng = random.Random(42)
        sample_ids = rng.sample(passed_ids, min(args.calibrate_cross_family, len(passed_ids)))
        agree = valid = 0
        with (args.out_dir / "cross_family_judge_calibration.jsonl").open("w", encoding="utf-8") as f:
            for pid in sample_ids:
                try:
                    dp = call_judge(cal_ep, build_judge_prompt(probs[pid], rollouts[pid], execs[pid]), nothink_mode="none", max_tokens=8192, timeout=180.0)
                except Exception:
                    dp = None
                if dp and "correct" in dp:
                    valid += 1
                    if bool(dp["correct"]) == judgments[pid].get("correct"):
                        agree += 1
                f.write(json.dumps({"problem_id": pid, "primary": judgments[pid].get("correct"), "calibration": dp}, ensure_ascii=False) + "\n")
        print(f"[calibrate] valid={valid}/{len(sample_ids)} agreement={agree/max(valid,1)*100:.1f}%", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
