#!/usr/bin/env python3
"""Closed-book high-thinking distillation + module-isolated executable-assert grading for Track B tasks.

Modes:
  --mode distill : Feed ONLY clean `<problem>` (zero reference_code/test_suite leak) via env-proxy-aware HTTP client,
                   supporting deterministic dual-teacher mixing (e.g. DeepSeek + Kimi-3.1) and auto brand-leak retry.
  --mode grade   : Run inside isolated sandbox using module-namespace isolation (`__name__='candidate_solution'`)
                   so optional `__main__` demos never false-fail official `test_suite` asserts, preserving `err[-800:]`.
"""

from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import ipaddress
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
import urllib.error
import urllib.parse
import urllib.request

CLEAN_PROD_SYSTEM = (
    "You are an expert scientific programmer in Python 3. Read the problem carefully and implement a complete, "
    "accurate, self-contained, runnable Python 3 solution. Put your final executable Python code inside a single "
    "```python ... ``` code block, including all required imports, functions/classes with exact requested names "
    "and signatures, and any runnable demonstration or verification requested by the problem. Do not require "
    "interactive stdin input() or external files that are not created by the script itself."
)
BRAND_RE = re.compile(r"\b(?:deepseek|openai|chatgpt|anthropic|claude|kimi|moonshot|stepfun|gemini)\b|(?:深度求索|月之暗面)", re.I)
BARE_THINK_RE = re.compile(r"</?think>", re.I)
XML_LEAK_RE = re.compile(r"</?(?:meta|problem|reference_code|test_suite)>", re.I)
BAD_NUM_RE = re.compile(r"(?<![A-Za-z0-9_])(?:nan|inf|-inf)(?![A-Za-z0-9_])", re.I)
FENCE_PY_RE = re.compile(r"```(?:python|py)\s*\n(.*?)```", re.S | re.I)
FENCE_ANY_RE = re.compile(r"```[a-zA-Z0-9_-]*\s*\n(.*?)```", re.S)


def extract_python_code(text: str) -> str:
    s = (text or "").strip()
    m = FENCE_PY_RE.findall(s)
    if m:
        return m[-1].strip()
    m2 = FENCE_ANY_RE.findall(s)
    if m2:
        return m2[-1].strip()
    return ""


def load_env_key(env_file: Path | None, key_var: str, fallback: str = "EMPTY") -> str:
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


def is_direct_intranet_host(hostname: str | None) -> bool:
    h = (hostname or "").strip().lower()
    if not h or h in {"localhost", "ip6-localhost"} or h.endswith(".local") or h.endswith(".internal"):
        return True
    try:
        ip = ipaddress.ip_address(h)
        return ip.is_loopback or ip.is_private or ip.is_link_local
    except ValueError:
        return False


def build_http_opener(url: str) -> urllib.request.OpenerDirector:
    """Bypass proxy for loopback/intranet hosts; honor inherited HTTPS_PROXY for external endpoints."""
    host = urllib.parse.urlparse(url).hostname
    if is_direct_intranet_host(host):
        return urllib.request.build_opener(urllib.request.ProxyHandler({}))
    return urllib.request.build_opener()


def select_teacher_for_item(synth_id: str, primary_model: str, secondary_model: str | None, secondary_ratio: float) -> str:
    if not secondary_model or secondary_ratio <= 0.0:
        return primary_model
    bucket = int(hashlib.sha256(synth_id.encode("utf-8")).hexdigest()[:8], 16) % 10000
    return secondary_model if bucket < int(round(secondary_ratio * 10000)) else primary_model


def call_teacher_high(base_url: str, api_key: str, model: str, prompt: str, wall_timeout: float) -> dict[str, Any]:
    endpoint = base_url.rstrip("/") + "/chat/completions"
    payload = {
        "model": model,
        "messages": [{"role": "system", "content": CLEAN_PROD_SYSTEM}, {"role": "user", "content": prompt}],
        "max_tokens": 65536,
        "temperature": 1.0,
        "top_p": 0.95,
        "reasoning_effort": "high",
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    req = urllib.request.Request(
        endpoint,
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"},
        method="POST",
    )
    opener = build_http_opener(endpoint)
    t0 = time.monotonic()
    rc_p, ct_p, usage, fr = [], [], {}, None
    try:
        with opener.open(req, timeout=180) as resp:
            if resp.status != 200:
                raise RuntimeError(f"HTTP {resp.status}: {resp.read().decode('utf-8', 'replace')[:200]}")
            for raw_ln in resp:
                if time.monotonic() - t0 > wall_timeout:
                    raise TimeoutError(f"wall_timeout({int(wall_timeout)}s)")
                ln = raw_ln.decode("utf-8", "replace").strip()
                if not ln.startswith("data:"):
                    continue
                ds = ln[5:].strip()
                if ds == "[DONE]":
                    break
                try:
                    ch_obj = json.loads(ds)
                except json.JSONDecodeError:
                    continue
                if ch_obj.get("usage"):
                    usage = ch_obj["usage"]
                ch = (ch_obj.get("choices") or [{}])[0]
                if ch.get("finish_reason"):
                    fr = ch["finish_reason"]
                d = ch.get("delta") or {}
                if d.get("reasoning_content"):
                    rc_p.append(str(d["reasoning_content"]))
                elif d.get("reasoning"):
                    rc_p.append(str(d["reasoning"]))
                if d.get("content"):
                    ct_p.append(str(d["content"]))
    except urllib.error.HTTPError as e:
        body = e.read().decode("utf-8", "replace")[:200]
        raise RuntimeError(f"HTTP {e.code}: {body}") from None

    rc, ct = "".join(rc_p), "".join(ct_p)
    cd = usage.get("completion_tokens_details") or {}
    return {
        "teacher_model": model,
        "finish_reason": fr,
        "reasoning_content": rc,
        "content": ct,
        "candidate_code": extract_python_code(ct),
        "completion_tokens": usage.get("completion_tokens"),
        "reasoning_tokens": cd.get("reasoning_tokens") or (len(rc) // 4),
        "elapsed_sec": round(time.monotonic() - t0, 2),
    }


def run_distill(args: argparse.Namespace) -> int:
    api_key = load_env_key(args.env_file, args.key_var)
    sec_key = load_env_key(args.secondary_env_file or args.env_file, args.key_var, fallback=api_key)
    probs = [json.loads(l) for l in (args.out_dir / "scale_usable_decontam.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    out_p = args.out_dir / "scale_teacher_rollouts.jsonl"
    done_ids = (
        {json.loads(l)["synth_id"] for l in out_p.read_text(encoding="utf-8").splitlines() if l.strip() and json.loads(l).get("ok")}
        if out_p.exists()
        else set()
    )
    todo = [pr for pr in probs if pr["synth_id"] not in done_ids]
    print(f"[distill] total={len(probs)} todo={len(todo)} already_done={len(done_ids)} workers={args.workers}", flush=True)

    q: queue.Queue[dict[str, Any] | None] = queue.Queue()
    for pr in todo:
        q.put(pr)
    for _ in range(args.workers):
        q.put(None)
    lock, stats, t0 = threading.Lock(), Counter(), time.monotonic()

    def worker() -> None:
        while True:
            pr = q.get()
            if pr is None:
                q.task_done()
                return
            chosen_model = select_teacher_for_item(pr["synth_id"], args.model, args.secondary_model, args.secondary_ratio)
            chosen_key = sec_key if (args.secondary_model and chosen_model == args.secondary_model) else api_key
            best, err = None, None
            for att in range(3):
                try:
                    res = call_teacher_high(args.base_url, chosen_key, chosen_model, pr["problem_description"], args.wall_timeout)
                    best = res
                    txt = (res["reasoning_content"] or "") + "\n" + (res["content"] or "")
                    if (
                        res["finish_reason"] == "stop"
                        and (res["candidate_code"] or "").strip()
                        and not BRAND_RE.search(txt)
                        and not BARE_THINK_RE.search(txt)
                    ):
                        err = None
                        break
                    if BRAND_RE.search(txt):
                        with lock:
                            stats["brand_retries"] += 1
                except Exception as e:
                    err = str(e)
                    time.sleep(min(20.0, 2.5 * (att + 1)))
            rec = {"synth_id": pr["synth_id"], "track": pr["track"], "strategy": pr.get("strategy"), "ok": best is not None, "error": err, **(best or {})}
            with lock:
                with out_p.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                stats["done"] += 1
                stats["ok" if rec["ok"] else "fail"] += 1
                if stats["done"] % 50 == 0 or stats["done"] == len(todo):
                    rate = stats["done"] / max(time.monotonic() - t0, 1e-6)
                    print(f"[distill] {stats['done']}/{len(todo)} ok={stats['ok']} retries={stats['brand_retries']} rate={rate:.2f}/s", flush=True)
            q.task_done()

    ts = [threading.Thread(target=worker, daemon=True) for _ in range(args.workers)]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    print(f"[distill] COMPLETE: {dict(stats)} elapsed={(time.monotonic()-t0)/60:.1f}m", flush=True)
    return 0


def run_isolated(driver_bytes: bytes, timeout: float) -> tuple[int, str, str, bool]:
    with tempfile.TemporaryDirectory(prefix="dist_gr_") as td:
        sp = Path(td) / "grade.py"
        sp.write_bytes(driver_bytes)
        env = os.environ.copy()
        env["MPLBACKEND"] = "Agg"
        env.setdefault("MPLCONFIGDIR", td)
        env["OMP_NUM_THREADS"] = "1"
        env["OPENBLAS_NUM_THREADS"] = "1"
        env["MKL_NUM_THREADS"] = "1"
        try:
            proc = subprocess.run([sys.executable, str(sp)], cwd=td, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=timeout)
            return proc.returncode, proc.stdout.decode("utf-8", "replace"), proc.stderr.decode("utf-8", "replace"), False
        except subprocess.TimeoutExpired:
            return -1, "", "timeout", True


def grade_rollout_record(r: dict[str, Any], pr: dict[str, Any], timeout: float = 12.0, min_reasoning_chars: int = 80) -> dict[str, Any]:
    sid = r["synth_id"]
    code = r.get("candidate_code") or extract_python_code(r.get("content") or "")
    rc_txt, ct_txt, pdesc = str(r.get("reasoning_content") or ""), str(r.get("content") or ""), str(pr["problem_description"])
    bh = sorted({m.group(0) for m in BRAND_RE.finditer(rc_txt + "\n" + ct_txt)})
    bt = bool(BARE_THINK_RE.search(rc_txt) or BARE_THINK_RE.search(ct_txt))
    xl = bool(XML_LEAK_RE.search(pdesc + "\n" + rc_txt + "\n" + ct_txt))
    odd_f = (ct_txt.count("```") % 2 != 0)
    base = {
        "synth_id": sid,
        "track": pr["track"],
        "teacher_model": r.get("teacher_model"),
        "finish_reason": r.get("finish_reason"),
        "brand_hits": bh,
        "bare_think": bt,
        "xml_leak": xl,
        "odd_fence": odd_f,
    }
    if not code.strip():
        return {**base, "assert_pass": False, "admitted": False, "status": "no_code"}
    try:
        compile(code, "candidate_solution.py", "exec")
    except SyntaxError as e:
        return {**base, "assert_pass": False, "admitted": False, "status": "syntax_error", "stderr": str(e)}
    driver = (
        "__ns = {'__name__': 'candidate_solution'}\n"
        f"exec(compile({code!r}, 'candidate_solution.py', 'exec'), __ns)\n"
        f"exec(compile({pr['test_suite']!r}, 'test_suite.py', 'exec'), __ns)\n"
    ).encode("utf-8")
    ts = time.monotonic()
    rc, out, err, to = run_isolated(driver, timeout)
    has_nan = bool(BAD_NUM_RE.search(out or ""))
    ap = (not to) and (rc == 0) and (not has_nan)
    adm = ap and (r.get("finish_reason") == "stop") and (not bh) and (not bt) and (not xl) and (not odd_f) and (len(rc_txt.strip()) >= min_reasoning_chars)
    return {
        **base,
        "assert_pass": ap,
        "admitted": adm,
        "status": "timeout" if to else ("passed" if rc == 0 else "failed"),
        "duration_sec": round(time.monotonic() - ts, 3),
        "stderr": err[-800:],
    }


def run_grade(args: argparse.Namespace) -> int:
    probs = {json.loads(l)["synth_id"]: json.loads(l) for l in (args.out_dir / "scale_usable_decontam.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()}
    rollout_file = args.out_dir / "scale_teacher_rollouts.jsonl"
    if not rollout_file.exists() and (args.out_dir / "scale_ds1017_rollouts.jsonl").exists():
        rollout_file = args.out_dir / "scale_ds1017_rollouts.jsonl"
    dedup = {}
    for ln in rollout_file.read_text(encoding="utf-8").splitlines():
        if ln.strip():
            o = json.loads(ln)
            dedup[o["synth_id"]] = o
    rows = [dedup[k] for k in sorted(dedup) if k in probs]
    t0 = time.monotonic()

    graded = []
    with ThreadPoolExecutor(max_workers=args.jobs) as ex:
        for fut in as_completed([ex.submit(grade_rollout_record, r, probs[r["synth_id"]], args.timeout) for r in rows]):
            graded.append(fut.result())
    graded.sort(key=lambda x: x["synth_id"])
    with (args.out_dir / "scale_teacher_graded.jsonl").open("w", encoding="utf-8") as f:
        for g in graded:
            f.write(json.dumps(g, ensure_ascii=False) + "\n")

    adm_ids = [g["synth_id"] for g in graded if g["admitted"]]
    sft_out = args.out_dir / f"scale_track_b_verified_sft_{len(adm_ids)}.jsonl"
    with sft_out.open("w", encoding="utf-8") as f:
        for sid in adm_ids:
            r = dedup[sid]
            f.write(json.dumps({
                "id": sid,
                "track": probs[sid]["track"],
                "strategy": probs[sid].get("strategy"),
                "teacher_model": r.get("teacher_model"),
                "messages": [
                    {"role": "system", "content": CLEAN_PROD_SYSTEM},
                    {"role": "user", "content": probs[sid]["problem_description"]},
                    {"role": "assistant", "content": r["content"], "reasoning_content": r["reasoning_content"]},
                ],
            }, ensure_ascii=False) + "\n")

    summary = {
        "attempted": len(graded),
        "assert_passed": sum(1 for g in graded if g["assert_pass"]),
        "admitted_clean_sft": len(adm_ids),
        "admit_rate_pct": round(len(adm_ids) / max(len(graded), 1) * 100, 1),
        "sft_path": str(sft_out),
        "elapsed_sec": round(time.monotonic() - t0, 1),
    }
    (args.out_dir / "scale_distill_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Closed-book high-thinking distillation and executable-assert grading.")
    p.add_argument("--mode", required=True, choices=["distill", "grade"])
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--base-url", type=str, default=os.environ.get("TEACHER_BASE_URL") or os.environ.get("LLM_BASE_URL") or "http://127.0.0.1:8000/v1")
    p.add_argument("--model", type=str, default=os.environ.get("TEACHER_MODEL") or "deepseek-v4.1-flash-1017")
    p.add_argument("--secondary-model", type=str, default=os.environ.get("SECONDARY_TEACHER_MODEL") or None, help="Optional secondary teacher (e.g. kimi-k3.1-pro) for dual-family diversity.")
    p.add_argument("--secondary-ratio", type=float, default=0.0, help="Deterministic share [0.0..1.0] routed to --secondary-model (e.g. 0.20).")
    p.add_argument("--env-file", type=Path, default=None)
    p.add_argument("--secondary-env-file", type=Path, default=None)
    p.add_argument("--key-var", type=str, default="LLM_API_KEY")
    p.add_argument("--workers", type=int, default=32)
    p.add_argument("--wall-timeout", type=float, default=600.0)
    p.add_argument("--jobs", type=int, default=24)
    p.add_argument("--timeout", type=float, default=12.0)
    args = p.parse_args(argv)
    return run_distill(args) if args.mode == "distill" else run_grade(args)


if __name__ == "__main__":
    sys.exit(main())
