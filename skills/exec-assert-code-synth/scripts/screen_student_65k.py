#!/usr/bin/env python3
"""Official 65K unbiased 4-bucket ZPD screening for Track B executable-assert tasks.

Interleaves `evol_seed` and `repo_grounded` 50/50 and uses `load_endpoints` / `interleave_endpoints`
from `code-corpus-sft-refinery`. Produces exact tiers:
  - hard_zpd:           Student 65K Pass@1 FAIL & Teacher Assert PASS
  - overthink_compress: Student 65K Pass@1 PASS (>32K tok or >=2x teacher) & Teacher Assert PASS
  - general_verified:   Student 65K Pass@1 PASS (<=32K tok and <2x teacher) & Teacher Assert PASS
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
import statistics
import subprocess
import sys
import tempfile
import threading
import time
from typing import Any
import urllib.parse

CLEAN_PROD_SYSTEM = (
    "You are an expert scientific programmer in Python 3. Read the problem carefully and implement a complete, "
    "accurate, self-contained, runnable Python 3 solution. Put your final executable Python code inside a single "
    "```python ... ``` code block, including all required imports, functions/classes with exact requested names "
    "and signatures, and any runnable demonstration or verification requested by the problem. Do not require "
    "interactive stdin input() or external files that are not created by the script itself."
)
FENCE_PY_RE = re.compile(r"```(?:python|py)\s*\n(.*?)```", re.S | re.I)
FENCE_ANY_RE = re.compile(r"```[a-zA-Z0-9_-]*\s*\n(.*?)```", re.S)


def extract_python_code(text: str) -> str:
    s = (text or "").strip()
    m = FENCE_PY_RE.findall(s)
    if m:
        return m[-1].strip()
    m2 = FENCE_ANY_RE.findall(s)
    return m2[-1].strip() if m2 else ""


def interleave_tracks_50_50(probs: dict[str, dict[str, Any]], limit: int = 0) -> list[str]:
    raw_ids = sorted(probs.keys())
    evol_ids = [sid for sid in raw_ids if str(probs[sid].get("track", "")).startswith("evol")]
    repo_ids = [sid for sid in raw_ids if probs[sid].get("track") == "repo_grounded"]
    other_ids = [sid for sid in raw_ids if sid not in set(evol_ids) and sid not in set(repo_ids)]
    target_ids: list[str] = []
    for i in range(max(len(evol_ids), len(repo_ids))):
        if i < len(evol_ids):
            target_ids.append(evol_ids[i])
        if i < len(repo_ids):
            target_ids.append(repo_ids[i])
    target_ids.extend(other_ids)
    if limit > 0:
        target_ids = target_ids[:limit]
    return target_ids


def classify_zpd_tier(student_pass: bool | None, student_ctok: int, teacher_admitted: bool, teacher_ctok: int) -> str:
    if not teacher_admitted:
        return "teacher_not_admitted"
    if student_pass is False:
        return "hard_zpd"
    if student_pass is True:
        if student_ctok > 32768 or (teacher_ctok > 0 and student_ctok >= 2 * teacher_ctok):
            return "overthink_compress"
        return "general_verified"
    return "student_infra_err"


def call_student_65k(base_url: str, api_key: str, model: str, prompt: str, reasoning_effort: str, wall_timeout: float) -> dict[str, Any]:
    u = urllib.parse.urlparse(base_url.rstrip("/") + "/chat/completions")
    payload = {
        "model": model,
        "messages": [{"role": "system", "content": CLEAN_PROD_SYSTEM}, {"role": "user", "content": prompt}],
        "max_tokens": 65536,
        "temperature": 0.6,
        "top_p": 0.95,
        "reasoning_effort": reasoning_effort,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    conn = (
        http.client.HTTPSConnection(u.hostname, u.port or 443, timeout=300)
        if u.scheme == "https"
        else http.client.HTTPConnection(u.hostname, u.port or 80, timeout=300)
    )
    t0 = time.monotonic()
    rc_p, ct_p, usage, fr = [], [], {}, None
    try:
        conn.request(
            "POST",
            u.path,
            body=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            headers={"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"},
        )
        resp = conn.getresponse()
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
    finally:
        conn.close()
    rc, ct = "".join(rc_p), "".join(ct_p)
    cd = usage.get("completion_tokens_details") or {}
    return {
        "finish_reason": fr,
        "reasoning_content": rc,
        "content": ct,
        "candidate_code": extract_python_code(ct),
        "completion_tokens": usage.get("completion_tokens"),
        "reasoning_tokens": cd.get("reasoning_tokens") or (len(rc) // 4),
        "elapsed_sec": round(time.monotonic() - t0, 2),
    }


def run_infer(args: argparse.Namespace) -> int:
    refinery_scripts = Path(__file__).resolve().parents[2] / "code-corpus-sft-refinery" / "scripts"
    sys.path.insert(0, str(refinery_scripts))
    from sweep_student_sse import interleave_endpoints, load_endpoints

    eps = load_endpoints(
        endpoint_specs=args.endpoint,
        endpoints_json=args.endpoints_json,
        base_url=args.base_url,
        model=args.model,
        env_file=args.env_file,
        key_var=args.key_var,
        workers=args.workers_per_node,
    )
    if not eps:
        raise SystemExit("No student endpoints configured; pass --endpoint, --endpoints-json, or --base-url")

    probs = {json.loads(l)["synth_id"]: json.loads(l) for l in (args.out_dir / "scale_usable_decontam.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()}
    target_ids = interleave_tracks_50_50(probs, limit=args.limit)

    out_p = args.out_dir / "scale_student_65k_pass1.jsonl"
    done_ids = set()
    if out_p.exists():
        for ln in out_p.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                o = json.loads(ln)
                if o.get("ok") and o.get("finish_reason") in ("stop", "length"):
                    done_ids.add(o["synth_id"])
    todo = [probs[sid] for sid in target_ids if sid not in done_ids]
    worker_slots = interleave_endpoints(eps)
    print(f"[65k-screen] eps={[e.base_url for e in eps]} targets={len(target_ids)} todo={len(todo)} slots={len(worker_slots)}", flush=True)

    q: queue.Queue[dict[str, Any] | None] = queue.Queue()
    for pr in todo:
        q.put(pr)
    for _ in worker_slots:
        q.put(None)
    lock, stats, t0 = threading.Lock(), Counter(), time.monotonic()

    def worker(ep: Any) -> None:
        while True:
            pr = q.get()
            if pr is None:
                q.task_done()
                return
            res, err = None, None
            for att in range(2):
                try:
                    res = call_student_65k(ep.base_url, ep.api_key, ep.model, pr["problem_description"], args.reasoning_effort, args.wall_timeout)
                    err = None
                    break
                except Exception as e:
                    err = str(e)
                    time.sleep(3.0 * (att + 1))
            rec = {"synth_id": pr["synth_id"], "track": pr["track"], "endpoint": ep.base_url, "ok": res is not None, "error": err, **(res or {})}
            with lock:
                with out_p.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                stats["done"] += 1
                stats[f"fr_{rec.get('finish_reason')}"] += 1
                if stats["done"] % 25 == 0 or stats["done"] == len(todo):
                    rate = stats["done"] / max(time.monotonic() - t0, 1e-6)
                    print(f"[65k-screen] {stats['done']}/{len(todo)} stop={stats['fr_stop']} len={stats['fr_length']} none={stats['fr_None']} rate={rate:.2f}/s", flush=True)
            q.task_done()

    ts = [threading.Thread(target=worker, args=(ep,), daemon=True) for ep in worker_slots]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    print(f"[65k-screen] COMPLETE: {dict(stats)} elapsed={(time.monotonic()-t0)/60:.1f}m", flush=True)
    return 0


def _run_isolated(driver: bytes, timeout: float) -> tuple[int, bool]:
    with tempfile.TemporaryDirectory(prefix="scr65k_") as td:
        sp = Path(td) / "ev.py"
        sp.write_bytes(driver)
        env = os.environ.copy()
        env["MPLBACKEND"] = "Agg"
        env.setdefault("MPLCONFIGDIR", td)
        env["OMP_NUM_THREADS"] = "1"
        env["OPENBLAS_NUM_THREADS"] = "1"
        try:
            p = subprocess.run([sys.executable, str(sp)], cwd=td, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=timeout)
            return p.returncode, False
        except subprocess.TimeoutExpired:
            return -1, True


def run_eval(args: argparse.Namespace) -> int:
    probs = {json.loads(l)["synth_id"]: json.loads(l) for l in (args.out_dir / "scale_usable_decontam.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()}
    t_r = {json.loads(l)["synth_id"]: json.loads(l) for l in (args.out_dir / "scale_teacher_rollouts.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()}
    t_g = {json.loads(l)["synth_id"]: json.loads(l) for l in (args.out_dir / "scale_teacher_graded.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()}
    s_dedup: dict[str, dict[str, Any]] = {}
    for ln in (args.out_dir / "scale_student_65k_pass1.jsonl").read_text(encoding="utf-8").splitlines():
        if ln.strip():
            o = json.loads(ln)
            prev = s_dedup.get(o["synth_id"])
            if prev is None or (o.get("finish_reason") in ("stop", "length") and prev.get("finish_reason") not in ("stop", "length")):
                s_dedup[o["synth_id"]] = o
    rows = [s_dedup[k] for k in sorted(s_dedup) if k in probs]

    def ev_one(r: dict[str, Any]) -> dict[str, Any]:
        sid = r["synth_id"]
        pr = probs[sid]
        code = r.get("candidate_code") or extract_python_code(r.get("content") or "")
        fr = r.get("finish_reason")
        s_ctok = r.get("completion_tokens") or 0
        t_ctok = (t_r.get(sid) or {}).get("completion_tokens") or 0
        t_adm = bool((t_g.get(sid) or {}).get("admitted"))
        if fr not in ("stop", "length"):
            s_pass, status = None, "infra_error"
        elif not code.strip():
            s_pass, status = False, "length_trunc_no_code" if fr == "length" else "no_code"
        else:
            drv = (
                "__ns = {'__name__': 'candidate_solution'}\n"
                f"exec(compile({code!r}, 'cand.py', 'exec'), __ns)\n"
                f"exec(compile({pr['test_suite']!r}, 'tst.py', 'exec'), __ns)\n"
            ).encode("utf-8")
            rc, to = _run_isolated(drv, args.timeout)
            s_pass = (not to) and rc == 0
            status = "timeout" if to else ("passed" if rc == 0 else "failed")
        tier = classify_zpd_tier(s_pass, s_ctok, t_adm, t_ctok)
        return {
            "synth_id": sid,
            "track": pr["track"],
            "student_finish_reason": fr,
            "student_pass": s_pass,
            "student_status": status,
            "student_completion_tokens": s_ctok,
            "teacher_admitted": t_adm,
            "teacher_completion_tokens": t_ctok,
            "tier": tier,
        }

    out_rows = []
    with ThreadPoolExecutor(max_workers=args.jobs) as ex:
        for fut in as_completed([ex.submit(ev_one, r) for r in rows]):
            out_rows.append(fut.result())
    out_rows.sort(key=lambda x: x["synth_id"])
    with (args.out_dir / "scale_student_65k_graded.jsonl").open("w", encoding="utf-8") as f:
        for x in out_rows:
            f.write(json.dumps(x, ensure_ascii=False) + "\n")

    valid = [x for x in out_rows if x["student_pass"] is not None]
    s_toks = [x["student_completion_tokens"] for x in valid if x["student_completion_tokens"] > 0]
    t_toks = [x["teacher_completion_tokens"] for x in valid if x["teacher_completion_tokens"] > 0]
    summary = {
        "evaluated": len(out_rows),
        "valid_evals": len(valid),
        "student_fail_rate_pct": round(sum(1 for x in valid if not x["student_pass"]) / max(len(valid), 1) * 100, 1),
        "tiers": dict(Counter(x["tier"] for x in out_rows)),
        "student_p50_tok": int(statistics.median(s_toks)) if s_toks else 0,
        "teacher_p50_tok": int(statistics.median(t_toks)) if t_toks else 0,
    }
    (args.out_dir / "scale_student_65k_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Official 65K unbiased 4-bucket ZPD screening for Track B.")
    p.add_argument("--mode", required=True, choices=["infer", "eval"])
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--endpoint", action="append", default=[], help="Endpoint spec [label=]base_url|model[|key_env[|workers]]")
    p.add_argument("--endpoints-json", type=Path, default=None)
    p.add_argument("--base-url", type=str, default=os.environ.get("STUDENT_BASE_URL") or "http://127.0.0.1:8000/v1")
    p.add_argument("--model", type=str, default=os.environ.get("STUDENT_MODEL") or "student-thinking-model")
    p.add_argument("--env-file", type=Path, default=None)
    p.add_argument("--key-var", type=str, default="STUDENT_API_KEY")
    p.add_argument("--workers-per-node", type=int, default=20)
    p.add_argument("--reasoning-effort", type=str, default="medium")
    p.add_argument("--wall-timeout", type=float, default=1200.0)
    p.add_argument("--limit", type=int, default=360)
    p.add_argument("--jobs", type=int, default=24)
    p.add_argument("--timeout", type=float, default=12.0)
    args = p.parse_args(argv)
    return run_infer(args) if args.mode == "infer" else run_eval(args)


if __name__ == "__main__":
    sys.exit(main())
