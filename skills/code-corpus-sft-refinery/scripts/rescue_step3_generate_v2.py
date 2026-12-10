#!/usr/bin/env python3
"""Stage 7B · Step 3: Arm A v2 Closed-Book Generation & Brand-Leak Zero-Hint Resampling.

Modes:
  --mode arm-a-v2       : Closed-book generation on target student endpoint using 100% production System Prompt +
                          neutralized declarative specifications + mixed-effort Pass@4 [low(0.4), low(0.6), medium(0.4), medium(0.6)].
  --mode brand-resample : Zero-hint clean resampling of brand-leak-blocked teacher trajectories (up to 3 attempts,
                          stopping immediately upon clean stop + runnable code + zero brand keywords).
"""

from __future__ import annotations

import argparse
from collections import Counter
import json
import os
from pathlib import Path
import queue
import re
import sys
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

BRAND_LEAK_RE = re.compile(
    r"\b(?:deepseek|openai|chatgpt|anthropic|claude|kimi|moonshot|stepfun|gemini)\b|(?:深度求索|月之暗面)",
    re.I,
)


def build_arm_a_v2_prompt(problem_description: str, spec_bullets: list[str]) -> str:
    bullet_lines = "\n".join(f"- {b}" for b in spec_bullets)
    return (
        f"{problem_description.rstrip()}\n\n"
        f"### Technical & Mathematical Specifications\n"
        f"{bullet_lines}\n"
    )


def call_openai_sse(
    base_url: str,
    api_key: str,
    model: str,
    user_prompt: str,
    temperature: float,
    reasoning_effort: str,
    max_tokens: int,
    chunk_timeout: float,
    wall_timeout: float,
    enable_thinking_kwarg: bool = True,
) -> dict[str, Any]:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from distill_teacher_sse import extract_python_code
    from sweep_student_sse import open_http_connection

    u = urllib.parse.urlparse(base_url.rstrip("/") + "/chat/completions")
    payload: dict[str, Any] = {
        "model": model,
        "messages": [
            {"role": "system", "content": CLEAN_PROD_SYSTEM},
            {"role": "user", "content": user_prompt},
        ],
        "max_tokens": max_tokens,
        "temperature": temperature,
        "top_p": 0.95,
        "reasoning_effort": reasoning_effort,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    if enable_thinking_kwarg:
        payload["top_k"] = 20
        payload["chat_template_kwargs"] = {"enable_thinking": True}

    conn = open_http_connection(u, chunk_timeout)
    t0 = time.monotonic()
    rc_parts: list[str] = []
    c_parts: list[str] = []
    usage: dict[str, Any] = {}
    finish_reason = None
    try:
        conn.request(
            "POST",
            u.path,
            body=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            headers={"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"},
        )
        resp = conn.getresponse()
        if resp.status != 200:
            raise RuntimeError(f"HTTP {resp.status}: {resp.read().decode('utf-8','replace')[:240]}")
        for raw_ln in resp:
            if time.monotonic() - t0 > wall_timeout:
                raise TimeoutError(f"wall_timeout ({wall_timeout}s)")
            ln = raw_ln.decode("utf-8", "replace").strip()
            if not ln.startswith("data:"):
                continue
            ds = ln[5:].strip()
            if ds == "[DONE]":
                break
            try:
                chunk = json.loads(ds)
            except json.JSONDecodeError:
                continue
            if chunk.get("usage"):
                usage = chunk["usage"]
            ch = (chunk.get("choices") or [{}])[0]
            if ch.get("finish_reason"):
                finish_reason = ch["finish_reason"]
            delta = ch.get("delta") or {}
            if delta.get("reasoning_content"):
                rc_parts.append(str(delta["reasoning_content"]))
            elif delta.get("reasoning"):
                rc_parts.append(str(delta["reasoning"]))
            if delta.get("content"):
                c_parts.append(str(delta["content"]))
    finally:
        conn.close()

    rc, ct = "".join(rc_parts), "".join(c_parts)
    code, code_ext = extract_python_code(ct)
    comp_d = usage.get("completion_tokens_details") or {}
    return {
        "finish_reason": finish_reason,
        "reasoning_content": rc,
        "content": ct,
        "candidate_code": code,
        "code_extraction": code_ext,
        "prompt_tokens": usage.get("prompt_tokens"),
        "completion_tokens": usage.get("completion_tokens"),
        "reasoning_tokens": comp_d.get("reasoning_tokens") or (len(rc) // 4),
        "elapsed_sec": round(time.monotonic() - t0, 2),
    }


def run_arm_a_v2(args: argparse.Namespace) -> int:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from sweep_student_sse import resolve_secret_from_env

    base_url = args.base_url or os.environ.get("STUDENT_BASE_URL") or "http://127.0.0.1:8000/v1"
    model = args.model or os.environ.get("STUDENT_MODEL") or "student-thinking-model"
    api_key = resolve_secret_from_env(args.env_file, args.api_key_env, "EMPTY")

    seeds = [json.loads(l) for l in args.seeds_jsonl.read_text(encoding="utf-8").splitlines() if l.strip()]
    specs = {json.loads(l)["problem_id"]: json.loads(l) for l in args.specs_jsonl.read_text(encoding="utf-8").splitlines() if l.strip()}
    schedule = [(0, "low", 0.4), (1, "low", 0.6), (2, "medium", 0.4), (3, "medium", 0.6)]

    args.out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    done: set[tuple[str, int]] = set()
    if args.out_jsonl.exists():
        for l in args.out_jsonl.read_text(encoding="utf-8").splitlines():
            if l.strip():
                o = json.loads(l)
                if o.get("ok"):
                    done.add((o["problem_id"], o["sample_idx"]))

    jobs = []
    for s in seeds:
        pid = s["problem_id"]
        sp = specs.get(pid)
        if not sp or sp.get("route") == "quarantine":
            continue
        prompt = build_arm_a_v2_prompt(s["problem_description"], sp.get("spec_bullets") or [])
        for sidx, eff, temp in schedule:
            if (pid, sidx) not in done:
                jobs.append({
                    "problem_id": pid,
                    "domain": s.get("domain"),
                    "route": sp.get("route"),
                    "sample_idx": sidx,
                    "reasoning_effort": eff,
                    "temperature": temp,
                    "prompt": prompt,
                })

    print(f"[arm-a-v2] endpoint={base_url} model={model} jobs={len(jobs)} workers={args.workers}", flush=True)
    q: queue.Queue[dict[str, Any] | None] = queue.Queue()
    for j in jobs:
        q.put(j)
    for _ in range(args.workers):
        q.put(None)

    lock = threading.Lock()
    stats = Counter()
    t0 = time.monotonic()

    def worker() -> None:
        while True:
            j = q.get()
            if j is None:
                q.task_done()
                return
            res, err = None, None
            for att in range(3):
                try:
                    res = call_openai_sse(
                        base_url,
                        api_key,
                        model,
                        j["prompt"],
                        j["temperature"],
                        j["reasoning_effort"],
                        args.max_tokens,
                        180.0,
                        args.wall_timeout,
                        enable_thinking_kwarg=True,
                    )
                    err = None
                    break
                except Exception as e:
                    err = str(e)
                    time.sleep(2.0 * (att + 1))
            rec = {
                "arm": "arm_a_v2_neutral",
                "problem_id": j["problem_id"],
                "domain": j["domain"],
                "route": j["route"],
                "sample_idx": j["sample_idx"],
                "reasoning_effort": j["reasoning_effort"],
                "temperature": j["temperature"],
                "ok": res is not None,
                "error": err,
                **(res or {}),
            }
            with lock:
                with args.out_jsonl.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                stats["done"] += 1
                stats[f"fr:{rec.get('finish_reason')}"] += 1
                if stats["done"] % 16 == 0 or stats["done"] == len(jobs):
                    print(
                        f"[arm-a-v2] {stats['done']}/{len(jobs)} fr_stop={stats['fr:stop']} "
                        f"fr_len={stats['fr:length']} fr_none={stats['fr:None']} elapsed={time.monotonic()-t0:.1f}s",
                        flush=True,
                    )
            q.task_done()

    ts = [threading.Thread(target=worker, daemon=True) for _ in range(args.workers)]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    print(f"[arm-a-v2] COMPLETE: {dict(stats)}", flush=True)
    return 0


def run_brand_resample(args: argparse.Namespace) -> int:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from sweep_student_sse import resolve_secret_from_env

    base_url = args.base_url or os.environ.get("TEACHER_BASE_URL") or os.environ.get("LLM_BASE_URL") or "http://127.0.0.1:8000/v1"
    model = args.model or os.environ.get("TEACHER_MODEL") or "strong-teacher-model"
    api_key = resolve_secret_from_env(args.env_file, args.api_key_env, "EMPTY")

    rows = [json.loads(l) for l in args.input_jsonl.read_text(encoding="utf-8").splitlines() if l.strip()]
    args.out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if args.out_jsonl.exists():
        for l in args.out_jsonl.read_text(encoding="utf-8").splitlines():
            if l.strip():
                o = json.loads(l)
                if o.get("clean_resampled_ok"):
                    done.add(o["problem_id"])
    todo = [r for r in rows if r["problem_id"] not in done]
    print(f"[brand-resample] total={len(rows)} todo={len(todo)} workers={args.workers}", flush=True)

    q: queue.Queue[dict[str, Any] | None] = queue.Queue()
    for r in todo:
        q.put(r)
    for _ in range(args.workers):
        q.put(None)

    lock = threading.Lock()
    stats = Counter()
    t0 = time.monotonic()

    def worker() -> None:
        while True:
            r = q.get()
            if r is None:
                q.task_done()
                return
            best, bhits, used = None, [], 0
            for att in range(1, 4):
                used = att
                res = None
                for net in range(3):
                    try:
                        res = call_openai_sse(
                            base_url,
                            api_key,
                            model,
                            r["problem_description"],
                            1.0,
                            "high",
                            args.max_tokens,
                            180.0,
                            args.wall_timeout,
                            enable_thinking_kwarg=False,
                        )
                        break
                    except Exception:
                        time.sleep(2.5 * (net + 1))
                if not res:
                    continue
                best = res
                bhits = sorted(set(m.group(0) for m in BRAND_LEAK_RE.finditer((res["reasoning_content"] or "") + "\n" + (res["content"] or ""))))
                if res["finish_reason"] == "stop" and (res["candidate_code"] or "").strip() and not bhits:
                    break
                if bhits:
                    with lock:
                        stats["brand_retries"] += 1
            ok = bool(best and best["finish_reason"] == "stop" and (best["candidate_code"] or "").strip() and not bhits)
            out_rec = {
                "problem_id": r["problem_id"],
                "line_number": r.get("line_number"),
                "row_number": r.get("row_number"),
                "problem_description": r["problem_description"],
                "attempts_used": used,
                "brand_hits": bhits,
                "clean_resampled_ok": ok,
                **(best or {}),
            }
            with lock:
                with args.out_jsonl.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(out_rec, ensure_ascii=False) + "\n")
                stats["done"] += 1
                stats["clean_ok" if ok else "failed"] += 1
                if stats["done"] % 10 == 0 or stats["done"] == len(todo):
                    print(
                        f"[brand-resample] {stats['done']}/{len(todo)} clean_ok={stats['clean_ok']} "
                        f"retries={stats['brand_retries']} elapsed={time.monotonic()-t0:.1f}s",
                        flush=True,
                    )
            q.task_done()

    ts = [threading.Thread(target=worker, daemon=True) for _ in range(args.workers)]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    print(f"[brand-resample] COMPLETE: {dict(stats)}", flush=True)
    return 0


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode", required=True, choices=["arm-a-v2", "brand-resample"])
    p.add_argument("--seeds-jsonl", type=Path, help="Clean seeds JSONL (arm-a-v2)")
    p.add_argument("--specs-jsonl", type=Path, help="Step 2 neutral specs JSONL (arm-a-v2)")
    p.add_argument("--input-jsonl", type=Path, help="Brand-leak recoverable JSONL (brand-resample)")
    p.add_argument("--out-jsonl", type=Path, required=True)
    p.add_argument("--base-url", default="")
    p.add_argument("--model", default="")
    p.add_argument("--api-key-env", default="LLM_API_KEY")
    p.add_argument("--env-file", type=Path, default=None)
    p.add_argument("--workers", type=int, default=20)
    p.add_argument("--max-tokens", type=int, default=32768)
    p.add_argument("--wall-timeout", type=float, default=600.0)
    args = p.parse_args()
    if args.mode == "arm-a-v2":
        if not (args.seeds_jsonl and args.specs_jsonl):
            p.error("--mode arm-a-v2 requires --seeds-jsonl and --specs-jsonl")
        return run_arm_a_v2(args)
    if not args.input_jsonl:
        p.error("--mode brand-resample requires --input-jsonl")
    return run_brand_resample(args)


if __name__ == "__main__":
    sys.exit(main())
