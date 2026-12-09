#!/usr/bin/env python3
"""Stage 5: High-concurrency multi-model toxic-problem screener & cross-model rescuer.

Supports any OpenAI-compatible `/v1/chat/completions` or `/v1/responses` endpoint via CLI flags / env vars:
  - `thinking_disabled` / `enable_thinking_false` / `reasoning_none` for high-throughput zero-think screening
  - `low` / `medium` reasoning effort for deep spot audits
  - Strict zero-fallback abort on HTTP 401/402/403, compact prompt retry on HTTP 400, 429 exponential backoff.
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

sys.path.insert(0, str(Path(__file__).resolve().parent))
from sweep_student_sse import open_http_connection, resolve_secret_from_env

SYSTEM_PROMPT_V1 = """You are a senior scientific-computing benchmark auditor.
You will inspect ONE synthetic programming problem (`Problem Description`), its `Reference Label` code + execution output, and a candidate model's code + execution output + previous judge verdict.

Classify accurately into:
1. `PROBLEM_OR_LABEL_NOISE` ("toxic" problem or reference label):
   - Problem statement has internal contradictions, impossible specs, broken worked examples, or missing critical definitions; OR
   - Reference Label has genuine physics/math/algorithm/code bugs (wrong sign, NaN/Inf/overflow, conservation violation, swallowed exceptions, contradicts problem).
2. `JUDGE_FALSE_NEGATIVE`:
   - Problem is clean and well-posed, AND candidate is mathematically/algorithmically correct (exit code 0), but the previous automated judge wrongly penalized it (e.g. regex matched prose words as missing symbols, different synthetic demo params/seeds, or equivalent formulation).
3. `SANDBOX_ENV_API_DRIFT`:
   - Problem is clean and candidate algorithm is sound, but failed solely due to sandbox env / API deprecation (e.g. NumPy 2.0 `np.trapz`) or transient concurrency timeout.
4. `TRUE_STUDENT_CAPABILITY_GAP`:
   - Problem is clean & well-posed, AND candidate has a genuine bug/shortcoming (runtime crash, bad self-assert, unvectorized timeout, wrong formula/sign/axis/logic).

CRITICAL RULES:
- DO NOT blindly assume Reference Label is correct! Verify physics/math signs, equations, and stdout sanity independently.
- DO NOT blindly trust `missing_required_symbols`! Only treat a symbol as required if `Problem Description` explicitly mandates that exact Python identifier.
- If BOTH problem/label is seriously broken AND candidate works around or follows the problem reasonably, classify as `PROBLEM_OR_LABEL_NOISE`.

Return ONLY a valid JSON object with EXACTLY these keys:
{
  "overall_bucket": "TRUE_STUDENT_CAPABILITY_GAP" | "PROBLEM_OR_LABEL_NOISE" | "JUDGE_FALSE_NEGATIVE" | "SANDBOX_ENV_API_DRIFT",
  "problem_quality": "clean" | "ambiguous_or_underspecified" | "broken_or_contradictory",
  "label_quality": "correct" | "minor_issue" | "buggy_or_contradicts_problem",
  "candidate_actually_wrong": true | false,
  "keep_for_sft_teacher": true | false,
  "toxic_tags": ["short tags or none"],
  "brief_reason": "1-2 concise sentences citing specific formula/code/output evidence."
}
"""

SYSTEM_PROMPT_V2 = SYSTEM_PROMPT_V1.replace(
    "- If BOTH problem/label is seriously broken AND candidate works around or follows the problem reasonably, classify as `PROBLEM_OR_LABEL_NOISE`.",
    "- **INDEPENDENT 3-AXIS AUDIT**: Evaluate `problem_quality`, `label_quality`, and `candidate_actually_wrong` INDEPENDENTLY! "
    "Do NOT let a bug in `Reference Label` stop you from checking the candidate. "
    "If `problem_quality == 'clean'` AND the candidate has a genuine bug (`candidate_actually_wrong == true`), set `overall_bucket = 'TRUE_STUDENT_CAPABILITY_GAP'` AND `keep_for_sft_teacher = true` even if `label_quality == 'buggy_or_contradicts_problem'`.",
)


def build_user_prompt(rec: dict[str, Any], compact: bool = False) -> str:
    p_lim = 12000 if compact else 18000
    l_lim = 10000 if compact else 20000
    c_lim = 12000 if compact else 24000
    pdesc = (rec.get("problem_description") or "")[:p_lim]
    lcode = (rec.get("label_code") or "")[:l_lim]
    lout = (rec.get("label_stdout") or "")[:2500]
    lerr = (rec.get("label_stderr") or "")[:1200]
    ccode = (rec.get("candidate_code") or rec.get("student_code") or rec.get("qwen_code") or "")[:c_lim]
    cout = (rec.get("candidate_stdout") or rec.get("student_stdout") or rec.get("qwen_stdout") or "")[:2500]
    cerr = (rec.get("candidate_stderr") or rec.get("student_stderr") or rec.get("qwen_stderr") or "")[:1800]
    exec_st = rec.get("candidate_exec_status") or rec.get("student_exec_status") or rec.get("qwen_exec_status")
    exc_tp = rec.get("candidate_exc_type") or rec.get("student_exc_type") or rec.get("qwen_exc_type")
    return (
        f"### Problem ID: {rec.get('problem_id')}\n\n"
        f"## Problem Description\n{pdesc}\n\n"
        f"## Previous Automated Verdict\n"
        f"- exec_status: {exec_st} (exc_type: {exc_tp})\n"
        f"- verdict_category: {rec.get('verdict_category')}\n"
        f"- required_symbols_extracted: {rec.get('required_symbols') or []}\n"
        f"- missing_required_symbols_flagged: {rec.get('missing_required_symbols') or []}\n"
        f"- previous_judge_reason: {(rec.get('judge_reason') or '')[:1000]}\n\n"
        f"## Reference Label Solution ({len(rec.get('label_code') or '')} chars)\n```python\n{lcode}\n```\n"
        f"### Reference Label Stdout\n```\n{lout or '(empty)'}\n```\n"
        + (f"### Reference Label Stderr\n```\n{lerr}\n```\n" if lerr else "")
        + f"\n## Candidate Solution ({len(ccode)} chars)\n```python\n{ccode}\n```\n"
        f"### Candidate Stdout\n```\n{cout or '(empty)'}\n```\n"
        + (f"### Candidate Stderr\n```\n{cerr}\n```\n" if cerr else "")
        + "\nAudit this case now and return ONLY the JSON object."
    )


def parse_json_obj(raw: str) -> dict[str, Any] | None:
    s = (raw or "").strip()
    if not s:
        return None
    m = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", s, re.S)
    if m:
        s = m.group(1)
    try:
        obj = json.loads(s)
        if isinstance(obj, dict):
            return obj
    except Exception:
        pass
    i, j = s.find("{"), s.rfind("}")
    if i != -1 and j > i:
        try:
            obj = json.loads(s[i : j + 1])
            if isinstance(obj, dict):
                return obj
        except Exception:
            pass
    return None


def call_chat_completions(
    base_url: str,
    api_key: str,
    model: str,
    system_prompt: str,
    user_prompt: str,
    *,
    thinking_mode: str = "thinking_disabled",
    timeout: float = 90.0,
) -> dict[str, Any]:
    u = urllib.parse.urlparse(f"{base_url.rstrip('/')}/chat/completions")
    is_nothink = thinking_mode in ("thinking_disabled", "enable_thinking_false", "none")
    payload: dict[str, Any] = {
        "model": model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "max_tokens": 768 if is_nothink else 3072,
    }
    if thinking_mode == "thinking_disabled":
        payload["temperature"] = 0.0
        payload["thinking"] = {"type": "disabled"}
        payload["response_format"] = {"type": "json_object"}
    elif thinking_mode == "enable_thinking_false":
        payload["temperature"] = 0.0
        payload["chat_template_kwargs"] = {"enable_thinking": False}
        payload["response_format"] = {"type": "json_object"}
    elif thinking_mode == "none":
        payload["temperature"] = 0.0
        payload["response_format"] = {"type": "json_object"}
    else:
        payload["temperature"] = 0.6
        payload["reasoning_effort"] = thinking_mode

    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    conn = open_http_connection(u, timeout)
    t0 = time.monotonic()
    try:
        conn.request("POST", u.path, body=body, headers={"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"})
        resp = conn.getresponse()
        raw = resp.read().decode("utf-8", errors="replace")
        dt = time.monotonic() - t0
    finally:
        conn.close()

    if resp.status in (401, 402, 403):
        raise PermissionError(f"FATAL HTTP {resp.status}: {raw[:300]}")
    if resp.status == 400:
        raise ValueError(f"HTTP 400: {raw[:300]}")
    if resp.status != 200:
        raise RuntimeError(f"HTTP {resp.status}: {raw[:300]}")

    data = json.loads(raw)
    msg = ((data.get("choices") or [{}])[0]).get("message") or {}
    content = msg.get("content") or ""
    usage = data.get("usage") or {}
    return {
        "server_model": data.get("model"),
        "latency_s": round(dt, 3),
        "usage": {
            "input_tokens": usage.get("prompt_tokens"),
            "output_tokens": usage.get("completion_tokens"),
            "reasoning_tokens": (usage.get("completion_tokens_details") or {}).get("reasoning_tokens", 0),
        },
        "raw_text": content,
        "parsed": parse_json_obj(content),
    }


def call_responses_api(
    base_url: str,
    api_key: str,
    model: str,
    system_prompt: str,
    user_prompt: str,
    *,
    effort: str = "none",
    timeout: float = 65.0,
) -> dict[str, Any]:
    u = urllib.parse.urlparse(f"{base_url.rstrip('/')}/responses")
    payload: dict[str, Any] = {
        "model": model,
        "input": [{"role": "user", "content": system_prompt + "\n\n---\n\n" + user_prompt}],
        "reasoning": {"effort": effort},
        "max_output_tokens": 1024 if effort == "none" else 2048,
    }
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    conn = open_http_connection(u, timeout)
    t0 = time.monotonic()
    try:
        conn.request("POST", u.path, body=body, headers={"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"})
        resp = conn.getresponse()
        raw = resp.read().decode("utf-8", errors="replace")
        dt = time.monotonic() - t0
    finally:
        conn.close()

    if resp.status in (401, 402, 403):
        raise PermissionError(f"FATAL HTTP {resp.status}: {raw[:300]}")
    if resp.status == 400:
        raise ValueError(f"HTTP 400: {raw[:300]}")
    if resp.status != 200:
        raise RuntimeError(f"HTTP {resp.status}: {raw[:300]}")

    data = json.loads(raw)
    texts = [
        c["text"]
        for item in (data.get("output") or [])
        if item.get("type") == "message"
        for c in (item.get("content") or [])
        if c.get("type") in ("output_text", "text") and c.get("text")
    ]
    content = "\n".join(texts).strip()
    usage = data.get("usage") or {}
    return {
        "server_model": data.get("model"),
        "response_id": data.get("id"),
        "status": data.get("status"),
        "latency_s": round(dt, 3),
        "usage": {
            "input_tokens": usage.get("input_tokens"),
            "output_tokens": usage.get("output_tokens"),
            "reasoning_tokens": (usage.get("output_tokens_details") or {}).get("reasoning_tokens", 0),
            "cached_tokens": (usage.get("input_tokens_details") or {}).get("cached_tokens", 0),
        },
        "raw_text": content,
        "parsed": parse_json_obj(content),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", choices=["chat_completions", "responses"], default="chat_completions")
    parser.add_argument("--base-url", default=os.environ.get("LLM_BASE_URL") or "http://127.0.0.1:8000/v1")
    parser.add_argument("--model", required=True, help="Screener model ID (e.g., deepseek-v4.1-flash-1017, kimi-k3.1-pro, gpt-6.2-astra)")
    parser.add_argument("--thinking-mode", choices=["thinking_disabled", "enable_thinking_false", "none", "low", "medium", "high"], default="thinking_disabled")
    parser.add_argument("--prompt-version", choices=["v1", "v2"], default="v2")
    parser.add_argument("--wrong-jsonl", type=Path, required=True)
    parser.add_argument("--id-filter-json", type=Path, default=None, help="Optional JSON list of problem_ids to audit")
    parser.add_argument("--out-jsonl", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=32)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--max-retries", type=int, default=5)
    parser.add_argument("--env-file", type=Path, default=None)
    parser.add_argument("--key-var", default="LLM_API_KEY")
    args = parser.parse_args()

    api_key = resolve_secret_from_env(args.env_file, args.key_var, "EMPTY")
    sys_prompt = SYSTEM_PROMPT_V1 if args.prompt_version == "v1" else SYSTEM_PROMPT_V2

    allow_ids: set[str] | None = None
    if args.id_filter_json:
        items = json.loads(args.id_filter_json.read_text(encoding="utf-8"))
        allow_ids = {str(x["problem_id"] if isinstance(x, dict) else x) for x in items}

    done_ids: set[str] = set()
    if args.out_jsonl.exists():
        with args.out_jsonl.open("r", encoding="utf-8") as f:
            for ln in f:
                if not ln.strip():
                    continue
                try:
                    o = json.loads(ln)
                    if o.get("ok") and o.get("parsed"):
                        done_ids.add(str(o["problem_id"]))
                except Exception:
                    pass

    records: list[dict[str, Any]] = []
    with args.wrong_jsonl.open("r", encoding="utf-8") as f:
        for ln in f:
            if not ln.strip():
                continue
            o = json.loads(ln)
            pid = str(o["problem_id"])
            if allow_ids is not None and pid not in allow_ids:
                continue
            if pid in done_ids:
                continue
            records.append(o)
            if args.limit and len(records) >= args.limit:
                break

    args.out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    print(f"[{args.model}:{args.thinking_mode}] target={len(records)} (resumed={len(done_ids)}) workers={args.workers}", flush=True)
    if not records:
        return 0

    q: queue.Queue[dict[str, Any] | None] = queue.Queue()
    for r in records:
        q.put(r)
    for _ in range(args.workers):
        q.put(None)

    lock = threading.Lock()
    stop_event = threading.Event()
    stats = Counter()
    t0 = time.monotonic()
    out_f = args.out_jsonl.open("a", encoding="utf-8")

    def worker() -> None:
        while not stop_event.is_set():
            rec = q.get()
            if rec is None:
                q.task_done()
                return
            pid = str(rec["problem_id"])
            prompt = build_user_prompt(rec, compact=False)
            compact_used = False
            res_row: dict[str, Any] = {"problem_id": pid, "requested_model": args.model, "thinking_mode": args.thinking_mode, "ok": False}
            for attempt in range(1, args.max_retries + 1):
                if stop_event.is_set():
                    break
                try:
                    if args.protocol == "responses":
                        effort = args.thinking_mode if args.thinking_mode in ("none", "low", "medium", "high") else "none"
                        r = call_responses_api(args.base_url, api_key, args.model, sys_prompt, prompt, effort=effort)
                    else:
                        r = call_chat_completions(args.base_url, api_key, args.model, sys_prompt, prompt, thinking_mode=args.thinking_mode)
                    res_row.update(r)
                    res_row["ok"] = bool(r.get("parsed"))
                    if res_row["ok"]:
                        break
                    if attempt < args.max_retries:
                        time.sleep(1.0 * attempt)
                except PermissionError as e:
                    res_row["error"] = str(e)
                    stop_event.set()
                    with lock:
                        stats["fatal_auth_or_quota"] += 1
                    print(f"[{args.model}] ABORTING on {pid}: {e}", file=sys.stderr, flush=True)
                    break
                except ValueError as e:
                    res_row["error"] = str(e)
                    if not compact_used:
                        compact_used = True
                        prompt = build_user_prompt(rec, compact=True)
                        time.sleep(0.5)
                        continue
                    break
                except Exception as e:
                    res_row["error"] = str(e)
                    if attempt < args.max_retries:
                        is_429 = "HTTP 429" in str(e)
                        backoff = min(45.0, (3.0 * (2 ** (attempt - 1))) if is_429 else (1.5 ** attempt))
                        time.sleep(backoff)
            with lock:
                out_f.write(json.dumps(res_row, ensure_ascii=False) + "\n")
                out_f.flush()
                stats["done"] += 1
                if res_row.get("ok"):
                    stats["ok"] += 1
                    stats[f"bucket:{(res_row.get('parsed') or {}).get('overall_bucket') or 'other'}"] += 1
                else:
                    stats["fail"] += 1
                step_log = 100 if len(records) > 200 else 20
                if stats["done"] % step_log == 0 or stats["done"] == len(records):
                    dt = time.monotonic() - t0
                    rate = stats["done"] / max(dt, 0.01)
                    eta = (len(records) - stats["done"]) / max(rate, 0.01)
                    print(f"[{args.model}] {stats['done']}/{len(records)} ok={stats['ok']} fail={stats['fail']} rate={rate:.2f} req/s elapsed={dt:.1f}s eta={eta:.0f}s", flush=True)
            q.task_done()

    threads = [threading.Thread(target=worker, daemon=True) for _ in range(args.workers)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    out_f.close()
    print(f"[{args.model}] FINISHED in {time.monotonic()-t0:.1f}s | {dict(stats)}", flush=True)
    return 1 if stats["fatal_auth_or_quota"] > 0 else 0


if __name__ == "__main__":
    sys.exit(main())
