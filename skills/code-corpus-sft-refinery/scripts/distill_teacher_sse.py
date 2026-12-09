#!/usr/bin/env python3
"""Stage 6: High-concurrency SSE streaming teacher solver for Thinking SFT distillation.

- Connects to any OpenAI-compatible `/v1/chat/completions` endpoint (with zero-cost `/v1/models` preflight).
- Feeds ONLY clean problem_description (optional --strip-preamble removes synthetic generator preambles before
  `## Problem Description`); ZERO reference-label or student-attempt leakage.
- Captures complete reasoning_content + content + extracted code + token usage for SFT training.
"""

from __future__ import annotations

import argparse
from collections import Counter
import http.client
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

DEFAULT_API_BASE = "http://127.0.0.1:8000/v1"
FENCE_RE = re.compile(r"^( {0,3})(`{3,}|~{3,})(.*)$")
PYTHON_TAGS = {"python", "python3", "py"}
PREAMBLE_ANCHOR_RE = re.compile(r"(?:^|\n)(#{1,4}\s*\[?\s*Problem Description\s*\]?)", re.I)

SYSTEM_PROMPT = (
    "You are an expert scientific programmer in Python 3. "
    "Read the problem carefully and implement a complete, accurate, self-contained, runnable Python 3 solution. "
    "Put your final executable Python code inside a single ```python ... ``` code block, "
    "including all required imports, functions/classes with exact requested names and signatures, "
    "and any runnable demonstration or verification requested by the problem. "
    "Do not require interactive stdin input() or external files that are not created by the script itself."
)


def strip_synthetic_preamble(text: str) -> str:
    """Strip generator chatter before `## Problem Description` if present."""
    if not text:
        return ""
    m = PREAMBLE_ANCHOR_RE.search(text)
    if m and m.start() > 0:
        head = text[: m.start()].lower()
        if any(k in head for k in ("let's craft", "provided snippet", "given snippet", "inspired by", "here's a problem", "here is a problem")):
            return text[m.start() :].lstrip("\n")
    return text


def extract_python_code(text: str) -> tuple[str | None, str]:
    if not text:
        return None, "empty_content"
    blocks: list[tuple[bool, str]] = []
    fence: tuple[str, int, bool] | None = None
    cur: list[str] = []
    for raw_line in text.splitlines(keepends=True):
        line = raw_line.rstrip("\r\n")
        if fence is not None:
            marker, indent, is_py = fence
            trimmed = line.lstrip(" ")
            closing = trimmed.rstrip(" \t")
            if len(line) - len(trimmed) <= 3 and closing.startswith(marker) and not closing.strip(marker[0]):
                blocks.append((is_py, "".join(cur)))
                fence = None
                cur = []
            else:
                leading = len(raw_line) - len(raw_line.lstrip(" "))
                cur.append(raw_line[min(indent, leading) :])
            continue
        m = FENCE_RE.fullmatch(line)
        if m:
            indent, marker, info = m.groups()
            if marker[0] == "`" and "`" in info:
                continue
            words = info.lower().split()
            fence = (marker, len(indent), bool(words and words[0] in PYTHON_TAGS))
            cur = []
    py_blocks = [b for is_py, b in blocks if is_py and b.strip()]
    if fence is not None and fence[2]:
        return (max(py_blocks, key=len), "prior_python_block_before_unclosed") if py_blocks else (None, "unclosed_python_fence")
    if len(py_blocks) == 1:
        return py_blocks[0], "single_python_block"
    if len(py_blocks) > 1:
        return max(py_blocks, key=len), "longest_of_multiple_python_blocks"
    any_blocks = [b for _, b in blocks if b.strip()]
    if len(any_blocks) == 1:
        return any_blocks[0], "untagged_code_block"
    return None, "no_python_block"


def load_key(env_path: Path | None, var_name: str = "LLM_API_KEY") -> str:
    if env_path is not None and env_path.expanduser().is_file():
        txt = env_path.expanduser().read_text(encoding="utf-8")
        m = re.search(rf"^\s*(?:export\s+)?{var_name}\s*=\s*['\"]?([^'\"\s#]+)", txt, re.M)
        if m:
            return m.group(1)
    if os.environ.get(var_name):
        return os.environ[var_name]
    if env_path is not None:
        raise RuntimeError(f"{var_name} not found in {env_path} or environment")
    return "EMPTY"


def _open_conn(parsed_url: urllib.parse.ParseResult, timeout: float) -> http.client.HTTPConnection:
    if parsed_url.scheme == "https":
        return http.client.HTTPSConnection(parsed_url.hostname, parsed_url.port or 443, timeout=timeout)
    return http.client.HTTPConnection(parsed_url.hostname, parsed_url.port or 80, timeout=timeout)


def preflight_models(base_url: str, api_key: str) -> list[str]:
    u = urllib.parse.urlparse(f"{base_url.rstrip('/')}/models")
    conn = _open_conn(u, 15.0)
    try:
        conn.request("GET", u.path, headers={"Authorization": f"Bearer {api_key}"})
        resp = conn.getresponse()
        raw = resp.read().decode("utf-8", errors="replace")
        if resp.status != 200:
            raise PermissionError(f"Preflight GET /models failed HTTP {resp.status}: {raw[:300]}")
        return [str(m.get("id") or "") for m in (json.loads(raw).get("data") or [])]
    finally:
        conn.close()


def call_teacher_stream(
    base_url: str,
    api_key: str,
    model_id: str,
    problem_desc: str,
    reasoning_effort: str,
    max_tokens: int,
    temperature: float,
    top_p: float,
    chunk_timeout: float = 120.0,
    wall_timeout: float = 600.0,
) -> dict[str, Any]:
    u = urllib.parse.urlparse(f"{base_url.rstrip('/')}/chat/completions")
    payload: dict[str, Any] = {
        "model": model_id,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": problem_desc},
        ],
        "reasoning_effort": reasoning_effort,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "top_p": top_p,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    conn = _open_conn(u, chunk_timeout)
    t0 = time.monotonic()
    rc_parts: list[str] = []
    c_parts: list[str] = []
    usage: dict[str, Any] = {}
    server_model: str | None = None
    finish_reason: str | None = None
    try:
        conn.request("POST", u.path, body=body, headers={"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"})
        resp = conn.getresponse()
        if resp.status in (401, 402, 403):
            raise PermissionError(f"FATAL HTTP {resp.status}: {resp.read().decode('utf-8','replace')[:300]}")
        if resp.status != 200:
            raise RuntimeError(f"HTTP {resp.status}: {resp.read().decode('utf-8','replace')[:300]}")
        for raw_ln in resp:
            if time.monotonic() - t0 > wall_timeout:
                raise TimeoutError(f"wall_timeout exceeded ({wall_timeout}s)")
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
            if chunk.get("model"):
                server_model = str(chunk["model"])
            if chunk.get("usage"):
                usage = chunk["usage"]
            choices = chunk.get("choices") or []
            if choices:
                ch0 = choices[0]
                if ch0.get("finish_reason"):
                    finish_reason = str(ch0["finish_reason"])
                delta = ch0.get("delta") or {}
                if delta.get("reasoning_content"):
                    rc_parts.append(str(delta["reasoning_content"]))
                elif delta.get("reasoning"):
                    rc_parts.append(str(delta["reasoning"]))
                if delta.get("content"):
                    c_parts.append(str(delta["content"]))
    finally:
        conn.close()

    dt = time.monotonic() - t0
    rc = "".join(rc_parts)
    ct = "".join(c_parts)
    code, code_ext = extract_python_code(ct)
    comp_details = usage.get("completion_tokens_details") or {}
    return {
        "server_model": server_model,
        "finish_reason": finish_reason,
        "reasoning_content": rc,
        "content": ct,
        "teacher_code": code,
        "teacher_code_extraction": code_ext,
        "prompt_tokens": usage.get("prompt_tokens"),
        "completion_tokens": usage.get("completion_tokens"),
        "reasoning_tokens": comp_details.get("reasoning_tokens"),
        "latency_sec": round(dt, 3),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-jsonl", type=Path, required=True)
    parser.add_argument("--out-jsonl", type=Path, required=True)
    parser.add_argument("--base-url", default=os.environ.get("TEACHER_BASE_URL") or os.environ.get("LLM_BASE_URL") or DEFAULT_API_BASE)
    parser.add_argument("--model", default=os.environ.get("TEACHER_MODEL") or os.environ.get("LLM_MODEL") or "deepseek-v4.1-flash-1017")
    parser.add_argument("--env-file", type=Path, default=None)
    parser.add_argument("--key-var", default="LLM_API_KEY")
    parser.add_argument("--reasoning-effort", default="high")
    parser.add_argument("--max-tokens", type=int, default=65536)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--workers", type=int, default=32)
    parser.add_argument("--chunk-timeout", type=float, default=120.0)
    parser.add_argument("--wall-timeout", type=float, default=600.0)
    parser.add_argument("--max-retries", type=int, default=4)
    parser.add_argument("--strip-preamble", action="store_true", help="Strip synthetic generator preamble before ## Problem Description")
    parser.add_argument("--skip-preflight", action="store_true", help="Skip GET /models preflight check")
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()

    api_key = load_key(args.env_file, args.key_var)
    if not args.skip_preflight:
        models = preflight_models(args.base_url, api_key)
        print(f"[preflight] OK! authorized models={models}", flush=True)

    done_ids: set[str] = set()
    if args.out_jsonl.exists():
        with args.out_jsonl.open("r", encoding="utf-8") as f:
            for ln in f:
                if ln.strip():
                    try:
                        o = json.loads(ln)
                        if o.get("ok"):
                            done_ids.add(str(o["problem_id"]))
                    except Exception:
                        pass

    records: list[dict[str, Any]] = []
    with args.input_jsonl.open("r", encoding="utf-8") as f:
        for ln in f:
            if not ln.strip():
                continue
            o = json.loads(ln)
            pid = str(o["problem_id"])
            if pid in done_ids:
                continue
            records.append(o)
            if args.limit and len(records) >= args.limit:
                break

    args.out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    print(f"[distill] target={len(records)} (resumed={len(done_ids)}) model={args.model} workers={args.workers}", flush=True)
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
    tot_tok = [0]
    t0 = time.monotonic()
    out_f = args.out_jsonl.open("a", encoding="utf-8")

    def worker() -> None:
        while not stop_event.is_set():
            rec = q.get()
            if rec is None:
                q.task_done()
                return
            pid = str(rec["problem_id"])
            pdesc = str(rec.get("problem_description") or "")
            if args.strip_preamble:
                pdesc = strip_synthetic_preamble(pdesc)
            row: dict[str, Any] = {
                "problem_id": pid,
                "requested_model": args.model,
                "sampling": {
                    "reasoning_effort": args.reasoning_effort,
                    "max_tokens": args.max_tokens,
                    "temperature": args.temperature,
                    "top_p": args.top_p,
                },
                "ok": False,
            }
            for attempt in range(1, args.max_retries + 1):
                if stop_event.is_set():
                    break
                try:
                    res = call_teacher_stream(
                        args.base_url, api_key, args.model, pdesc,
                        args.reasoning_effort, args.max_tokens, args.temperature, args.top_p,
                        args.chunk_timeout, args.wall_timeout,
                    )
                    row.update(res)
                    row["ok"] = bool(res.get("content") or res.get("reasoning_content"))
                    if row["ok"]:
                        break
                    if attempt < args.max_retries:
                        time.sleep(2.0 * attempt)
                except PermissionError as e:
                    row["error"] = str(e)
                    stop_event.set()
                    with lock:
                        stats["fatal_auth_or_quota"] += 1
                    print(f"[distill] ABORTING on {pid}: {e}", file=sys.stderr, flush=True)
                    break
                except Exception as e:
                    row["error"] = str(e)
                    if attempt < args.max_retries:
                        is_429 = "HTTP 429" in str(e)
                        time.sleep(min(45.0, (4.0 * (2 ** (attempt - 1))) if is_429 else (2.0 ** attempt)))
            with lock:
                out_f.write(json.dumps(row, ensure_ascii=False) + "\n")
                out_f.flush()
                stats["done"] += 1
                if row.get("ok"):
                    stats["ok"] += 1
                    if row.get("teacher_code"):
                        stats["has_code"] += 1
                    tot_tok[0] += int(row.get("completion_tokens") or 0)
                else:
                    stats["fail"] += 1
                if stats["done"] % 50 == 0 or stats["done"] == len(records):
                    dt = time.monotonic() - t0
                    rate = stats["done"] / max(dt, 0.01)
                    eta = (len(records) - stats["done"]) / max(rate, 0.01)
                    print(f"[distill] {stats['done']}/{len(records)} ok={stats['ok']} code={stats['has_code']} fail={stats['fail']} rate={rate:.2f} req/s tps={tot_tok[0]/max(dt,0.01):.0f} eta={eta:.0f}s", flush=True)
            q.task_done()

    threads = [threading.Thread(target=worker, daemon=True) for _ in range(args.workers)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    out_f.close()
    print(f"[distill] FINISHED in {time.monotonic()-t0:.1f}s | {dict(stats)} | total_comp_tokens={tot_tok[0]:,}", flush=True)
    return 1 if stats["fatal_auth_or_quota"] > 0 else 0


if __name__ == "__main__":
    sys.exit(main())
