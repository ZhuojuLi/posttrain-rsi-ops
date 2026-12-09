#!/usr/bin/env python3
"""Stage 2: High-concurrency multi-endpoint student 1x SSE sweep runner with round-robin balancing & resume.

- Accepts one or more OpenAI-compatible endpoints via `--endpoint`, `--endpoints-json`, or `--base-url`.
- Interleaves worker threads round-robin across endpoints pulling from a shared work-stealing queue.
- Uses SSE streaming (stream=True + include_usage=True) to eliminate blocking socket timeouts on long CoT.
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

sys.path.insert(0, str(Path(__file__).resolve().parent))
from distill_teacher_sse import SYSTEM_PROMPT, extract_python_code

DEFAULT_STUDENT_URL = "http://127.0.0.1:8000/v1"
DEFAULT_STUDENT_MODEL = "student-model"


class EndpointSpec:
    def __init__(self, label: str, base_url: str, model: str, api_key: str, workers: int):
        self.label = label
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.api_key = api_key or "EMPTY"
        self.workers = max(1, int(workers))


def parse_env_file(path: str | Path) -> dict[str, str]:
    out: dict[str, str] = {}
    p = Path(path).expanduser()
    if not p.is_file():
        return out
    for raw in p.read_text(encoding="utf-8", errors="replace").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[7:].strip()
        if "=" not in line:
            continue
        k, v = line.split("=", 1)
        k, v = k.strip(), v.strip()
        if len(v) >= 2 and v[0] == v[-1] and v[0] in ("'", '"'):
            v = v[1:-1]
        out[k] = v
    return out


def resolve_secret_from_env(env_file: Path | None, var_name: str, fallback: str = "") -> str:
    if var_name:
        if env_file is not None:
            vals = parse_env_file(env_file)
            if vals.get(var_name):
                return vals[var_name]
        if os.environ.get(var_name):
            return os.environ[var_name]
    return fallback


def parse_endpoint_spec(raw: str, index: int) -> EndpointSpec:
    """Parse `[label=]base_url|model[|api_key_env_or_literal[|workers]]`."""
    spec = raw.strip()
    if not spec:
        raise ValueError("Empty endpoint specification.")
    label = f"endpoint-{index}"
    rest = spec
    if "=" in spec and not spec.startswith(("http://", "https://")):
        left, right = spec.split("=", 1)
        if "://" in right:
            label = re.sub(r"[^A-Za-z0-9_.-]+", "-", left.strip()) or label
            rest = right.strip()
    parts = [p.strip() for p in rest.split("|")]
    if len(parts) < 2 or not parts[0] or not parts[1]:
        raise ValueError(f"Expected `[label=]base_url|model[|api_key_env[|workers]]`, got {raw!r}")
    base_url, model = parts[0], parts[1]
    key_spec = parts[2] if len(parts) >= 3 and parts[2] else "EMPTY"
    api_key = os.environ.get(key_spec, key_spec) if re.fullmatch(r"[A-Z][A-Z0-9_]*", key_spec) and key_spec != "EMPTY" else key_spec
    workers = int(parts[3]) if len(parts) >= 4 and parts[3] else 16
    return EndpointSpec(label=label, base_url=base_url, model=model, api_key=api_key, workers=workers)


def load_endpoints(
    *,
    endpoint_specs: list[str] | None = None,
    endpoints_json: Path | None = None,
    base_url: str = "",
    model: str = "",
    env_file: Path | None = None,
    key_var: str = "STUDENT_API_KEY",
    workers: int = 16,
) -> list[EndpointSpec]:
    endpoints: list[EndpointSpec] = []
    if endpoints_json is not None:
        raw_items = json.loads(endpoints_json.expanduser().read_text(encoding="utf-8"))
        if isinstance(raw_items, dict):
            raw_items = raw_items.get("endpoints") or []
        for i, item in enumerate(raw_items, 1):
            item_key = str(item.get("api_key") or "")
            if not item_key and item.get("api_key_env"):
                item_key = resolve_secret_from_env(
                    Path(item["env_file"]) if item.get("env_file") else env_file,
                    str(item["api_key_env"]),
                    "EMPTY",
                )
            endpoints.append(
                EndpointSpec(
                    label=str(item.get("label") or f"node-{i}"),
                    base_url=str(item["base_url"]),
                    model=str(item["model"]),
                    api_key=item_key or "EMPTY",
                    workers=int(item.get("workers") or workers),
                )
            )
    for i, raw in enumerate(endpoint_specs or [], len(endpoints) + 1):
        endpoints.append(parse_endpoint_spec(raw, i))

    if not endpoints:
        env_map = parse_env_file(env_file) if env_file else {}
        url = base_url or env_map.get("STUDENT_BASE_URL") or env_map.get("LLM_BASE_URL") or os.environ.get("STUDENT_BASE_URL") or os.environ.get("LLM_BASE_URL") or DEFAULT_STUDENT_URL
        mdl = model or env_map.get("STUDENT_MODEL") or env_map.get("LLM_MODEL") or os.environ.get("STUDENT_MODEL") or os.environ.get("LLM_MODEL") or DEFAULT_STUDENT_MODEL
        key = resolve_secret_from_env(env_file, key_var, "") or resolve_secret_from_env(env_file, "LLM_API_KEY", "EMPTY")
        endpoints.append(EndpointSpec(label="student-primary", base_url=url, model=mdl, api_key=key, workers=workers))
    return endpoints


def open_http_connection(parsed_url: urllib.parse.ParseResult, timeout: float) -> http.client.HTTPConnection:
    if parsed_url.scheme == "https":
        return http.client.HTTPSConnection(parsed_url.hostname, parsed_url.port or 443, timeout=timeout)
    return http.client.HTTPConnection(parsed_url.hostname, parsed_url.port or 80, timeout=timeout)


def call_sse(
    ep: EndpointSpec,
    problem_desc: str,
    reasoning_effort: str,
    max_tokens: int,
    temperature: float,
    top_p: float,
    top_k: int,
    chunk_timeout: float,
    wall_timeout: float,
) -> dict[str, Any]:
    u = urllib.parse.urlparse(ep.base_url + "/chat/completions")
    payload: dict[str, Any] = {
        "model": ep.model,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": problem_desc},
        ],
        "max_tokens": max_tokens,
        "temperature": temperature,
        "top_p": top_p,
        "top_k": top_k,
        "reasoning_effort": reasoning_effort,
        "chat_template_kwargs": {"enable_thinking": True},
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    conn = open_http_connection(u, chunk_timeout)
    t0 = time.monotonic()
    rc_parts, c_parts = [], []
    usage: dict[str, Any] = {}
    finish_reason = None
    try:
        conn.request("POST", u.path, body=body, headers={"Content-Type": "application/json", "Authorization": f"Bearer {ep.api_key}"})
        resp = conn.getresponse()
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
        "endpoint": ep.label,
        "finish_reason": finish_reason,
        "reasoning_content": rc,
        "content": ct,
        "candidate_code": code,
        "code_extraction": code_ext,
        "prompt_tokens": usage.get("prompt_tokens"),
        "completion_tokens": usage.get("completion_tokens"),
        "reasoning_tokens": comp_d.get("reasoning_tokens"),
        "latency_sec": round(time.monotonic() - t0, 3),
    }


def interleave_endpoints(endpoints: list[EndpointSpec]) -> list[EndpointSpec]:
    """Round-robin interleave worker slots across endpoints for balanced utilization."""
    worker_eps: list[EndpointSpec] = []
    rem = {e.label: e.workers for e in endpoints}
    while any(v > 0 for v in rem.values()):
        for e in endpoints:
            if rem[e.label] > 0:
                worker_eps.append(e)
                rem[e.label] -= 1
    return worker_eps


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="usable_problems.jsonl from Stage 1")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--endpoint", action="append", help="Repeatable endpoint spec: `[label=]base_url|model[|api_key_env[|workers]]`")
    parser.add_argument("--endpoints-json", type=Path, default=None, help="JSON file listing multiple inference endpoints")
    parser.add_argument("--base-url", default="", help="Single-endpoint OpenAI-compatible /v1 base URL")
    parser.add_argument("--model", default="", help="Model ID for single-endpoint mode")
    parser.add_argument("--env-file", type=Path, default=None, help="Optional chmod-0600 env file with API keys")
    parser.add_argument("--key-var", default="STUDENT_API_KEY")
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--reasoning-effort", default="medium", choices=["low", "medium", "high", "xhigh"])
    parser.add_argument("--max-tokens", type=int, default=65536)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--top-k", type=int, default=20)
    parser.add_argument("--chunk-timeout", type=float, default=120.0)
    parser.add_argument("--wall-timeout", type=float, default=900.0)
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()

    endpoints = load_endpoints(
        endpoint_specs=args.endpoint,
        endpoints_json=args.endpoints_json,
        base_url=args.base_url,
        model=args.model,
        env_file=args.env_file,
        key_var=args.key_var,
        workers=args.workers,
    )
    print("[sweep] endpoints:", [(e.label, e.base_url, e.model, e.workers) for e in endpoints], flush=True)

    done_ids: set[str] = set()
    if args.output.exists():
        with args.output.open("r", encoding="utf-8") as f:
            for ln in f:
                if ln.strip():
                    o = json.loads(ln)
                    if o.get("ok"):
                        done_ids.add(str(o["problem_id"]))

    records: list[dict[str, Any]] = []
    with args.input.open("r", encoding="utf-8") as f:
        for ln in f:
            if not ln.strip():
                continue
            o = json.loads(ln)
            if str(o["problem_id"]) in done_ids:
                continue
            records.append(o)
            if args.limit and len(records) >= args.limit:
                break

    args.output.parent.mkdir(parents=True, exist_ok=True)
    print(f"[sweep] target={len(records)} (resumed={len(done_ids)}) effort={args.reasoning_effort}", flush=True)
    if not records:
        return 0

    worker_eps = interleave_endpoints(endpoints)
    q: queue.Queue[dict[str, Any] | None] = queue.Queue()
    for r in records:
        q.put(r)
    for _ in worker_eps:
        q.put(None)

    lock = threading.Lock()
    stats = Counter()
    t0 = time.monotonic()
    out_f = args.output.open("a", encoding="utf-8")

    def worker(ep: EndpointSpec) -> None:
        while True:
            rec = q.get()
            if rec is None:
                q.task_done()
                return
            pid = str(rec["problem_id"])
            row: dict[str, Any] = {"problem_id": pid, "line_number": rec.get("line_number"), "ok": False}
            for attempt in range(3):
                try:
                    res = call_sse(
                        ep, str(rec.get("problem_description") or ""),
                        args.reasoning_effort, args.max_tokens, args.temperature, args.top_p, args.top_k,
                        args.chunk_timeout, args.wall_timeout,
                    )
                    row.update(res)
                    row["ok"] = True
                    break
                except Exception as e:
                    row["error"] = str(e)
                    time.sleep(2.0 * (attempt + 1))
            with lock:
                out_f.write(json.dumps(row, ensure_ascii=False) + "\n")
                out_f.flush()
                stats["done"] += 1
                stats["ok" if row["ok"] else "fail"] += 1
                if stats["done"] % 100 == 0 or stats["done"] == len(records):
                    dt = time.monotonic() - t0
                    print(f"[sweep] {stats['done']}/{len(records)} ok={stats['ok']} fail={stats['fail']} rate={stats['done']/max(dt,0.01):.2f} req/s", flush=True)
            q.task_done()

    threads = [threading.Thread(target=worker, args=(ep,), daemon=True) for ep in worker_eps]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    out_f.close()
    print(f"[sweep] FINISHED in {time.monotonic()-t0:.1f}s | {dict(stats)}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
