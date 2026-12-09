#!/usr/bin/env python3
"""Stage 7: Cross-family independent verification, hygiene gating, real tokenizer check, and 3-way SFT export.

NEVER trusts noisy synthetic corpus `label.py`!
Verifies sandbox-passed teacher solutions strictly against `problem_description` + physics/math soundness.
Splits cleanly into:
  1. train_openai_verified.jsonl     (clean messages with reasoning_content + content, zero audit fields)
  2. brand_leak_recoverable.jsonl    (passed sandbox & verifier, blocked only by identity/brand leak)
  3. both_failed_for_analysis.jsonl  (true exec/verify/NaN/broken failures for root-cause analysis)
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
from distill_teacher_sse import SYSTEM_PROMPT as SOLVER_SYSTEM_PROMPT, strip_synthetic_preamble
from screen_toxic_multimodel import parse_json_obj
from sweep_student_sse import open_http_connection, resolve_secret_from_env

BRAND_LEAK_RE = re.compile(
    r"\b(?:deepseek|openai|chatgpt|anthropic|claude|kimi|moonshot|stepfun|gemini)\b"
    r"|(?:深度求索|月之暗面|由\s*DeepSeek\s*开发)",
    re.I,
)
THINK_TAG_RE = re.compile(r"</?think>", re.I)

VERIFY_SYSTEM_PROMPT = """You are an independent scientific-computing code verifier.
You are given a Problem Description, a Candidate Python 3 solution that ALREADY executed with exit code 0 in Python 3.12, and its actual stdout/stderr.
Verify strictly against the Problem Description and scientific/mathematical truth (do NOT invent unrequested constraints).

Check for fatal flaws ONLY:
1. Formula / physics / mathematical error (wrong sign, missing factor, wrong ODE, wrong units, broken algorithm).
2. Stub / incomplete / hardcoded fake output / silently swallowing critical errors via bare except.
3. Unphysical or corrupted output (NaN, Inf, runaway overflow, empty/trivial output when numeric results were required).
4. Violates an EXPLICITLY mandated API signature / input-output contract stated in the Problem Description.
5. Problem itself is broken/contradictory/impossible (`problem_broken=true`).

Return ONLY JSON:
{
  "verified_correct": true | false,
  "problem_broken": true | false,
  "failure_category": "none" | "wrong_formula_or_physics" | "wrong_algorithm_or_logic" | "incomplete_or_stub" | "bad_numeric_or_nan" | "violates_explicit_spec" | "problem_broken",
  "brief_reason": "1-2 concise sentences citing specific code/formula/output evidence."
}
"""


def call_verifier(
    base_url: str,
    model: str,
    api_key: str,
    nothink_mode: str,
    pdesc: str,
    code: str,
    stdout: str,
    stderr: str,
    timeout: float = 90.0,
) -> dict[str, Any]:
    user_prompt = (
        f"## Problem Description\n{pdesc[:18000]}\n\n"
        f"## Candidate Solution (Exit Code 0, {len(code)} chars)\n```python\n{code[:24000]}\n```\n\n"
        f"## Actual Stdout\n```\n{(stdout or '(empty)')[:3500]}\n```\n"
        + (f"\n## Actual Stderr\n```\n{stderr[:1800]}\n```\n" if stderr else "")
        + "\nReturn ONLY the JSON verification object."
    )
    url = f"{base_url.rstrip('/')}/chat/completions"
    payload: dict[str, Any] = {
        "model": model,
        "messages": [{"role": "system", "content": VERIFY_SYSTEM_PROMPT}, {"role": "user", "content": user_prompt}],
        "max_tokens": 768,
        "temperature": 0.0,
        "response_format": {"type": "json_object"},
    }
    if nothink_mode == "enable_thinking_false":
        payload["chat_template_kwargs"] = {"enable_thinking": False}
    elif nothink_mode == "thinking_disabled":
        payload["thinking"] = {"type": "disabled"}

    u = urllib.parse.urlparse(url)
    conn = open_http_connection(u, timeout)
    try:
        conn.request(
            "POST",
            u.path,
            body=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            headers={"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"},
        )
        resp = conn.getresponse()
        raw = resp.read().decode("utf-8", "replace")
        if resp.status in (401, 402, 403):
            raise PermissionError(f"FATAL HTTP {resp.status}: {raw[:240]}")
        if resp.status != 200:
            raise RuntimeError(f"HTTP {resp.status}: {raw[:240]}")
        data = json.loads(raw)
    finally:
        conn.close()
    msg = ((data.get("choices") or [{}])[0]).get("message") or {}
    parsed = parse_json_obj(msg.get("content") or "")
    return {"ok": bool(parsed), "parsed": parsed, "model": data.get("model")}


def validate_real_tokenizer(tokenizer_dir: Path, train_rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Validate chat_template rendering and exact token counts (handles transformers v5 BatchEncoding dict)."""
    try:
        from transformers import AutoTokenizer
    except ImportError as e:
        return {"checked": False, "error": str(e)}
    tok = AutoTokenizer.from_pretrained(str(tokenizer_dir), trust_remote_code=True)
    renders_think = False
    if train_rows:
        sample = tok.apply_chat_template(train_rows[0]["messages"], tokenize=False, add_generation_prompt=False, enable_thinking=True)
        renders_think = ("<think>" in sample and "</think>" in sample)
    seq_lens: list[int] = []
    errors = 0
    for rec in train_rows:
        try:
            res = tok.apply_chat_template(rec["messages"], tokenize=True, add_generation_prompt=False, enable_thinking=True)
            ids = res["input_ids"] if hasattr(res, "keys") else res
            seq_lens.append(len(ids))
        except Exception:
            errors += 1
    seq_lens.sort()
    n = len(seq_lens)
    return {
        "checked": True,
        "tokenizer_dir": str(tokenizer_dir),
        "total_checked": len(train_rows),
        "template_errors": errors,
        "renders_think_block": renders_think,
        "min_tokens": seq_lens[0] if n else 0,
        "p50_tokens": seq_lens[n // 2] if n else 0,
        "p90_tokens": seq_lens[int(n * 0.9)] if n else 0,
        "p95_tokens": seq_lens[int(n * 0.95)] if n else 0,
        "max_tokens": seq_lens[-1] if n else 0,
        "avg_tokens": round(sum(seq_lens) / max(n, 1), 1),
        "total_sft_tokens": sum(seq_lens),
        "count_le_16k": sum(1 for x in seq_lens if x <= 16384),
        "count_gt_16k": sum(1 for x in seq_lens if x > 16384),
        "count_gt_32k": sum(1 for x in seq_lens if x > 32768),
        "count_gt_64k": sum(1 for x in seq_lens if x > 65536),
    }


def export_verified_splits(
    *,
    probs: dict[str, dict[str, Any]],
    rollouts: dict[str, dict[str, Any]],
    execs: dict[str, dict[str, Any]],
    verdicts: dict[str, dict[str, Any]],
    out_dir: Path,
    strip_preamble: bool = True,
    tokenizer_dir: Path | None = None,
) -> dict[str, Any]:
    """Apply hygiene/brand/tag gates and write the 3-way SFT splits + summary."""
    train_openai, full_audit, brand_recoverable, both_failed = [], [], [], []
    drop_cnt = Counter()

    for pid, p_rec in probs.items():
        r_rec = rollouts.get(pid) or {}
        e_rec = execs.get(pid) or {"exec_status": "missing_exec", "exec_passed": False}
        v_rec = verdicts.get(pid)
        vp = v_rec["parsed"] if (v_rec and v_rec.get("ok")) else None
        pdesc = str(p_rec.get("problem_description") or "")
        if strip_preamble:
            pdesc = strip_synthetic_preamble(pdesc)

        base = {
            "problem_id": pid,
            "teacher_model": r_rec.get("server_model"),
            "finish_reason": r_rec.get("finish_reason"),
            "exec_status": e_rec.get("exec_status"),
            "exc_type": e_rec.get("exc_type"),
            "cross_family_verify": vp,
        }
        if not e_rec.get("exec_passed"):
            drop_cnt[f"exec:{e_rec.get('exec_status')}"] += 1
            both_failed.append({**base, "fail_stage": "sandbox_exec", "problem_description": pdesc})
            continue
        if not vp:
            drop_cnt["verify:unparsed"] += 1
            both_failed.append({**base, "fail_stage": "verify_unparsed", "problem_description": pdesc})
            continue
        if vp.get("problem_broken"):
            drop_cnt["verify:problem_broken"] += 1
            both_failed.append({**base, "fail_stage": "problem_broken", "problem_description": pdesc})
            continue
        if not vp.get("verified_correct"):
            drop_cnt[f"verify:{vp.get('failure_category') or 'other'}"] += 1
            both_failed.append({**base, "fail_stage": "cross_family_verify", "problem_description": pdesc})
            continue

        rc = str(r_rec.get("reasoning_content") or "")
        ct = str(r_rec.get("content") or "")
        if r_rec.get("finish_reason") != "stop":
            drop_cnt[f"hygiene:finish_{r_rec.get('finish_reason')}"] += 1
            both_failed.append({**base, "fail_stage": "hygiene:non_stop", "problem_description": pdesc})
            continue
        if e_rec.get("stdout_has_nan_inf"):
            drop_cnt["hygiene:stdout_nan_inf"] += 1
            both_failed.append({**base, "fail_stage": "hygiene:stdout_nan_inf", "problem_description": pdesc})
            continue
        if BRAND_LEAK_RE.search(rc) or BRAND_LEAK_RE.search(ct):
            drop_cnt["hygiene:brand_leak"] += 1
            brand_recoverable.append({**base, "fail_stage": "hygiene:brand_leak", "problem_description": pdesc})
            continue
        if THINK_TAG_RE.search(rc) or THINK_TAG_RE.search(ct) or not rc.strip() or not ct.strip():
            drop_cnt["hygiene:format_invalid"] += 1
            both_failed.append({**base, "fail_stage": "hygiene:format_invalid", "problem_description": pdesc})
            continue

        full_audit.append({**base, "problem_description": pdesc, "reasoning_content": rc, "content": ct})
        train_openai.append({
            "id": pid,
            "messages": [
                {"role": "system", "content": SOLVER_SYSTEM_PROMPT},
                {"role": "user", "content": pdesc},
                {"role": "assistant", "content": ct, "reasoning_content": rc},
            ],
        })

    out_dir.mkdir(parents=True, exist_ok=True)
    for fn, lst in [
        ("train_openai_verified.jsonl", train_openai),
        ("verified_full_audit.jsonl", full_audit),
        ("brand_leak_recoverable.jsonl", brand_recoverable),
        ("both_failed_for_analysis.jsonl", both_failed),
    ]:
        with (out_dir / fn).open("w", encoding="utf-8") as f:
            for r in lst:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

    tok_report = validate_real_tokenizer(tokenizer_dir, train_openai) if tokenizer_dir else {"checked": False}
    passed_count = sum(1 for pid in probs if (execs.get(pid) or {}).get("exec_passed"))
    summary = {
        "total_problems": len(probs),
        "sandbox_passed": passed_count,
        "verified_sft_clean": len(train_openai),
        "brand_leak_recoverable": len(brand_recoverable),
        "both_failed_for_analysis": len(both_failed),
        "drop_breakdown": dict(drop_cnt.most_common()),
        "tokenizer_validation": tok_report,
    }
    (out_dir / "FINAL_SFT_SUMMARY.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--problems-jsonl", type=Path, required=True)
    parser.add_argument("--rollouts-jsonl", type=Path, required=True)
    parser.add_argument("--exec-jsonl", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--verifier-base-url", default=os.environ.get("VERIFIER_BASE_URL") or os.environ.get("LLM_BASE_URL") or "http://127.0.0.1:8000/v1")
    parser.add_argument("--verifier-model", default=os.environ.get("VERIFIER_MODEL") or os.environ.get("LLM_MODEL") or "verifier-model")
    parser.add_argument("--verifier-env", type=Path, default=None)
    parser.add_argument("--verifier-key-var", default="LLM_API_KEY")
    parser.add_argument("--verifier-nothink-mode", choices=["enable_thinking_false", "thinking_disabled", "none"], default="enable_thinking_false")
    parser.add_argument("--workers", type=int, default=32)
    parser.add_argument("--strip-preamble", action="store_true", help="Strip synthetic preambles from exported user messages")
    parser.add_argument("--tokenizer-dir", type=Path, default=None, help="Optional local student HF model dir for real tokenizer validation")
    args = parser.parse_args()

    api_key = resolve_secret_from_env(args.verifier_env, args.verifier_key_var, "EMPTY")
    probs = {str(o["problem_id"]): o for o in (json.loads(l) for l in args.problems_jsonl.read_text().splitlines() if l.strip())}
    rollouts: dict[str, dict[str, Any]] = {}
    for ln in args.rollouts_jsonl.read_text().splitlines():
        if ln.strip():
            o = json.loads(ln)
            pid = str(o["problem_id"])
            if pid not in rollouts or o.get("ok"):
                rollouts[pid] = o
    execs = {str(o["problem_id"]): o for o in (json.loads(l) for l in args.exec_jsonl.read_text().splitlines() if l.strip())}

    passed_ids = [pid for pid, ex in execs.items() if ex.get("exec_passed") and pid in probs and pid in rollouts]
    print(f"[verify] total={len(probs)} sandbox_passed={len(passed_ids)} model={args.verifier_model} workers={args.workers}", flush=True)

    verdicts: dict[str, dict[str, Any]] = {}
    q: queue.Queue[str | None] = queue.Queue()
    for pid in passed_ids:
        q.put(pid)
    for _ in range(args.workers):
        q.put(None)

    lock = threading.Lock()
    cnt = Counter()
    t0 = time.monotonic()

    def worker() -> None:
        while True:
            pid = q.get()
            if pid is None:
                q.task_done()
                return
            pdesc = str(probs[pid].get("problem_description") or "")
            code = str(rollouts[pid].get("teacher_code") or rollouts[pid].get("candidate_code") or "")
            out, err = str(execs[pid].get("stdout") or ""), str(execs[pid].get("stderr") or "")
            res: dict[str, Any] = {"ok": False, "parsed": None}
            for attempt in range(5):
                try:
                    res = call_verifier(args.verifier_base_url, args.verifier_model, api_key, args.verifier_nothink_mode, pdesc, code, out, err)
                    if res["ok"]:
                        break
                except PermissionError as e:
                    res["error"] = str(e)
                    break
                except Exception as e:
                    res["error"] = str(e)
                    time.sleep(min(30.0, (4.0 * (2 ** attempt)) if "HTTP 429" in str(e) else (1.5 * (attempt + 1))))
            with lock:
                verdicts[pid] = res
                cnt["done"] += 1
                if res["ok"] and res["parsed"].get("verified_correct") and not res["parsed"].get("problem_broken"):
                    cnt["ok"] += 1
                else:
                    cnt["fail"] += 1
                if cnt["done"] % 100 == 0 or cnt["done"] == len(passed_ids):
                    print(f"[verify] {cnt['done']}/{len(passed_ids)} ok={cnt['ok']} fail={cnt['fail']} elapsed={time.monotonic()-t0:.1f}s", flush=True)
            q.task_done()

    threads = [threading.Thread(target=worker, daemon=True) for _ in range(args.workers)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    summary = export_verified_splits(
        probs=probs,
        rollouts=rollouts,
        execs=execs,
        verdicts=verdicts,
        out_dir=args.out_dir,
        strip_preamble=args.strip_preamble,
        tokenizer_dir=args.tokenizer_dir,
    )
    print(f"[verify] DONE: {json.dumps(summary, ensure_ascii=False, indent=2)}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
