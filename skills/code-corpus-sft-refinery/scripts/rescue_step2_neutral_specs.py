#!/usr/bin/env python3
"""Stage 7B · Step 2: Code-Free Scientific Diagnosis + Pink-Elephant-Free Neutral Technical Specification Synthesizer.

1. Diagnoses each clean dual-failed seed using Problem + label.py + failed attempts + exec_diff into structured JSON
   with mechanical anti-leak scrubbing (no code fences, no label.py unique identifiers, no error-log mentions).
2. Rewrites each hint into 3-5 purely positive, declarative technical specification bullets with ZERO negative/meta
   triggers (eliminating Pink-Elephant leakage like "no mention hints" / "domain notes" / "pitfall says").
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

DIAG_SYSTEM = """You are a senior scientific-computing diagnostician preparing clean conceptual hints for a closed-book re-solve.
You receive: Problem Description, Reference Solution (`label.py`), failed attempts, and automated sandbox `exec_diff`.

Output STRICT JSON diagnosing the root scientific/algorithmic failure WITHOUT leaking ANY code, variable names from `label.py`, numeric outputs, or reference/error-log mentions!

STRICT RULES:
1. NEVER include markdown code fences (```), Python syntax (`def `, `class `, `import `, `np.`, `scipy.`, `for `, `return `), or variable/function names unique to `label.py`.
2. NEVER include specific numeric outputs or magic floating-point constants not already printed in the Problem Description.
3. NEVER mention `reference solution`, `reference code`, `label.py`, `test case`, `error log`, `traceback`, `AssertionError`, `ValueError`, `TypeError`, `stderr`, `stdout`, `student`, or specific model brand names.
4. `route` selection:
   - `quarantine`: ONLY if you discover `label.py` is broken/untrustworthy (`label_status="suspect"`).
   - `outline_repair`: ONLY if `error_stage == "api_impl"` (core physics/math was right; only an implementation/API bug failed).
   - `hint_restart`: Default for `physics_math` or `discretization` failures.

Return ONLY JSON:
{
  "label_status": "trusted | suspect",
  "error_stage": "physics_math | discretization | api_impl",
  "route": "hint_restart | outline_repair | quarantine",
  "clean_math_outline": "3-5 concise pure-math sentences if outline_repair, else empty string",
  "scientific_hint": {
    "root_cause": "Earliest scientific/mathematical/algorithmic error without mentioning logs or code",
    "method_direction": "Sound physical/mathematical formulation or numerical algorithm direction",
    "invariants_to_check": ["Invariant 1", "Invariant 2"]
  }
}"""

NEUTRAL_SYSTEM = """You rewrite conceptual scientific-computing formulation notes into 3 to 5 crisp, purely declarative technical specification bullets that read as if originally written inside the Problem Description itself.

ABSOLUTE RULES (ZERO EXCEPTIONS):
1. Write ONLY positive, direct, self-contained domain/mathematical/implementation specifications.
2. STRICTLY FORBIDDEN WORDS/PATTERNS (never output any of these):
   - hint, hints, note, notes, guidance, tip, tips, pitfall, pitfalls, warning, warn, caution, remember, careful
   - avoid, do not confuse, instead of, rather than, common mistake, error, wrong, bug, fix, previous, prior
   - reference, label, solution, answer, test case, expected output, student, model, code, snippet
   - never mention, internalize, silently, 4 parts, compact parts, reconstruct
3. NO markdown code fences (```), NO Python code syntax (`def `, `import `, `np.`, `scipy.`, `return `), NO specific numerical answers or magic constants not already present in the original Problem Description.
4. Preserve every critical mathematical convention, boundary condition, normalization denominator, sign convention, algorithmic order of operations, and edge-case contract.

Return ONLY JSON:
{
  "spec_bullets": [
    "Declarative technical specification sentence 1.",
    "Declarative technical specification sentence 2."
  ]
}"""

DIAG_FORBIDDEN_RE = re.compile(
    r"```|\b(?:def|class|import|return)\s+|\b(?:np|scipy|plt|pd|nx)\.[A-Za-z_]|"
    r"\b(?:label\.py|reference\s+code|reference\s+solution|test\s+case|traceback|stderr|stdout|"
    r"AssertionError|ValueError|TypeError|IndexError|KeyError|参考代码|正确答案|报错)\b",
    re.I,
)
LONG_FLOAT_RE = re.compile(r"(?<![A-Za-z0-9_])[+-]?\d+\.\d{4,}(?:[eE][+-]?\d+)?(?![A-Za-z0-9_])")
PINK_ELEPHANT_RE = re.compile(
    r"\b(?:hint|hints|note|notes|guidance|tip|tips|pitfall|pitfalls|warning|warn|caution|"
    r"avoid|avoiding|mistake|mistakes|error|errors|wrong|bug|bugs|previous|prior|"
    r"reference|label|student|reconstruct|internalize|silently|never\s+mention|instead\s+of|rather\s+than|"
    r"compact\s+parts|four\s+parts|4\s+parts)\b|```|\b(?:def|class|import|return)\s+",
    re.I,
)


def mechanical_scrub_diagnosis(parsed: dict[str, Any], pdesc: str, uniq_ids: list[str]) -> list[str]:
    blob = json.dumps(parsed, ensure_ascii=False)
    viols = [f"forbidden:{m.group(0)}" for m in DIAG_FORBIDDEN_RE.finditer(blob)]
    for uid in uniq_ids:
        if len(uid) >= 7 and uid not in pdesc and re.search(rf"\b{re.escape(uid)}\b", blob):
            viols.append(f"label_id:{uid}")
    for m in LONG_FLOAT_RE.finditer(blob):
        if m.group(0) not in pdesc:
            viols.append(f"magic_float:{m.group(0)}")
    return sorted(set(viols))


def check_neutral_violations(bullets: list[str], pdesc: str, uniq_ids: list[str]) -> list[str]:
    text = "\n".join(bullets)
    viols = [f"pink_elephant:{m.group(0)}" for m in PINK_ELEPHANT_RE.finditer(text)]
    for uid in uniq_ids:
        if len(uid) >= 7 and uid not in pdesc and re.search(rf"\b{re.escape(uid)}\b", text):
            viols.append(f"label_id:{uid}")
    if len(bullets) < 2:
        viols.append("too_few_bullets")
    return sorted(set(viols))


def call_json_api(
    base_url: str,
    api_key: str,
    model: str,
    messages: list[dict[str, str]],
    thinking: bool,
    max_tokens: int,
) -> dict[str, Any] | None:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from screen_toxic_multimodel import parse_json_obj
    from sweep_student_sse import open_http_connection

    u = urllib.parse.urlparse(base_url.rstrip("/") + "/chat/completions")
    payload: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": 0.3 if thinking else 0.0,
        "response_format": {"type": "json_object"},
    }
    if thinking:
        payload["reasoning_effort"] = "low"
    else:
        payload["thinking"] = {"type": "disabled"}
    conn = open_http_connection(u, 180.0)
    try:
        conn.request(
            "POST",
            u.path,
            body=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            headers={"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"},
        )
        resp = conn.getresponse()
        raw = resp.read().decode("utf-8", "replace")
        if resp.status != 200:
            raise RuntimeError(f"HTTP {resp.status}: {raw[:200]}")
        msg = ((json.loads(raw).get("choices") or [{}])[0]).get("message") or {}
        return parse_json_obj(msg.get("content") or "")
    finally:
        conn.close()


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seeds-jsonl", type=Path, required=True)
    p.add_argument("--exec-diff-jsonl", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--base-url", default=os.environ.get("LLM_BASE_URL") or "http://127.0.0.1:8000/v1")
    p.add_argument("--diag-model", default=os.environ.get("TEACHER_MODEL") or "strong-teacher-model")
    p.add_argument("--neutral-model", default=os.environ.get("TEACHER_MODEL") or "strong-teacher-model")
    p.add_argument("--api-key-env", default="LLM_API_KEY")
    p.add_argument("--env-file", type=Path, default=None)
    p.add_argument("--workers", type=int, default=16)
    args = p.parse_args()

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from sweep_student_sse import resolve_secret_from_env

    api_key = resolve_secret_from_env(args.env_file, args.api_key_env, "EMPTY")
    seeds = [json.loads(l) for l in args.seeds_jsonl.read_text(encoding="utf-8").splitlines() if l.strip()]
    diffs = {json.loads(l)["problem_id"]: json.loads(l) for l in args.exec_diff_jsonl.read_text(encoding="utf-8").splitlines() if l.strip()}
    args.out_dir.mkdir(parents=True, exist_ok=True)

    q: queue.Queue[dict[str, Any] | None] = queue.Queue()
    for s in seeds:
        q.put(s)
    for _ in range(args.workers):
        q.put(None)

    hints_map: dict[str, dict[str, Any]] = {}
    specs_map: dict[str, dict[str, Any]] = {}
    lock = threading.Lock()
    t0 = time.monotonic()

    def worker() -> None:
        while True:
            s = q.get()
            if s is None:
                q.task_done()
                return
            pid = s["problem_id"]
            ed = diffs[pid]
            pdesc = s["problem_description"]
            uniq_ids = ed.get("label_unique_identifiers") or []

            user_msg = (
                f"### Problem ID: {pid} (domain: {s.get('domain')})\n\n"
                f"## Problem Description\n{pdesc[:14000]}\n\n"
                f"## Automated Sandbox exec_diff\n```json\n{json.dumps({k: v for k, v in ed.items() if k != 'label_unique_identifiers'}, ensure_ascii=False, indent=2)[:4000]}\n```\n\n"
                f"## Reference Label (FOR DIAGNOSIS ONLY, DO NOT LEAK CODE OR NAMES)\n```python\n{(s.get('label_code') or '')[:14000]}\n```\n\n"
                f"## Failed Student Code\n```python\n{(s.get('student_code') or s.get('candidate_code') or '')[:9000]}\n```\n\n"
                f"## Failed Teacher Code\n```python\n{(s.get('teacher_code') or '')[:9000]}\n```\n\n"
                f"Output ONLY the clean JSON diagnosis object."
            )
            msgs = [{"role": "system", "content": DIAG_SYSTEM}, {"role": "user", "content": user_msg}]
            parsed, viols, retries = None, [], 0
            for _rnd in range(3):
                for att in range(4):
                    try:
                        parsed = call_json_api(args.base_url, api_key, args.diag_model, msgs, thinking=True, max_tokens=4096)
                        if parsed and parsed.get("scientific_hint"):
                            break
                    except Exception:
                        time.sleep(2.0 * (att + 1))
                if not parsed or not parsed.get("scientific_hint"):
                    break
                viols = mechanical_scrub_diagnosis(parsed, pdesc, uniq_ids)
                if not viols:
                    break
                retries += 1
                msgs.append({"role": "assistant", "content": json.dumps(parsed, ensure_ascii=False)})
                msgs.append({"role": "user", "content": f"Mechanical scrubber failed: {viols}. Rewrite removing all leaked code, identifiers, floats, and meta words."})

            diag = parsed or {}
            sh = diag.get("scientific_hint") or {}
            raw_hint_blob = json.dumps({
                "route": diag.get("route"),
                "clean_math_outline": diag.get("clean_math_outline") or "",
                "root_cause": sh.get("root_cause") or "",
                "method_direction": sh.get("method_direction") or "",
                "invariants_to_check": sh.get("invariants_to_check") or [],
            }, ensure_ascii=False, indent=2)
            nmsgs = [
                {"role": "system", "content": NEUTRAL_SYSTEM},
                {"role": "user", "content": f"## Original Problem Description (context only)\n{pdesc[:8000]}\n\n## Formulation Points to Rewrite\n{raw_hint_blob}\n\nOutput ONLY JSON with `spec_bullets`."},
            ]
            bullets, nviols, nretries = [], [], 0
            for _rnd in range(4):
                nparsed = None
                for att in range(4):
                    try:
                        nparsed = call_json_api(args.base_url, api_key, args.neutral_model, nmsgs, thinking=False, max_tokens=1024)
                        if nparsed and isinstance(nparsed.get("spec_bullets"), list):
                            break
                    except Exception:
                        time.sleep(1.5 * (att + 1))
                bullets = [str(x).strip() for x in ((nparsed or {}).get("spec_bullets") or []) if str(x).strip()]
                nviols = check_neutral_violations(bullets, pdesc, uniq_ids)
                if not nviols:
                    break
                nretries += 1
                nmsgs.append({"role": "assistant", "content": json.dumps({"spec_bullets": bullets}, ensure_ascii=False)})
                nmsgs.append({"role": "user", "content": f"Forbidden meta/negative/code tokens found: {nviols}. Rewrite into purely positive declarative domain specs."})

            with lock:
                hints_map[pid] = {
                    "problem_id": pid,
                    "domain": s.get("domain"),
                    "diagnosis": parsed,
                    "scrub_clean": bool(parsed and not viols),
                    "scrub_retries": retries,
                    "remaining_violations": viols,
                }
                specs_map[pid] = {
                    "problem_id": pid,
                    "domain": s.get("domain"),
                    "route": diag.get("route") or "hint_restart",
                    "label_status": diag.get("label_status") or "trusted",
                    "spec_bullets": bullets,
                    "neutral_clean": (len(nviols) == 0 and len(bullets) >= 2),
                    "neutral_retries": nretries,
                    "neutral_violations": nviols,
                }
                if len(specs_map) % 10 == 0 or len(specs_map) == len(seeds):
                    print(f"[step2-neutral] {len(specs_map)}/{len(seeds)} elapsed={time.monotonic()-t0:.1f}s", flush=True)
            q.task_done()

    ts = [threading.Thread(target=worker, daemon=True) for _ in range(args.workers)]
    for t in ts:
        t.start()
    for t in ts:
        t.join()

    with (args.out_dir / "step2_scientific_hints.jsonl").open("w", encoding="utf-8") as f:
        for s in seeds:
            f.write(json.dumps(hints_map[s["problem_id"]], ensure_ascii=False) + "\n")
    with (args.out_dir / "step2_neutral_specs.jsonl").open("w", encoding="utf-8") as f:
        for s in seeds:
            f.write(json.dumps(specs_map[s["problem_id"]], ensure_ascii=False) + "\n")

    nc = sum(1 for x in specs_map.values() if x["neutral_clean"])
    routes = Counter(x["route"] for x in specs_map.values())
    print(f"[step2-neutral] DONE total={len(seeds)} neutral_clean={nc}/{len(seeds)} routes={dict(routes)}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
