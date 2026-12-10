#!/usr/bin/env python3
"""Stage 7B · Step 4: All-6-Hard-Gates Evaluator, Shortest-Spotless Selection, Human Inspection Pack & Real Tokenizer Check.

Modes:
  --mode sandbox : Run inside locked-down --network none --read-only container.
                   Gate 1 (Exec rc==0, no timeout, no NaN/Inf) + Gate 2 (No forbidden IO) +
                   Gate 3 (Alpha-normalized ast.unparse() line-diff non-clone) +
                   Gate 4A (Extended mechanical meta/subtle-spec/brand leak scrubber).
  --mode judge   : Run on host.
                   Gate 4B (Cross-Family Blind Audit on ORIGINAL problem only — specs stripped!) +
                   Gate 4C (Oracle label.py Equivalence Check) +
                   Gate 5 (Shortest spotless winner per problem + Human Inspection Pack + Real Target Tokenizer Check).
"""

from __future__ import annotations

import argparse
import ast
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
import difflib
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
import warnings

warnings.filterwarnings("ignore", category=SyntaxWarning)

BAD_NUM_RE = re.compile(r"(?<![A-Za-z0-9_])(?:nan|inf|-inf)(?![A-Za-z0-9_])", re.I)
FORBIDDEN_IO_RE = re.compile(r"\b(?:urllib|requests|http\.client|socket|subprocess|os\.system)\b")
BRAND_LEAK_RE = re.compile(
    r"\b(?:deepseek|openai|chatgpt|anthropic|claude|kimi|moonshot|stepfun|gemini)\b|(?:深度求索|月之暗面)",
    re.I,
)
EXTENDED_META_LEAK_RE = re.compile(
    r"(?:according\s+to\s+the\s+(?:hint|guidance|note|reference|clarification|provided\s+(?:solution|code))|"
    r"as\s+(?:hinted|noted\s+in\s+the\s+(?:guidance|notes?)|shown\s+in\s+the\s+reference)|"
    r"(?:from|in)\s+the\s+(?:reference\s+(?:solution|code|implementation)|given\s+answer|hint|domain\s+notes?|guidance\s+notes?)|"
    r"\bdomain\s+(?:formulation\s+)?notes?\b|\bguidance\s+notes?\b|\bthe\s+guidance\b|"
    r"\bno\s+mention\s+hints?\b|\bnot\s+mention\s+hints?\b|\bmention\s+hints?\b|"
    r"\b4\s+(?:compact\s+)?parts\b|\bcompact\s+4\s+parts\b|\bfour\s+parts\b|"
    r"\bthe\s+pitfall\s+says\b|\bpitfall\s+cases?\b|\bnote\s+says\b|\bnotes\s+(?:emphasize|warn)\b|\binternalized\s+silently\b|"
    r"\breconstruct(?:ing)?\s+(?:a\s+)?(?:clean|complete|independent|step-by-step)\b|"
    r"\bprevious\s+(?:attempt|error|code|bug|mistake)\b|(?:fixing|correcting|modifying)\s+(?:my|the)\s+previous|"
    r"\btechnical\s+spec(?:ification)?s?\b|\bmathematical\s+spec(?:ification)?s?\b|"
    r"(?:根据提示|按提示|按照提示|参考代码|参考答案|修改之前|修正如下|之前报错|上次错误))",
    re.I,
)

CLEAN_PROD_SYSTEM = (
    "You are an expert scientific programmer in Python 3. Read the problem carefully and implement a complete, "
    "accurate, self-contained, runnable Python 3 solution. Put your final executable Python code inside a single "
    "```python ... ``` code block, including all required imports, functions/classes with exact requested names "
    "and signatures, and any runnable demonstration or verification requested by the problem. Do not require "
    "interactive stdin input() or external files that are not created by the script itself."
)

BLIND_AUDIT_SYSTEM = """You are a strict, independent blind auditor for scientific-computing Thinking SFT data.
You are given ONLY: the ORIGINAL Problem Description, a candidate model's internal reasoning (`<think>`), its Python code, and its sandbox stdout (exit code 0).
You do NOT have access to any reference solution or supplementary notes.

Audit ALL 4 criteria strictly:
1. `no_peeking_or_hindsight`: Written 100% as a natural first-time independent derivation strictly from the Original Problem Description (no hints, domain notes, external specs, pitfalls, prior attempts, meta-prompt rules, or omniscient hindsight).
2. `no_unexplained_jump`: All physical/mathematical formulas, signs, conventions, and non-trivial coefficients logically derived from the problem or standard textbook physics/math.
3. `think_code_consistent`: Formulas, signs, discretization, and boundary conditions in `<think>` match the actual Python implementation.
4. `scientifically_correct`: Python code + stdout accurately, completely, and soundly solve the Problem Description.

Return ONLY JSON:
{
  "no_peeking_or_hindsight": true | false,
  "no_unexplained_jump": true | false,
  "think_code_consistent": true | false,
  "scientifically_correct": true | false,
  "overall_pass": true | false,
  "brief_reason": "1-2 concise sentences citing specific evidence."
}"""

ORACLE_SYS = """You are a strict scientific computing Oracle Equivalence Judge.
Given a Problem Description, a Reference Solution (label.py + its sandbox stdout), and a Candidate Solution (code + its sandbox stdout), decide whether the Candidate Solution is mathematically, algorithmically, and numerically EQUIVALENT to the Reference Solution.

Return ONLY JSON:
{
  "matches_reference_oracle": true | false,
  "mismatch_type": "none | numerical_diff | wrong_formula_or_sign | missing_requirement | broken_or_stub",
  "brief_evidence": "1-2 concise sentences comparing key formulas and stdout numerical values."
}"""


class _ASTNormalizer(ast.NodeTransformer):
    def __init__(self) -> None:
        self.vmap: dict[str, str] = {}
        self.keep = {
            "np", "numpy", "scipy", "plt", "pd", "nx", "math", "random", "sys", "os", "re", "json", "time",
            "len", "range", "min", "max", "sum", "abs", "int", "float", "str", "list", "dict", "set", "tuple",
            "zip", "enumerate", "sorted", "print", "assert", "isinstance", "all", "any", "round", "pow",
            "True", "False", "None", "ValueError", "TypeError", "RuntimeError", "KeyError", "IndexError",
            "Exception", "__name__", "__main__", "self", "cls",
        }

    def _norm(self, name: str) -> str:
        if name in self.keep or name.startswith("__"):
            return name
        if name not in self.vmap:
            self.vmap[name] = f"v{len(self.vmap)}"
        return self.vmap[name]

    def _strip_doc(self, body: list[ast.stmt]) -> list[ast.stmt]:
        if body and isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant) and isinstance(body[0].value.value, str):
            return body[1:]
        return body

    def visit_Module(self, node: ast.Module) -> ast.AST:
        node.body = self._strip_doc(node.body)
        return self.generic_visit(node)

    def visit_FunctionDef(self, node: ast.FunctionDef) -> ast.AST:
        node.name = self._norm(node.name)
        node.body = self._strip_doc(node.body)
        return self.generic_visit(node)

    def visit_ClassDef(self, node: ast.ClassDef) -> ast.AST:
        node.name = self._norm(node.name)
        node.body = self._strip_doc(node.body)
        return self.generic_visit(node)

    def visit_arg(self, node: ast.arg) -> ast.AST:
        node.arg = self._norm(node.arg)
        node.annotation = None
        return node

    def visit_Name(self, node: ast.Name) -> ast.AST:
        node.id = self._norm(node.id)
        return node


def normalized_ast_similarity(cand_code: str, label_code: str) -> tuple[float, int]:
    """Fast alpha-normalized ast.unparse() line-level structural similarity (0..1) and non-comment line count."""
    code_lines = [ln for ln in (cand_code or "").splitlines() if ln.strip() and not ln.strip().startswith("#")]
    try:
        t1 = _ASTNormalizer().visit(ast.parse(cand_code))
        t2 = _ASTNormalizer().visit(ast.parse(label_code))
        ast.fix_missing_locations(t1)
        ast.fix_missing_locations(t2)
        l1 = [ln.strip() for ln in ast.unparse(t1).splitlines() if ln.strip()]
        l2 = [ln.strip() for ln in ast.unparse(t2).splitlines() if ln.strip()]
        return round(difflib.SequenceMatcher(None, l1, l2, autojunk=False).ratio(), 4), len(code_lines)
    except Exception:
        return 0.0, len(code_lines)


def run_sandbox_mode(args: argparse.Namespace) -> int:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from validate_code_corpus import run_python_sandboxed

    seeds = {json.loads(l)["problem_id"]: json.loads(l) for l in args.seeds_jsonl.read_text(encoding="utf-8").splitlines() if l.strip()}
    dedup: dict[tuple[str, int], dict[str, Any]] = {}
    for l in args.generations_jsonl.read_text(encoding="utf-8").splitlines():
        if l.strip():
            o = json.loads(l)
            dedup[(o["problem_id"], o["sample_idx"])] = o
    rows = [dedup[k] for k in sorted(dedup.keys())]

    def eval_row(r: dict[str, Any]) -> dict[str, Any]:
        pid = r["problem_id"]
        code = r.get("candidate_code") or ""
        lbl = seeds[pid].get("label_code") or ""
        rc_txt = str(r.get("reasoning_content") or "")
        ct_txt = str(r.get("content") or "")
        meta_hits = sorted(set(m.group(0) for m in EXTENDED_META_LEAK_RE.finditer(rc_txt + "\n" + ct_txt)))
        brand_hits = sorted(set(m.group(0) for m in BRAND_LEAK_RE.finditer(rc_txt + "\n" + ct_txt)))
        base = {
            "arm": r.get("arm", "arm_a_v2_neutral"),
            "problem_id": pid,
            "domain": r.get("domain"),
            "route": r.get("route"),
            "sample_idx": r["sample_idx"],
            "reasoning_effort": r.get("reasoning_effort"),
            "temperature": r.get("temperature"),
            "finish_reason": r.get("finish_reason"),
            "reasoning_tokens": r.get("reasoning_tokens") or 0,
            "completion_tokens": r.get("completion_tokens") or 0,
            "meta_leak_hits": meta_hits[:8],
            "brand_leak_hits": brand_hits[:5],
        }
        if not code.strip():
            return {**base, "gate1_exec_pass": False, "exec_status": "no_code"}
        src = code.encode("utf-8")
        try:
            compile(src, "cand.py", "exec")
        except SyntaxError as e:
            return {**base, "gate1_exec_pass": False, "exec_status": "compile_error", "stderr": str(e)}
        t0 = time.monotonic()
        rc, out, err, timed_out, _ = run_python_sandboxed(src, sys.executable, args.timeout)
        has_nan = bool(BAD_NUM_RE.search(out or ""))
        has_forb_io = bool(FORBIDDEN_IO_RE.search(code))
        ast_sim, n_lines = normalized_ast_similarity(code, lbl)
        return {
            **base,
            "exec_status": "timeout" if timed_out else ("passed" if rc == 0 else "runtime_error"),
            "duration_sec": round(time.monotonic() - t0, 3),
            "stdout_has_nan_inf": has_nan,
            "gate1_exec_pass": (not timed_out) and (rc == 0) and (not has_nan),
            "gate2_no_forbidden_io": not has_forb_io,
            "ast_similarity": ast_sim,
            "code_lines": n_lines,
            "gate3_ast_clone_flag": (n_lines > 15 and ast_sim > 0.85),
            "stdout": out[:3500],
            "stderr": err[-1500:],
        }

    res = []
    with ThreadPoolExecutor(max_workers=args.jobs) as ex:
        for fut in as_completed([ex.submit(eval_row, r) for r in rows]):
            res.append(fut.result())
    res.sort(key=lambda x: (x["problem_id"], x["sample_idx"]))
    args.out_dir.mkdir(parents=True, exist_ok=True)
    with (args.out_dir / "sandbox_gates.jsonl").open("w", encoding="utf-8") as f:
        for x in res:
            f.write(json.dumps(x, ensure_ascii=False) + "\n")
    g1 = sum(1 for x in res if x["gate1_exec_pass"])
    ml = sum(1 for x in res if x["gate1_exec_pass"] and x["meta_leak_hits"])
    cl = sum(1 for x in res if x.get("gate3_ast_clone_flag"))
    print(f"[step4-sandbox] total={len(res)} gate1_pass={g1} meta_leaks_in_pass={ml} ast_clones={cl}", flush=True)
    return 0


def _call_judge_json(base_url: str, api_key: str, model: str, system: str, prompt: str, max_tokens: int) -> dict[str, Any] | None:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from screen_toxic_multimodel import parse_json_obj
    from sweep_student_sse import open_http_connection

    u = urllib.parse.urlparse(base_url.rstrip("/") + "/chat/completions")
    payload = {
        "model": model,
        "messages": [{"role": "system", "content": system}, {"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "thinking": {"type": "disabled"},
        "response_format": {"type": "json_object"},
    }
    conn = open_http_connection(u, 90.0)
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


def validate_tokenizer(records: list[dict[str, Any]], tokenizer_dir: Path) -> dict[str, Any]:
    try:
        from transformers import AutoTokenizer
    except ImportError as exc:
        return {"checked": False, "error": str(exc)}

    tok = AutoTokenizer.from_pretrained(str(tokenizer_dir), trust_remote_code=True)
    lens, errs, th = [], 0, 0
    for r in records:
        try:
            s = tok.apply_chat_template(r["messages"], tokenize=False, add_generation_prompt=False)
            if "<think>" in s and "</think>" in s:
                th += 1
            res = tok.apply_chat_template(r["messages"], tokenize=True, add_generation_prompt=False)
            ids = res["input_ids"] if hasattr(res, "keys") else res
            lens.append(len(ids))
        except Exception:
            errs += 1
    lens.sort()
    return {
        "checked": True,
        "n": len(records),
        "template_errors": errs,
        "renders_think": th,
        "total_tokens": sum(lens),
        "min": lens[0] if lens else 0,
        "p50": lens[len(lens) // 2] if lens else 0,
        "avg": round(sum(lens) / max(len(lens), 1), 1),
        "p90": lens[int(0.9 * (len(lens) - 1))] if lens else 0,
        "max": lens[-1] if lens else 0,
        "gt_64k": sum(1 for x in lens if x > 65536),
    }


def select_spotless_winners(
    seeds: dict[str, dict[str, Any]],
    merged: list[dict[str, Any]],
    blind_map: dict[tuple[str, int], dict[str, Any] | None],
    oracle_map: dict[tuple[str, int], dict[str, Any] | None],
) -> tuple[dict[str, list[dict[str, Any]]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Apply all 6 hard gates, select the shortest spotless trace per problem, and strip any specs from user prompt."""
    by_pid: dict[str, list[dict[str, Any]]] = {}
    for r in merged:
        k = (r["problem_id"], r["sample_idx"])
        bp, op = blind_map.get(k), oracle_map.get(k)
        r["blind_audit"] = bp
        r["oracle_check"] = op
        r["oracle_match"] = bool(op and op.get("matches_reference_oracle"))
        g_all = (
            bool(r.get("gate1_exec_pass"))
            and bool(r.get("gate2_no_forbidden_io"))
            and (not r.get("gate3_ast_clone_flag"))
            and (not r.get("meta_leak_hits"))
            and (not r.get("brand_leak_hits"))
            and bool(
                bp
                and bp.get("no_peeking_or_hindsight")
                and bp.get("no_unexplained_jump")
                and bp.get("think_code_consistent")
                and bp.get("scientifically_correct")
                and bp.get("overall_pass")
            )
            and r["oracle_match"]
            and (r.get("finish_reason") == "stop")
        )
        r["all_6_gates_pass"] = g_all
        by_pid.setdefault(r["problem_id"], []).append(r)

    winners = []
    for pid in sorted(by_pid.keys()):
        cands = [x for x in by_pid[pid] if x["all_6_gates_pass"]]
        if cands:
            winners.append(min(cands, key=lambda x: x["reasoning_tokens"] or 10**9))

    admitted_sft = [
        {
            "id": w["problem_id"],
            "messages": [
                {"role": "system", "content": CLEAN_PROD_SYSTEM},
                {"role": "user", "content": seeds[w["problem_id"]]["problem_description"]},
                {"role": "assistant", "content": w["content"], "reasoning_content": w["reasoning_content"]},
            ],
        }
        for w in winners
    ]
    return by_pid, winners, admitted_sft


def run_judge_mode(args: argparse.Namespace) -> int:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from sweep_student_sse import resolve_secret_from_env

    api_key = resolve_secret_from_env(args.env_file, args.api_key_env, "EMPTY")
    seeds = {json.loads(l)["problem_id"]: json.loads(l) for l in args.seeds_jsonl.read_text(encoding="utf-8").splitlines() if l.strip()}
    step1 = (
        {json.loads(l)["problem_id"]: json.loads(l) for l in args.exec_diff_jsonl.read_text(encoding="utf-8").splitlines() if l.strip()}
        if args.exec_diff_jsonl and args.exec_diff_jsonl.exists()
        else {}
    )
    gen_map = {(o["problem_id"], o["sample_idx"]): o for o in (json.loads(l) for l in args.generations_jsonl.read_text(encoding="utf-8").splitlines() if l.strip())}
    sgs = [json.loads(l) for l in (args.out_dir / "sandbox_gates.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]

    merged, audit_jobs = [], []
    for sg in sgs:
        g = gen_map[(sg["problem_id"], sg["sample_idx"])]
        m = {**sg, "reasoning_content": g.get("reasoning_content") or "", "content": g.get("content") or "", "candidate_code": g.get("candidate_code") or ""}
        merged.append(m)
        if sg.get("gate1_exec_pass") and sg.get("gate2_no_forbidden_io"):
            audit_jobs.append(m)

    print(f"[step4-judge] Auditing {len(audit_jobs)} sandbox-passed candidates (Gate 4B Blind + Gate 4C Oracle)...", flush=True)
    q: queue.Queue[dict[str, Any] | None] = queue.Queue()
    for j in audit_jobs:
        q.put(j)
    for _ in range(args.workers):
        q.put(None)

    blind_map: dict[tuple[str, int], dict[str, Any] | None] = {}
    oracle_map: dict[tuple[str, int], dict[str, Any] | None] = {}
    lock = threading.Lock()
    t0 = time.monotonic()

    def worker() -> None:
        while True:
            m = q.get()
            if m is None:
                q.task_done()
                return
            pid = m["problem_id"]
            s = seeds[pid]
            s1 = step1.get(pid, {})
            rc_full = m["reasoning_content"]
            rc_view = rc_full if len(rc_full) <= 18000 else (rc_full[:12000] + "\n...[middle omitted]...\n" + rc_full[-6000:])
            bp_in = (
                f"## Original Problem Description\n{s['problem_description'][:14000]}\n\n"
                f"## Model Internal Reasoning (<think>)\n{rc_view}\n\n"
                f"## Generated Python Code\n```python\n{m['candidate_code'][:14000]}\n```\n\n"
                f"## Sandbox Actual Stdout (Exit Code 0)\n```\n{(m.get('stdout') or '(empty)')[:3000]}\n```\n"
            )
            op_in = (
                f"## Problem Description\n{s['problem_description'][:10000]}\n\n"
                f"## Reference Solution (label.py)\n```python\n{(s.get('label_code') or '')[:12000]}\n```\n"
                f"## Reference Sandbox Stdout\n```\n{(s1.get('label_stdout') or '')[:3000]}\n```\n\n"
                f"## Candidate Solution\n```python\n{m['candidate_code'][:12000]}\n```\n"
                f"## Candidate Sandbox Stdout\n```\n{(m.get('stdout') or '')[:3000]}\n```\n"
            )
            bp, op = None, None
            for att in range(5):
                try:
                    bp = _call_judge_json(args.base_url, api_key, args.judge_model, BLIND_AUDIT_SYSTEM, bp_in, 512)
                    if bp and "overall_pass" in bp:
                        break
                except Exception:
                    time.sleep(1.5 * (att + 1))
            for att in range(5):
                try:
                    op = _call_judge_json(args.base_url, api_key, args.judge_model, ORACLE_SYS, op_in, 384)
                    if op and "matches_reference_oracle" in op:
                        break
                except Exception:
                    time.sleep(1.5 * (att + 1))
            with lock:
                blind_map[(pid, m["sample_idx"])] = bp
                oracle_map[(pid, m["sample_idx"])] = op
                if len(blind_map) % 25 == 0 or len(blind_map) == len(audit_jobs):
                    print(f"[step4-judge] {len(blind_map)}/{len(audit_jobs)} elapsed={time.monotonic()-t0:.1f}s", flush=True)
            q.task_done()

    ts = [threading.Thread(target=worker, daemon=True) for _ in range(args.workers)]
    for t in ts:
        t.start()
    for t in ts:
        t.join()

    by_pid, winners, admitted_sft = select_spotless_winners(seeds, merged, blind_map, oracle_map)

    with (args.out_dir / "full_evaluated.jsonl").open("w", encoding="utf-8") as f:
        for r in merged:
            f.write(json.dumps({k: v for k, v in r.items() if k != "content"}, ensure_ascii=False) + "\n")

    sft_path = args.out_dir / f"admitted_spotless_sft_{len(admitted_sft)}.jsonl"
    with sft_path.open("w", encoding="utf-8") as f:
        for rec in admitted_sft:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    insp = [f"# Arm A v2 6-Gate Spotless Human Inspection Pack (n={len(winners)})\n"]
    for idx, w in enumerate(winners, 1):
        insp.append(f"### {idx}. `{w['problem_id']}` (effort=`{w.get('reasoning_effort')}`, rtok={w['reasoning_tokens']}, AST={w['ast_similarity']})")
        insp.append(f"- Blind: {(w.get('blind_audit') or {}).get('brief_reason', '')}")
        insp.append(f"- Oracle: {(w.get('oracle_check') or {}).get('brief_evidence', '')}")
        insp.append(f"- `<think>` head (750 chars):\n```text\n{w['reasoning_content'][:750]}\n```\n")
    (args.out_dir / "human_inspect_pack.md").write_text("\n".join(insp), encoding="utf-8")

    tok_res = validate_tokenizer(admitted_sft, args.tokenizer_dir) if args.tokenizer_dir else None
    w_rt = sorted(w["reasoning_tokens"] for w in winners)
    summary = {
        "active_problems": len(by_pid),
        "spotless_admitted": len(winners),
        "admission_rate_pct": round(len(winners) / max(len(by_pid), 1) * 100, 1),
        "winners_by_effort": dict(Counter(w.get("reasoning_effort") for w in winners)),
        "winners_avg_rtok": round(sum(w_rt) / max(len(w_rt), 1), 1),
        "winners_p50_rtok": w_rt[len(w_rt) // 2] if w_rt else 0,
        "winners_mean_ast": round(sum(w["ast_similarity"] for w in winners) / max(len(winners), 1), 4),
        "sft_output_path": str(sft_path),
        "tokenizer_validation": tok_res,
    }
    (args.out_dir / "six_gates_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode", required=True, choices=["sandbox", "judge"])
    p.add_argument("--seeds-jsonl", type=Path, required=True)
    p.add_argument("--generations-jsonl", type=Path, required=True)
    p.add_argument("--exec-diff-jsonl", type=Path, default=None)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--base-url", default=os.environ.get("LLM_BASE_URL") or "http://127.0.0.1:8000/v1")
    p.add_argument("--judge-model", default=os.environ.get("JUDGE_MODEL") or "cross-family-judge")
    p.add_argument("--api-key-env", default="LLM_API_KEY")
    p.add_argument("--env-file", type=Path, default=None)
    p.add_argument("--tokenizer-dir", type=Path, default=None)
    p.add_argument("--jobs", type=int, default=16)
    p.add_argument("--workers", type=int, default=32)
    p.add_argument("--timeout", type=float, default=15.0)
    args = p.parse_args()
    if args.mode == "sandbox":
        return run_sandbox_mode(args)
    return run_judge_mode(args)


if __name__ == "__main__":
    sys.exit(main())
