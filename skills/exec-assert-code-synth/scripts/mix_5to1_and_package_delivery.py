#!/usr/bin/env python3
"""Unified 5:1 Thinking SFT Mixer & Single-Directory Dataset + Verifier Packager.

Key invariants enforced:
  1. Deterministic globally-unique `uuid` (UUIDv5) written into BOTH `dataset_sft_5to1_<N>.jsonl`
     and `verifiers.jsonl` (1-to-1 exact line alignment so shuffling/sharding never breaks verifier lookup).
  2. Strict hygiene: zero AST syntax errors, zero XML scaffold tags (`<meta>/<problem>/...`),
     zero brand leaks, zero bare `<think>` tags, even code fences, <= 65,536 tokens.
  3. 13-gram benchmark decontamination (separating genuine prose hits from standard LaTeX/matrix FPs).
  4. Excludes ALL Track A1 fragile IDs from student self-replay and fine-tunes SUP tokens to target ratio (default 5:1).
  5. Copies standalone module-isolated `verifier.py` directly alongside the dataset in one flat directory.
"""

from __future__ import annotations

import argparse
import ast
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path
import random
import re
import shutil
import sys
from typing import Any
import uuid

UUID_NS = uuid.UUID("7f3b9c12-4a8e-5d1a-9b2f-6c8e4d1a3b70")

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
PLACEHOLDER_RE = re.compile(r"\(no content\)|<system-reminder>|system=\"/think\"", re.I)
PREAMBLE_HEAD_RE = re.compile(r"(?:^|\n)(#{1,4}\s*\[?\s*Problem Description\s*\]?)", re.I)
SYNTH_PREAMBLE_CUE_RE = re.compile(
    r"(?:let'?s\s+(?:craft|design|create|write|build|develop)|inspired\s+by\s+(?:the\s+)?(?:provided|given|original)\s+(?:code|snippet)|"
    r"the\s+(?:original\s+)?snippet\s+(?:hints|shows|provides|demonstrates)|here\s+is\s+a\s+(?:challenging|new|self-contained)\s+problem)",
    re.I,
)
FENCE_PY_RE = re.compile(r"```(?:python|py)\s*\n(.*?)```", re.S | re.I)
FENCE_ANY_RE = re.compile(r"```[a-zA-Z0-9_-]*\s*\n(.*?)```", re.S)
IMPORT_RE = re.compile(r"^\s*(?:from\s+([A-Za-z0-9_]+)|import\s+([A-Za-z0-9_]+))", re.M)
WORD_RE = re.compile(r"[a-z0-9_]+")
BAD_NUM_RE = re.compile(r"(?<![A-Za-z0-9_])(?:nan|inf|-inf)(?![A-Za-z0-9_])", re.I)
LATEX_MATH_TOKENS = {
    "frac", "left", "right", "partial", "mathbf", "mathrm", "mathcal", "delta", "sigma", "epsilon",
    "theta", "alpha", "beta", "gamma", "lambda", "omega", "nabla", "sqrt", "sum", "int", "prod",
    "cdot", "times", "approx", "equiv", "leq", "geq", "infty", "text", "vec", "hat", "bar", "lj",
}
SCI_LIBS = ["rdkit", "Bio", "astropy", "netCDF4", "skimage", "networkx", "sympy", "sklearn", "pandas", "scipy", "matplotlib", "numpy"]


def make_uuid(item_id: str, prompt_text: str) -> str:
    h = hashlib.sha256(prompt_text.strip().encode("utf-8")).hexdigest()[:16]
    return str(uuid.uuid5(UUID_NS, f"{item_id}:{h}"))


def extract_code(text: str) -> str:
    s = (text or "").strip()
    m = FENCE_PY_RE.findall(s)
    if m:
        return m[-1].strip()
    m2 = FENCE_ANY_RE.findall(s)
    return m2[-1].strip() if m2 else ""


def strip_preamble(text: str) -> tuple[str, bool]:
    t = (text or "").strip()
    m = PREAMBLE_HEAD_RE.search(t)
    if m and m.start() > 0 and SYNTH_PREAMBLE_CUE_RE.search(t[: m.start()]):
        return t[m.start() :].lstrip(), True
    return t, False


def detect_lib(code: str) -> str:
    mods = {m.group(1) or m.group(2) for m in IMPORT_RE.finditer(code or "") if m.group(1) or m.group(2)}
    for lib in SCI_LIBS:
        if lib in mods:
            return lib
    return "stdlib_other"


def top_symbols(code: str) -> list[str]:
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return []
    return [
        n.name
        for n in tree.body
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and not n.name.startswith("_") and n.name != "main"
    ]


def count_asserts(code: str) -> int:
    try:
        return sum(1 for n in ast.walk(ast.parse(code)) if isinstance(n, ast.Assert))
    except SyntaxError:
        return 0


def hygiene_issues(u: str, rc: str, ct: str) -> list[str]:
    issues = []
    if not u.strip():
        issues.append("empty_user")
    if len(rc.strip()) < 50:
        issues.append("short_reasoning")
    if len(ct.strip()) < 40:
        issues.append("short_content")
    if BARE_THINK_RE.search(rc) or BARE_THINK_RE.search(ct):
        issues.append("bare_think")
    if BRAND_RE.search(rc) or BRAND_RE.search(ct):
        issues.append("brand_leak")
    if PLACEHOLDER_RE.search(rc) or PLACEHOLDER_RE.search(ct):
        issues.append("placeholder")
    if XML_LEAK_RE.search(u + "\n" + rc + "\n" + ct):
        issues.append("xml_scaffold_leak")
    if ct.count("```") % 2 != 0:
        issues.append("odd_fence")
    code = extract_code(ct)
    if not code:
        issues.append("missing_code")
    else:
        try:
            ast.parse(code)
        except SyntaxError:
            issues.append("ast_syntax_error")
    return issues


def build_decontam_index(decontam_dir: Path | None, n: int = 13) -> dict[tuple[str, ...], str]:
    idx: dict[tuple[str, ...], str] = {}
    if not decontam_dir or not decontam_dir.exists():
        return idx
    for p in sorted(decontam_dir.glob("*.jsonl")):
        for ln in p.open(encoding="utf-8"):
            if not ln.strip():
                continue
            row = json.loads(ln)
            txt = row.get("text") or row.get("prompt") or row.get("question") or ""
            ws = WORD_RE.findall(str(txt).lower())
            for i in range(0, max(0, len(ws) - n + 1)):
                ng = tuple(ws[i : i + n])
                if ng not in idx:
                    idx[ng] = p.stem
    return idx


def check_decontam(text: str, idx: dict[tuple[str, ...], str], n: int = 13) -> tuple[bool, bool]:
    if not idx:
        return False, False
    ws = WORD_RE.findall((text or "").lower())
    prose, form = False, False
    for i in range(0, max(0, len(ws) - n + 1)):
        ng = tuple(ws[i : i + n])
        if ng in idx:
            math_like = sum(1 for w in ng if w.isdigit() or len(w) <= 1 or w in LATEX_MATH_TOKENS or re.fullmatch(r"[a-z]_?[0-9a-z]?", w))
            if math_like >= 8:
                form = True
            else:
                prose = True
                break
    return prose, form


def _est_tokens_stdlib(text: str) -> int:
    if not text:
        return 0
    return max(len(text.split()), int(math.ceil(len(text) / 3.4)))


def _make_encoder(tokenizer_dir: str):
    if tokenizer_dir and tokenizer_dir.lower() not in ("approx", "stdlib", "none"):
        from transformers import AutoTokenizer

        tok = AutoTokenizer.from_pretrained(tokenizer_dir, trust_remote_code=True)

        def encode_hf(msgs: list[dict[str, Any]]) -> tuple[int, int, int, bool]:
            rendered = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False)
            has_think = ("<think>" in rendered and "</think>" in rendered)
            p_res = tok.apply_chat_template(msgs[:2], tokenize=True, add_generation_prompt=True)
            f_res = tok.apply_chat_template(msgs, tokenize=True, add_generation_prompt=False)
            p_ids = p_res["input_ids"] if hasattr(p_res, "keys") else p_res
            f_ids = f_res["input_ids"] if hasattr(f_res, "keys") else f_res
            return len(p_ids), max(0, len(f_ids) - len(p_ids)), len(f_ids), has_think

        return encode_hf

    def encode_stdlib(msgs: list[dict[str, Any]]) -> tuple[int, int, int, bool]:
        msk = _est_tokens_stdlib(str(msgs[0].get("content") or "")) + _est_tokens_stdlib(str(msgs[1].get("content") or "")) + 8
        rc = str(msgs[2].get("reasoning_content") or "")
        ct = str(msgs[2].get("content") or "")
        has_think = bool(rc.strip())
        sup = _est_tokens_stdlib(rc) + _est_tokens_stdlib(ct) + 6
        return msk, sup, msk + sup, has_think

    return encode_stdlib


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Build 5:1 Thinking SFT pack + 1:1 UUID-aligned verifiers.jsonl + verifier.py.")
    p.add_argument("--increment-spec", action="append", required=True, help="bucket=path/to/sft.jsonl (repeatable)")
    p.add_argument("--track-b-usable", type=Path, nargs="*", default=[], help="Track B usable_decontam.jsonl files supplying executable asserts")
    p.add_argument("--replay-pool-jsonl", type=Path, default=None, help="Student 1x-correct pool JSONL for stratified self-replay")
    p.add_argument("--exclude-fragile-json", type=Path, default=None, help="JSON list of Track A1 fragile problem_ids excluded from self-replay")
    p.add_argument("--decontam-dir", type=Path, default=None)
    p.add_argument("--tokenizer-dir", type=str, default="", help="Local HF student tokenizer path (or omit/'approx' for stdlib estimate)")
    p.add_argument("--target-ratio", type=float, default=5.0, help="Target increment:replay SUP token ratio (default 5.0)")
    p.add_argument("--min-replay-ctok", type=int, default=6000, help="Minimum healthy student completion tokens for replay (default 6000)")
    p.add_argument("--max-replay-ctok", type=int, default=28000, help="Maximum healthy student completion tokens for replay (default 28000)")
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--rng-seed", type=int, default=20261210)
    args = p.parse_args(argv)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    encode = _make_encoder(args.tokenizer_dir)

    tb_map: dict[str, dict[str, Any]] = {}
    for tp in args.track_b_usable:
        for ln in tp.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                o = json.loads(ln)
                tb_map[str(o["synth_id"])] = o

    fragile_ids = set(json.loads(args.exclude_fragile_json.read_text(encoding="utf-8"))) if args.exclude_fragile_json and args.exclude_fragile_json.exists() else set()
    d_idx = build_decontam_index(args.decontam_dir, n=13)

    inc_records, seen_ids, seen_ph = [], set(), set()
    drops, formula_fp = Counter(), 0

    for spec in args.increment_spec:
        bname, spath = spec.split("=", 1)
        for ln in Path(spath).read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            r = json.loads(ln)
            pid = str(r.get("id") or r.get("problem_id") or r.get("synth_id"))
            if pid in seen_ids:
                drops["dup_id"] += 1
                continue
            msgs = r["messages"]
            u_clean, _ = strip_preamble(str(msgs[1]["content"] or ""))
            rc, ct = str(msgs[2].get("reasoning_content") or ""), str(msgs[2].get("content") or "")
            iss = hygiene_issues(u_clean, rc, ct)
            if iss:
                for i in iss:
                    drops[f"{bname}:{i}"] += 1
                continue
            ph = hashlib.sha256(u_clean.strip().encode("utf-8")).hexdigest()
            if ph in seen_ph:
                drops["dup_prompt"] += 1
                continue
            prose_h, form_h = check_decontam(u_clean, d_idx, n=13)
            if prose_h:
                drops["prose_decontam"] += 1
                continue
            if form_h:
                formula_fp += 1
            clean_msgs = [
                {"role": "system", "content": CLEAN_PROD_SYSTEM},
                {"role": "user", "content": u_clean},
                {"role": "assistant", "content": ct, "reasoning_content": rc},
            ]
            msk, sup, tot, ht = encode(clean_msgs)
            if not ht or tot > 65536:
                drops["tok_or_think_fail"] += 1
                continue
            seen_ids.add(pid)
            seen_ph.add(ph)
            inc_records.append({
                "uuid": make_uuid(pid, u_clean),
                "id": pid,
                "bucket": bname,
                "primary_lib": detect_lib(ct),
                "msk_tokens": msk,
                "sup_tokens": sup,
                "total_tokens": tot,
                "messages": clean_msgs,
            })

    replay_records = []
    if args.replay_pool_jsonl and args.replay_pool_jsonl.exists() and args.target_ratio > 0:
        inc_sup = sum(x["sup_tokens"] for x in inc_records)
        target_sup = inc_sup / args.target_ratio
        by_lib: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for ln in args.replay_pool_jsonl.open(encoding="utf-8"):
            if not ln.strip():
                continue
            o = json.loads(ln)
            pid = str(o.get("problem_id") or o.get("id"))
            if o.get("correct") is not True or pid in fragile_ids or pid in seen_ids:
                continue
            exec_st = o.get("student_exec_status") or o.get("exec_status")
            fin_rs = o.get("student_finish_reason") or o.get("finish_reason")
            st_out = o.get("student_stdout") or o.get("stdout") or ""
            if exec_st != "passed" or fin_rs != "stop" or BAD_NUM_RE.search(st_out):
                continue
            ctok = int(o.get("student_completion_tokens") or o.get("completion_tokens") or 0)
            if not (args.min_replay_ctok <= ctok <= args.max_replay_ctok):
                continue
            u_clean, _ = strip_preamble(str(o.get("problem_description") or ""))
            rc = str(o.get("student_reasoning") or o.get("reasoning_content") or "")
            ct = str(o.get("student_response") or o.get("content") or "")
            if hygiene_issues(u_clean, rc, ct):
                continue
            ph = hashlib.sha256(u_clean.strip().encode("utf-8")).hexdigest()
            if ph in seen_ph or check_decontam(u_clean, d_idx, n=13)[0]:
                continue
            by_lib[detect_lib(ct)].append({"id": pid, "user": u_clean, "rc": rc, "ct": ct, "ph": ph})
        rng = random.Random(args.rng_seed)
        cands = []
        for lib in sorted(by_lib):
            rng.shuffle(by_lib[lib])
            cands.extend(by_lib[lib])
        rng.shuffle(cands)
        rep_sup = 0
        for it in cands:
            if rep_sup >= target_sup:
                break
            if it["id"] in seen_ids or it["ph"] in seen_ph:
                continue
            msgs = [
                {"role": "system", "content": CLEAN_PROD_SYSTEM},
                {"role": "user", "content": it["user"]},
                {"role": "assistant", "content": it["ct"], "reasoning_content": it["rc"]},
            ]
            msk, sup, tot, ht = encode(msgs)
            if not ht or tot > 65536:
                continue
            seen_ids.add(it["id"])
            seen_ph.add(it["ph"])
            rep_sup += sup
            replay_records.append({
                "uuid": make_uuid(it["id"], it["user"]),
                "id": it["id"],
                "bucket": "student_self_replay",
                "primary_lib": detect_lib(it["ct"]),
                "msk_tokens": msk,
                "sup_tokens": sup,
                "total_tokens": tot,
                "messages": msgs,
            })

    all_recs = inc_records + replay_records
    random.Random(args.rng_seed).shuffle(all_recs)

    ds_path = args.out_dir / f"dataset_sft_5to1_{len(all_recs)}.jsonl"
    ver_path = args.out_dir / "verifiers.jsonl"
    with ds_path.open("w", encoding="utf-8") as fd, ver_path.open("w", encoding="utf-8") as fv:
        for row_idx, r in enumerate(all_recs):
            fd.write(json.dumps({"uuid": r["uuid"], "messages": r["messages"]}, ensure_ascii=False) + "\n")
            ans_code = extract_code(r["messages"][2]["content"])
            tb = tb_map.get(r["id"])
            vrec = {
                "uuid": r["uuid"],
                "row_idx": row_idx,
                "id": r["id"],
                "verify_mode": "executable_assert" if tb else "sandbox_exec_only",
                "bucket": r["bucket"],
                "primary_lib": r["primary_lib"],
                "assert_count": count_asserts(tb["test_suite"]) if tb else 0,
                "required_symbols": (tb.get("required_functions") or top_symbols(tb["reference_solution"])) if tb else top_symbols(ans_code),
                "system_prompt": r["messages"][0]["content"],
                "problem_description": r["messages"][1]["content"],
                "test_suite": tb["test_suite"] if tb else None,
                "reference_solution": tb["reference_solution"] if tb else ans_code,
            }
            fv.write(json.dumps(vrec, ensure_ascii=False) + "\n")

    tpl = Path(__file__).resolve().parent / "verifier_template.py"
    if tpl.exists():
        shutil.copy2(tpl, args.out_dir / "verifier.py")

    inc_sup = sum(x["sup_tokens"] for x in inc_records)
    rep_sup = sum(x["sup_tokens"] for x in replay_records)
    ledger = {
        "total_rows": len(all_recs),
        "increment_rows": len(inc_records),
        "replay_rows": len(replay_records),
        "sup_ratio": round(inc_sup / max(rep_sup, 1), 2) if rep_sup else None,
        "executable_assert_rows": sum(1 for r in all_recs if r["id"] in tb_map),
        "drops": dict(drops),
        "formula_fp_exempted": formula_fp,
        "dataset_path": str(ds_path),
        "verifiers_path": str(ver_path),
    }
    (args.out_dir / "ledger.json").write_text(json.dumps(ledger, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(ledger, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
