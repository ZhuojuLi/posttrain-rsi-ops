"""Offline unit tests for code-corpus-sft-refinery including Stage 7B Arm A v2 rescue (0 external API calls)."""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import sys
from pathlib import Path

SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "skills" / "code-corpus-sft-refinery" / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, SCRIPTS_DIR / f"{name}.py")
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_stage1_validate_extracts_clean_problem_and_strips_preamble():
    val = _load("validate_code_corpus")
    raw_md = (
        "Let's craft a problem inspired by the provided snippet for scientific computing.\n\n"
        "## Problem Description\n"
        "Write a Python function `solve_ode(y0, dt)` that integrates dy/dt = -y for 10 steps "
        "and prints the final numerical value accurately without interactive input.\n\n"
        "## Solution\n"
        "```python\n"
        "def solve_ode(y0, dt):\n"
        "    y = y0\n"
        "    for _ in range(10):\n"
        "        y *= (1.0 - dt)\n"
        "    return y\n"
        "print(f'{solve_ode(1.0, 0.05):.6f}')\n"
        "```\n"
    )
    res = val.validate_one(1, {"problem_id": "p1", "response": raw_md}, "response", "test", 5.0, True)
    assert res["status"] == "passed"
    assert res["usable"] is True
    assert res["preamble_stripped"] is True
    assert res["problem_description"].startswith("## Problem Description")
    assert "solve_ode" in [f["name"] for f in res["ast_info"]["top_functions"]]


def test_stage3_strict_symbol_extraction_avoids_prose_false_positives():
    ej = _load("exec_and_judge_untruncated")
    label_ast = {
        "top_functions": [
            {"name": "Simulation", "args": []},
            {"name": "compute_energy", "args": ["x"]},
            {"name": "helper_detail", "args": []},
        ],
        "top_classes": [{"name": "LatticeState"}],
    }
    pdesc = (
        "In this Simulation of a physical system, implement `compute_energy(x)` and "
        "class LatticeState to evaluate potential energy."
    )
    req = ej.find_required_symbols_strict(pdesc, label_ast)
    assert "compute_energy" in req
    assert "LatticeState" in req
    assert "Simulation" not in req
    assert "helper_detail" not in req


def test_stage2_endpoint_spec_and_round_robin_interleave():
    sw = _load("sweep_student_sse")
    eps = [
        sw.parse_endpoint_spec("nodeA=http://127.0.0.1:8001/v1|m1|EMPTY|2", 1),
        sw.parse_endpoint_spec("nodeB=http://127.0.0.1:8002/v1|m1|EMPTY|1", 2),
    ]
    slots = [e.label for e in sw.interleave_endpoints(eps)]
    assert slots == ["nodeA", "nodeB", "nodeA"]


def test_stage5_json_parsing_and_3axis_prompt():
    scr = _load("screen_toxic_multimodel")
    parsed = scr.parse_json_obj("```json\n{\"overall_bucket\": \"TRUE_STUDENT_CAPABILITY_GAP\", \"keep_for_sft_teacher\": true}\n```")
    assert parsed is not None
    assert parsed["overall_bucket"] == "TRUE_STUDENT_CAPABILITY_GAP"
    assert "INDEPENDENT 3-AXIS AUDIT" in scr.SYSTEM_PROMPT_V2
    prompt = scr.build_user_prompt({"problem_id": "p9", "problem_description": "Solve x^2=4", "label_code": "print(2)"})
    assert "Problem ID: p9" in prompt


def test_stage7_export_verified_splits_handles_brand_leak_and_clean_export(tmp_path: Path):
    ver = _load("verify_and_export_sft")
    probs = {
        "clean_ok": {"problem_id": "clean_ok", "problem_description": "Let's craft a problem inspired by the provided snippet.\n## Problem Description\nCompute 1+1."},
        "brand_bad": {"problem_id": "brand_bad", "problem_description": "## Problem Description\nCompute 2+2."},
        "exec_bad": {"problem_id": "exec_bad", "problem_description": "## Problem Description\nCompute 3+3."},
    }
    rollouts = {
        "clean_ok": {
            "server_model": "teacher-v1",
            "finish_reason": "stop",
            "reasoning_content": "Step 1: add 1 and 1 cleanly.",
            "content": "```python\nprint(2)\n```",
        },
        "brand_bad": {
            "server_model": "teacher-v1",
            "finish_reason": "stop",
            "reasoning_content": "As ChatGPT, I will solve 2+2.",
            "content": "```python\nprint(4)\n```",
        },
        "exec_bad": {
            "server_model": "teacher-v1",
            "finish_reason": "stop",
            "reasoning_content": "Trying...",
            "content": "```python\nraise RuntimeError('boom')\n```",
        },
    }
    execs = {
        "clean_ok": {"exec_passed": True, "exec_status": "passed"},
        "brand_bad": {"exec_passed": True, "exec_status": "passed"},
        "exec_bad": {"exec_passed": False, "exec_status": "runtime_error", "exc_type": "RuntimeError"},
    }
    verdicts = {
        "clean_ok": {"ok": True, "parsed": {"verified_correct": True, "problem_broken": False}},
        "brand_bad": {"ok": True, "parsed": {"verified_correct": True, "problem_broken": False}},
    }

    out_dir = tmp_path / "verified"
    summary = ver.export_verified_splits(
        probs=probs,
        rollouts=rollouts,
        execs=execs,
        verdicts=verdicts,
        out_dir=out_dir,
        strip_preamble=True,
    )
    assert summary["verified_sft_clean"] == 1
    assert summary["brand_leak_recoverable"] == 1
    assert summary["both_failed_for_analysis"] == 1

    train_rows = [json.loads(ln) for ln in (out_dir / "train_openai_verified.jsonl").read_text().splitlines() if ln.strip()]
    assert len(train_rows) == 1
    assert train_rows[0]["id"] == "clean_ok"
    assert train_rows[0]["messages"][1]["content"] == "## Problem Description\nCompute 1+1."
    assert train_rows[0]["messages"][2]["reasoning_content"].startswith("Step 1")
    assert set(train_rows[0].keys()) == {"id", "messages"}


def test_stage7b_step0_exec_diff_detects_constant_ratios_and_unique_label_ids(tmp_path: Path):
    s0 = _load("rescue_step0_and_diff")
    label_code = (
        "import math\n"
        "def compute_angular_freq(period_list):\n"
        "    secret_omega_accumulator = [2.0 * math.pi / p for p in period_list]\n"
        "    return secret_omega_accumulator\n"
        "print(*(f'{v:.6f}' for v in compute_angular_freq([1.0, 2.0, 4.0])))\n"
    )
    student_code = (
        "def compute_angular_freq(period_list):\n"
        "    return [1.0 / p for p in period_list]\n"
        "print(*(f'{v:.6f}' for v in compute_angular_freq([1.0, 2.0, 4.0])))\n"
    )
    pdesc = "Implement `compute_angular_freq(period_list)` returning angular frequencies."
    uniq = s0.extract_unique_label_identifiers(label_code, pdesc)
    assert "secret_omega_accumulator" in uniq
    assert "compute_angular_freq" not in uniq

    ratio = s0.detect_constant_ratio([1.0, 0.5, 0.25], [2 * math.pi, math.pi, 0.5 * math.pi])
    assert ratio is not None
    assert ratio["known_constant"] == "1/(2*pi)"

    seeds_f = tmp_path / "clean_seeds.jsonl"
    out_f = tmp_path / "exec_diff.jsonl"
    seeds_f.write_text(
        json.dumps({
            "problem_id": "dual_1",
            "problem_description": pdesc,
            "label_code": label_code,
            "student_code": student_code,
            "teacher_code": "raise ValueError('bad grid')",
        }) + "\n",
        encoding="utf-8",
    )
    rc = s0.run_exec_diff_mode(argparse.Namespace(seeds_jsonl=seeds_f, out_jsonl=out_f, jobs=2, timeout=5.0))
    assert rc == 0
    diff_row = json.loads(out_f.read_text(encoding="utf-8").strip())
    assert diff_row["label_passed"] is True
    assert diff_row["student_diff"]["constant_ratio"]["known_constant"] == "1/(2*pi)"
    assert diff_row["teacher_diff"]["exc"]["exc_type"] == "ValueError"


def test_stage7b_step2_pink_elephant_and_diagnosis_scrubbers():
    s2 = _load("rescue_step2_neutral_specs")
    pdesc = "Compute kinetic energy on a 1D periodic lattice of length L = 10.0."
    uniq_ids = ["internal_hamiltonian_cache"]

    leaked_diag = {
        "scientific_hint": {
            "root_cause": "Missed factor in internal_hamiltonian_cache compared to label.py with 3.1415926.",
            "method_direction": "Use ```python\nnp.fft.fftfreq()\n```",
            "invariants_to_check": ["Energy conservation"],
        }
    }
    viols = s2.mechanical_scrub_diagnosis(leaked_diag, pdesc, uniq_ids)
    assert any(v.startswith("label_id:internal_hamiltonian_cache") for v in viols)
    assert any("magic_float:3.1415926" == v for v in viols)
    assert any("forbidden:" in v for v in viols)

    bad_bullets = [
        "Note: avoid the common mistake from your previous attempt and never mention this hint.",
        "Use angular wavevectors k_n = 2 * pi * n / L.",
    ]
    nviols = s2.check_neutral_violations(bad_bullets, pdesc, uniq_ids)
    assert len(nviols) >= 3

    clean_bullets = [
        "Wavevectors on a periodic domain of length L follow k_n = 2 * pi * n / L for integer modes.",
        "Ensemble averages divide the total squared fluctuation by the total mode count N.",
    ]
    assert s2.check_neutral_violations(clean_bullets, pdesc, uniq_ids) == []


def test_stage7b_step3_and_step4_six_gates_strip_specs_and_pick_shortest(tmp_path: Path):
    s3 = _load("rescue_step3_generate_v2")
    s4 = _load("rescue_step4_six_gates")

    orig_problem = "## Problem Description\nImplement `square_sum(n)` printing sum_{k=1..n} k^2 for n=5."
    aug_prompt = s3.build_arm_a_v2_prompt(orig_problem, ["Closed-form sum is n*(n+1)*(2*n+1)//6.", "Print integer stdout for n=5."])
    assert "### Technical & Mathematical Specifications" in aug_prompt

    # AST clone check: alpha-renaming a 20-line function must produce high similarity > 0.85
    ref_long = "\n".join(["def solve_fn(arr):"] + [f"    x_{i} = {i} * 2 + 1" for i in range(18)] + ["    return x_17\nprint(solve_fn([1]))"])
    clone_long = "\n".join(["def my_solver(vec):"] + [f"    y_{i} = {i} * 2 + 1" for i in range(18)] + ["    return y_17\nprint(my_solver([1]))"])
    sim, n_lines = s4.normalized_ast_similarity(clone_long, ref_long)
    assert n_lines > 15 and sim > 0.85

    seeds_f = tmp_path / "seeds.jsonl"
    gens_f = tmp_path / "gens.jsonl"
    seeds_dict = {
        "hard_p1": {
            "problem_id": "hard_p1",
            "problem_description": orig_problem,
            "label_code": "print(sum(k*k for k in range(1, 6)))\n",
        }
    }
    seeds_f.write_text(json.dumps(seeds_dict["hard_p1"]) + "\n", encoding="utf-8")

    # 3 candidate generations:
    # sample 0: passes exec, but leaks "technical specifications" (Gate 4A meta-leak FAIL)
    # sample 1: spotless & longer (1,200 rtok)
    # sample 2: spotless & shorter (450 rtok) -> MUST WIN!
    good_code = "def square_sum(n):\n    return n * (n + 1) * (2 * n + 1) // 6\nprint(square_sum(5))\n"
    gens = [
        {
            "problem_id": "hard_p1",
            "sample_idx": 0,
            "reasoning_effort": "medium",
            "finish_reason": "stop",
            "reasoning_tokens": 300,
            "reasoning_content": "According to the technical specifications, we use closed-form.",
            "content": f"```python\n{good_code}```",
            "candidate_code": good_code,
        },
        {
            "problem_id": "hard_p1",
            "sample_idx": 1,
            "reasoning_effort": "medium",
            "finish_reason": "stop",
            "reasoning_tokens": 1200,
            "reasoning_content": "Deriving sum of squares by telescoping cubic differences (k+1)^3 - k^3...",
            "content": f"```python\n{good_code}```",
            "candidate_code": good_code,
        },
        {
            "problem_id": "hard_p1",
            "sample_idx": 2,
            "reasoning_effort": "low",
            "finish_reason": "stop",
            "reasoning_tokens": 450,
            "reasoning_content": "By induction, sum_{k=1}^n k^2 = n(n+1)(2n+1)/6. Evaluating at n=5 gives 55.",
            "content": f"```python\n{good_code}```",
            "candidate_code": good_code,
        },
    ]
    gens_f.write_text("\n".join(json.dumps(g) for g in gens) + "\n", encoding="utf-8")

    rc = s4.run_sandbox_mode(
        argparse.Namespace(seeds_jsonl=seeds_f, generations_jsonl=gens_f, out_dir=tmp_path, jobs=2, timeout=5.0)
    )
    assert rc == 0
    sgs = [json.loads(l) for l in (tmp_path / "sandbox_gates.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    assert sgs[0]["meta_leak_hits"], "Expected Gate 4A to catch 'technical specifications' meta-leak"
    assert sgs[1]["gate1_exec_pass"] is True and not sgs[1]["meta_leak_hits"]
    assert sgs[2]["gate1_exec_pass"] is True and not sgs[2]["meta_leak_hits"]

    merged = [{**sg, "reasoning_content": g["reasoning_content"], "content": g["content"], "candidate_code": g["candidate_code"]} for sg, g in zip(sgs, gens)]
    blind_ok = {
        "no_peeking_or_hindsight": True,
        "no_unexplained_jump": True,
        "think_code_consistent": True,
        "scientifically_correct": True,
        "overall_pass": True,
    }
    oracle_ok = {"matches_reference_oracle": True}
    blind_map = {("hard_p1", i): blind_ok for i in range(3)}
    oracle_map = {("hard_p1", i): oracle_ok for i in range(3)}

    _, winners, admitted_sft = s4.select_spotless_winners(seeds_dict, merged, blind_map, oracle_map)
    assert len(winners) == 1
    assert winners[0]["sample_idx"] == 2, "Expected shortest spotless trace (450 rtok) to win"
    assert admitted_sft[0]["messages"][1]["content"] == orig_problem, "Supplementary specs MUST be stripped from exported user prompt"
    assert "Technical & Mathematical Specifications" not in admitted_sft[0]["messages"][1]["content"]
