"""Offline unit tests for code-corpus-sft-refinery (0 external API calls)."""

from __future__ import annotations

import importlib.util
import json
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
