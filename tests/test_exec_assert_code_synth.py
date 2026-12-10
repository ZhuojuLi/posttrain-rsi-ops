"""Offline unit tests for exec-assert-code-synth (0 external API calls, 0 GPU)."""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "skills" / "exec-assert-code-synth" / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, SCRIPTS_DIR / f"{name}.py")
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_xml_4tag_parsing_and_nested_scaffold_rejection():
    syn = _load("synth_and_repair_exec_assert")
    valid_xml = (
        '<meta>{"title": "Harmonic Energy", "domain": "physics_md", "required_functions": ["energy"]}</meta>\n'
        "<problem>Implement `energy(k, x)` returning 0.5 * k * x**2.</problem>\n"
        "<reference_code>\n```python\ndef energy(k, x):\n    return 0.5 * k * (x ** 2)\n```\n</reference_code>\n"
        "<test_suite>\n```python\nassert energy(2.0, 3.0) == 9.0\n```\n</test_suite>"
    )
    parsed = syn.parse_xml_synth(valid_xml)
    assert parsed is not None
    assert parsed["title"] == "Harmonic Energy"
    assert parsed["required_functions"] == ["energy"]

    # Nested `<meta>` tag leaked inside `<problem>` must be rejected
    nested_leak = valid_xml.replace("Implement `energy(k, x)`", "Implement <meta>leaked</meta> `energy(k, x)`")
    assert syn.parse_xml_synth(nested_leak) is None


def test_strategy_rotation_avoids_wrap_around_collision_on_divisible_seed_counts():
    syn = _load("synth_and_repair_exec_assert")
    # When num_seeds == 6 (divisible by 3 strategies), g_idx=0 and g_idx=6 hit seed 0,
    # so strategy index MUST rotate from 0 to 1 instead of repeating 0!
    s0 = syn.build_strategy_index(0, num_seeds=6, num_strats=3)
    s6 = syn.build_strategy_index(6, num_seeds=6, num_strats=3)
    s12 = syn.build_strategy_index(12, num_seeds=6, num_strats=3)
    assert len({s0, s6, s12}) == 3


def test_ast_stub_mutation_gate_blocks_trivial_asserts_and_admits_rigorous_suite():
    syn = _load("synth_and_repair_exec_assert")
    ref_code = "def kinetic_energy(m, v):\n    return 0.5 * m * (v ** 2)\n"

    # Trivial test suite that passes even when kinetic_energy returns None!
    trivial_rec = {
        "synth_id": "triv_1",
        "ok": True,
        "problem_description": "Compute kinetic energy.",
        "reference_solution": ref_code,
        "test_suite": "\n".join([f"assert kinetic_energy(1.0, {i}.0) is None or True" for i in range(6)]),
    }
    r_triv = syn.eval_sandbox_record(trivial_rec, min_asserts=5, timeout=5.0)
    assert r_triv["verified_usable"] is False
    assert r_triv["fail_reason"] == "trivial_tests_passed_on_stub"

    # Rigorous 6-assert invariant suite fails on `return None` stub and passes on reference
    rigorous_rec = {
        "synth_id": "rig_1",
        "ok": True,
        "problem_description": "Compute kinetic energy `kinetic_energy(m, v)`.",
        "reference_solution": ref_code,
        "test_suite": (
            "assert kinetic_energy(2.0, 0.0) == 0.0\n"
            "assert abs(kinetic_energy(2.0, 3.0) - 9.0) < 1e-12\n"
            "assert abs(kinetic_energy(2.0, -3.0) - kinetic_energy(2.0, 3.0)) < 1e-12\n"
            "assert abs(kinetic_energy(2.0, 6.0) - 4.0 * kinetic_energy(2.0, 3.0)) < 1e-12\n"
            "assert abs(kinetic_energy(4.0, 3.0) - 2.0 * kinetic_energy(2.0, 3.0)) < 1e-12\n"
            "assert kinetic_energy(1.5, 2.5) > 0.0\n"
        ),
    }
    r_good = syn.eval_sandbox_record(rigorous_rec, min_asserts=5, timeout=5.0)
    assert r_good["verified_usable"] is True
    assert r_good["assert_count"] == 6


def test_verifier_template_module_isolation_and_traceback_tail_preservation():
    vt = _load("verifier_template")

    # 1) Candidate includes a failing `__main__` demo block, while function itself is 100% accurate.
    # Module isolation (`__name__ == "candidate_solution"`) MUST pass!
    pred_with_main_demo = (
        "```python\n"
        "def cube(x):\n"
        "    return x * x * x\n\n"
        "if __name__ == '__main__':\n"
        "    raise AssertionError('self-demo should not execute during official test_suite')\n"
        "```"
    )
    v_rec = {
        "uuid": "u-iso-1",
        "id": "iso-1",
        "verify_mode": "executable_assert",
        "test_suite": "assert cube(3) == 27\nassert cube(-2) == -8\n",
    }
    res_ok = vt.verify_one(pred_with_main_demo, v_rec, timeout=5.0)
    assert res_ok["passed"] is True
    assert res_ok["score"] == 1.0

    # 2) Long recursive call stack (>1,600 chars) must preserve final AssertionError via `err[-800:]`
    deep_fail_suite = (
        "def _recurse(d):\n"
        "    if d > 0:\n"
        "        return _recurse(d - 1)\n"
        "    assert cube(2) == 999, 'SENTINEL_TAIL_ASSERT_42'\n"
        "_recurse(25)\n"
    )
    res_fail = vt.verify_one(pred_with_main_demo, {**v_rec, "test_suite": deep_fail_suite}, timeout=5.0)
    assert res_fail["passed"] is False
    assert "SENTINEL_TAIL_ASSERT_42" in res_fail["stderr"]


def test_65k_4bucket_zpd_tier_classification_and_50_50_interleave():
    scr = _load("screen_student_65k")
    probs = {
        "sevol_1": {"track": "evol_seed"},
        "sevol_2": {"track": "evol_seed"},
        "srepo_1": {"track": "repo_grounded"},
        "srepo_2": {"track": "repo_grounded"},
    }
    ordered = scr.interleave_tracks_50_50(probs)
    assert ordered == ["sevol_1", "srepo_1", "sevol_2", "srepo_2"]

    assert scr.classify_zpd_tier(False, 65536, True, 12000) == "hard_zpd"
    assert scr.classify_zpd_tier(True, 42000, True, 12000) == "overthink_compress"
    assert scr.classify_zpd_tier(True, 26000, True, 10000) == "overthink_compress"
    assert scr.classify_zpd_tier(True, 14000, True, 10000) == "general_verified"
    assert scr.classify_zpd_tier(None, 0, True, 10000) == "student_infra_err"
    assert scr.classify_zpd_tier(False, 10000, False, 10000) == "teacher_not_admitted"


def test_track_a1_pass4_mining_excludes_infra_errors(tmp_path: Path):
    mine = _load("mine_stock_zpd_tracks")
    pool_f = tmp_path / "pool.jsonl"
    roll_f = tmp_path / "rollouts.jsonl"
    out_d = tmp_path / "a1_out"

    pool_f.write_text(
        json.dumps({"problem_id": "p_solid", "required_symbols": ["f"]}) + "\n"
        + json.dumps({"problem_id": "p_fragile", "required_symbols": ["g"]}) + "\n",
        encoding="utf-8",
    )
    # p_solid has 2 clean passes + 1 infra_error (finish_reason=None) -> NOT fragile!
    # p_fragile has 1 clean pass + 1 runtime failure -> genuinely fragile!
    rolls = [
        {"problem_id": "p_solid", "sample_idx": 0, "finish_reason": "stop", "candidate_code": "def f(): return 1\nprint(f())"},
        {"problem_id": "p_solid", "sample_idx": 1, "finish_reason": "stop", "candidate_code": "def f(): return 1\nprint(f())"},
        {"problem_id": "p_solid", "sample_idx": 2, "finish_reason": None, "candidate_code": ""},
        {"problem_id": "p_fragile", "sample_idx": 0, "finish_reason": "stop", "candidate_code": "def g(): return 2\nprint(g())"},
        {"problem_id": "p_fragile", "sample_idx": 1, "finish_reason": "stop", "candidate_code": "def g(): raise ValueError('bad')\ng()"},
    ]
    roll_f.write_text("\n".join(json.dumps(r) for r in rolls) + "\n", encoding="utf-8")

    rc = mine.run_eval_a1(argparse.Namespace(pool_jsonl=pool_f, rollouts_jsonl=roll_f, out_dir=out_d, jobs=2, timeout=5.0))
    assert rc == 0
    fragile_ids = json.loads((out_d / "fragile_ids.json").read_text(encoding="utf-8"))
    assert fragile_ids == ["p_fragile"]


def test_5to1_mixer_and_single_directory_verifier_packaging(tmp_path: Path):
    mix = _load("mix_5to1_and_package_delivery")
    vt = _load("verifier_template")

    inc_f = tmp_path / "track_b_sft.jsonl"
    usable_f = tmp_path / "track_b_usable.jsonl"
    replay_f = tmp_path / "replay_pool.jsonl"
    frag_f = tmp_path / "fragile_ids.json"
    delivery_dir = tmp_path / "delivery_pack"

    usable_f.write_text(
        json.dumps({
            "synth_id": "tb_001",
            "required_functions": ["double_val"],
            "reference_solution": "def double_val(x):\n    return 2 * x\n",
            "test_suite": "\n".join([f"assert double_val({i}) == {2 * i}" for i in range(6)]),
        }) + "\n",
        encoding="utf-8",
    )
    inc_f.write_text(
        json.dumps({
            "id": "tb_001",
            "messages": [
                {"role": "system", "content": "sys"},
                {"role": "user", "content": "Let's craft a problem inspired by the provided snippet.\n## Problem Description\nImplement `double_val(x)` returning `2 * x`."},
                {
                    "role": "assistant",
                    "reasoning_content": "We multiply input x by 2 across scalar numeric inputs cleanly and verify edge cases at zero and negative integers.",
                    "content": "```python\nimport numpy as np\ndef double_val(x):\n    return 2 * x\n```",
                },
            ],
        }) + "\n",
        encoding="utf-8",
    )
    frag_f.write_text(json.dumps(["rep_fragile"]), encoding="utf-8")
    replay_rows = [
        {
            "problem_id": "rep_fragile",
            "correct": True,
            "student_exec_status": "passed",
            "student_finish_reason": "stop",
            "student_completion_tokens": 8000,
            "problem_description": "## Problem Description\nFragile item that must be excluded.",
            "student_reasoning": "Fragile reasoning trace that sometimes fails under Pass@4 sampling checks.",
            "student_response": "```python\ndef frag():\n    return 1\n```",
        },
        {
            "problem_id": "rep_clean",
            "correct": True,
            "student_exec_status": "passed",
            "student_finish_reason": "stop",
            "student_completion_tokens": 8000,
            "problem_description": "## Problem Description\nImplement `triple_val(x)` printing `triple_val(4)`.",
            "student_reasoning": "Multiply x by 3 and print triple_val(4) == 12 directly without interactive input.",
            "student_response": "```python\ndef triple_val(x):\n    return 3 * x\nprint(triple_val(4))\n```",
        },
    ]
    replay_f.write_text("\n".join(json.dumps(r) for r in replay_rows) + "\n", encoding="utf-8")

    rc = mix.main([
        "--increment-spec", f"track_b_exec_assert={inc_f}",
        "--track-b-usable", str(usable_f),
        "--replay-pool-jsonl", str(replay_f),
        "--exclude-fragile-json", str(frag_f),
        "--tokenizer-dir", "approx",
        "--target-ratio", "1.0",
        "--out-dir", str(delivery_dir),
    ])
    assert rc == 0
    assert (delivery_dir / "verifier.py").is_file()
    ledger = json.loads((delivery_dir / "ledger.json").read_text(encoding="utf-8"))
    assert ledger["total_rows"] == 2
    assert ledger["increment_rows"] == 1
    assert ledger["replay_rows"] == 1
    assert ledger["executable_assert_rows"] == 1

    ds_path = Path(ledger["dataset_path"])
    ver_path = Path(ledger["verifiers_path"])
    ds_rows = [json.loads(l) for l in ds_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    ver_rows = [json.loads(l) for l in ver_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    assert [r["uuid"] for r in ds_rows] == [v["uuid"] for v in ver_rows]
    assert "rep_fragile" not in {v["id"] for v in ver_rows}

    # Run standalone verifier self-test across the packaged delivery directory
    st_out = delivery_dir / "selftest_report"
    rc_ver = vt.main([
        "--verifiers", str(ver_path),
        "--dataset", str(ds_path),
        "--self-test",
        "--mode", "all",
        "--out-dir", str(st_out),
        "--jobs", "2",
    ])
    assert rc_ver == 0
    summary = json.loads((st_out / "summary.json").read_text(encoding="utf-8"))
    assert summary["evaluated"] == 2
    assert summary["passed"] == 2
    assert summary["pass_rate_pct"] == 100.0


def test_multi_assert_diag_and_numeric_perturbation_and_anti_homogeneity(tmp_path: Path):
    syn = _load("synth_and_repair_exec_assert")
    dist = _load("distill_and_assert_grade")

    # 1) [MULTI_ASSERT_DIAG] reports ALL failing top-level assertions in a single sandbox run
    broken_rec = {
        "synth_id": "multi_fail_1",
        "ok": True,
        "problem_description": "Implement `add_one(x)`.",
        "reference_solution": "def add_one(x):\n    return x + 2\n",
        "test_suite": (
            "assert add_one(0) == 1, 'ERR_FIRST_ASSERT'\n"
            "assert isinstance(add_one(1), int)\n"
            "assert add_one(10) == 11, 'ERR_THIRD_ASSERT'\n"
            "assert add_one(-1) == 0, 'ERR_FOURTH_ASSERT'\n"
            "assert add_one(5) > 0\n"
        ),
    }
    res_multi = syn.eval_sandbox_record(broken_rec, min_asserts=5, timeout=5.0, collect_all_asserts=True)
    assert res_multi["verified_usable"] is False
    assert "[MULTI_ASSERT_DIAG] 3/5 top-level assertions failed" in res_multi["stderr"]
    assert "ERR_FIRST_ASSERT" in res_multi["stderr"]
    assert "ERR_FOURTH_ASSERT" in res_multi["stderr"]

    # 2) --numeric-perturb-check blocks overly loose tolerances (e.g. < 1000.0) that fail Stub but pass *1.15+0.05 drift
    loose_rec = {
        "synth_id": "loose_tol_1",
        "ok": True,
        "problem_description": "Implement ` wave_speed(T, rho) `.",
        "reference_solution": "def wave_speed(T, rho):\n    return (T / rho) ** 0.5\n",
        "test_suite": "\n".join([f"assert abs(wave_speed({i + 1}.0, 1.0) - {(i + 1) ** 0.5}) < 500.0" for i in range(6)]),
    }
    assert syn.eval_sandbox_record(loose_rec, min_asserts=5, timeout=5.0, numeric_perturb_check=False)["verified_usable"] is True
    res_pert = syn.eval_sandbox_record(loose_rec, min_asserts=5, timeout=5.0, numeric_perturb_check=True)
    assert res_pert["verified_usable"] is False
    assert res_pert["fail_reason"] == "loose_tolerance_passed_on_numeric_perturbation"

    # 3) Variable-normalized AST Jaccard & per-topic cap enforce diversity in decontam
    code_1 = "def f(a, b):\n    c = a * a + b * b\n    return c ** 0.5\n"
    code_2 = "def renamed_hypot(x, y):\n    z = x * x + y * y\n    return z ** 0.5\n"
    assert syn.compute_normalized_ast_jaccard(code_1, code_2) > 0.90

    d_dir = tmp_path / "decontam_cap"
    d_dir.mkdir()
    usable_items = [
        {"synth_id": "s1", "topic_key": "scipy:01", "problem_description": "Unique problem alpha one", "reference_solution": code_1},
        {"synth_id": "s2", "topic_key": "scipy:01", "problem_description": "Unique problem alpha two", "reference_solution": code_2},
        {"synth_id": "s3", "topic_key": "scipy:01", "problem_description": "Unique problem alpha three", "reference_solution": "def g(n):\n    return sum(i*i for i in range(n))\n"},
    ]
    (d_dir / "scale_usable_problems.jsonl").write_text("\n".join(json.dumps(u) for u in usable_items) + "\n", encoding="utf-8")
    assert syn.main(["--mode", "decontam", "--out-dir", str(d_dir), "--max-per-topic", "1", "--max-ast-jaccard", "0.80"]) == 0
    kept = [json.loads(l) for l in (d_dir / "scale_usable_decontam.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    assert [k["synth_id"] for k in kept] == ["s1"]

    # 4) Intranet direct routing & deterministic dual-teacher mixing
    assert syn.is_direct_intranet_host("127.0.0.1") is True
    assert syn.is_direct_intranet_host("10.0.0.1") is True
    assert syn.is_direct_intranet_host("api.example.com") is False
    picks = {dist.select_teacher_for_item(f"item_{i}", "deepseek-v4.1-flash-1017", "kimi-k3.1-pro", 0.25) for i in range(40)}
    assert picks == {"deepseek-v4.1-flash-1017", "kimi-k3.1-pro"}

