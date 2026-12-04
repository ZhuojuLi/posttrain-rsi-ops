"""Offline regression tests for parallel DS Data QA Toolbelt & Harness (RSI v1.1)."""
from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "rsi"))

import data_qa_harness as harness  # noqa: E402
import data_qa_tools as tools  # noqa: E402
import swift_data_gate as gate  # noqa: E402


def _write_jsonl(path: Path, rows: list[dict]) -> Path:
    path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")
    return path


def _sample_dataset(tmp_path: Path) -> tuple[Path, Path, Path]:
    train_rows = [
        {
            "images": [],
            "messages": [
                {"role": "system", "content": "You are a 3D Three.js agent."},
                {"role": "user", "content": "Build a clean rotating cube."},
                {"role": "assistant", "content": "<think>\nBuild cube mesh.\n</think>\n\nDone.", "loss": True},
            ],
        },
        {
            "images": [],
            "messages": [
                {"role": "system", "content": "You are a Blender assistant."},
                {"role": "user", "content": "How does an apple compare to an orange?"},
                {
                    "role": "assistant",
                    "content": "<think>\n\n</think>\n\n```python\nimport bpy\nbpy.ops.mesh.primitive_cube_add(size=1)\nobj.scale = (w / 2, h / 2, d / 2)\nmat.diffuse_color = (1, 0, 0, 1)\n```",
                    "loss": True,
                },
            ],
        },
        {
            "images": [],
            "messages": [
                {"role": "system", "content": "Solve the synthetic mathematical task exactly."},
                {"role": "user", "content": "Synthetic task seed (identity only): 1001. Find 2+2."},
                {"role": "assistant", "content": "<think>\n\n</think>", "loss": False},
                {"role": "assistant", "content": "Reasoning leaked outside think tag. " + ("analysis " * 40), "loss": True},
            ],
        },
        {
            "images": [],
            "messages": [
                {"role": "system", "content": "You are an agent."},
                {"role": "user", "content": "Check server with " + "sk" + "-ant-api03-" + "Ab3Cd9Ef7Gh2Jk5Mn8Pq4Rs6Tu1Vw0XyZ9aB8cD7eF6gH5"},
                {"role": "assistant", "content": "<think>\nChecking.\n</think>", "loss": True},
                {"role": "tool_call", "content": json.dumps({"name": "bash", "arguments": {"command": "cd /Users/corp-eng/work/internal-ops-1"}}), "loss": True},
            ],
        },
    ]
    val_rows = [
        {
            "images": [],
            "messages": [
                {"role": "system", "content": "You are a 3D agent."},
                {"role": "user", "content": "Completely disjoint validation prompt."},
                {"role": "assistant", "content": "<think>\nPlan.\n</think>\n\nOK.", "loss": True},
            ],
        }
    ]
    src_idx_rows = [
        {"bucket": "C_3d_multiturn", "model": "threejs", "source_id": "t0"},
        {"bucket": "D2_blendnet_prior", "model": "blendnet", "source_id": "t1"},
        {"bucket": "B_coding", "model": "qwen36_thinking-tmax", "source_id": "t2"},
        {"bucket": "A2_bigcleaner_agent", "model": "deepseek", "source_id": "t3"},
    ]
    train_p = _write_jsonl(tmp_path / "train.jsonl", train_rows)
    val_p = _write_jsonl(tmp_path / "val.jsonl", val_rows)
    idx_p = _write_jsonl(tmp_path / "source_index.jsonl", src_idx_rows)
    return train_p, val_p, idx_p


def test_prep_fetch_query_and_credential_redaction(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    train_p, val_p, idx_p = _sample_dataset(tmp_path)
    prep_dir = tmp_path / "prep"
    manifest = tools.run_prep(
        dataset=train_p,
        prep_dir=prep_dir,
        val_dataset=val_p,
        source_index=idx_p,
        samples_per_slice=2,
    )
    assert manifest["reached_eof"] is True
    assert manifest["rows_scanned"] == 4
    assert manifest["input_sha256"] and len(manifest["input_sha256"]) == 64
    assert len(manifest["slices"]) == 4
    assert manifest["val_overlap"]["exact_first_user_hits"] == 0
    assert manifest["global_p0_counts"].get("split_empty_think_externalization") == 1
    assert manifest["global_semantic_signal_counts"].get("blender_viewport_diffuse_only") == 1
    assert manifest["global_semantic_signal_counts"].get("blender_size1_half_scale_bug") == 1
    assert manifest["global_semantic_signal_counts"].get("d2_non_modeling_qa_prompt") == 1
    assert manifest["global_semantic_signal_counts"].get("coding_contains_synthetic_math") == 1
    assert manifest["global_semantic_signal_counts"].get("ends_with_tool_call") == 1
    assert manifest["global_semantic_signal_counts"].get("corp_or_customer_path_leak") == 1
    assert manifest["global_audit_rule_counts"].get("credential_leak") == 1

    # Ensure raw credential never appears in digest or fetch output
    a2_digest = (prep_dir / "slices" / "A2_bigcleaner_agent" / "samples_digest.md").read_text(encoding="utf-8")
    assert ("sk" + "-ant-api03-") not in a2_digest
    assert "<redacted_credential_text" in a2_digest

    rc = tools.main(["fetch", "--prep-dir", str(prep_dir), "--rows", "3", "--mode", "turns", "--max-chars", "40"])
    assert rc == 0
    out = capsys.readouterr().out
    assert ("sk" + "-ant-api03-") not in out
    assert "<redacted_credential_text" in out
    assert "explicit_preview_truncation" in out

    rc_q = tools.main(["query", "--prep-dir", str(prep_dir), "--slice", "D2_blendnet_prior", "--flag", "d2_non_modeling_qa_prompt"])
    assert rc_q == 0
    q_doc = json.loads(capsys.readouterr().out)
    assert q_doc["returned"] == 1
    assert q_doc["rows"][0]["row"] == 1


def test_promoted_swift_gate_rules() -> None:
    # 1. compaction_summary_only_target
    row_comp = {
        "channel": "3d_multiturn",
        "messages": [
            {"role": "user", "content": "Compact this session."},
            {"role": "assistant", "content": "<analysis>step 1</analysis><summary>done</summary>", "loss": True},
        ],
    }
    codes = {c for c, _ in gate.validate_row(row_comp)}
    assert "compaction_summary_only_target" in codes

    # 2. blender_legacy_3x_api inside tool_call in 3d_multiturn
    row_bld_tc = {
        "channel": "3d_multiturn",
        "messages": [
            {"role": "user", "content": "Build scene"},
            {"role": "assistant", "content": "<think>\nWrite script.\n</think>", "loss": True},
            {
                "role": "tool_call",
                "content": json.dumps({"name": "Write", "arguments": {"content": "import bpy\nmat.blend_method = 'BLEND'"}}),
                "loss": True,
            },
        ],
    }
    codes_tc = {c for c, _ in gate.validate_row(row_bld_tc)}
    assert "blender_legacy_3x_api" in codes_tc

    # 3. empty_user_turn
    row_empty_u = {
        "channel": "general_qa",
        "messages": [
            {"role": "user", "content": "   "},
            {"role": "assistant", "content": "<think>\nHi.\n</think>\n\nHello.", "loss": True},
        ],
    }
    codes_u = {c for c, _ in gate.validate_row(row_empty_u)}
    assert "empty_user_turn" in codes_u


def test_parallel_harness_request_receipt_immutability_and_symlink_guard(tmp_path: Path) -> None:
    ds = _write_jsonl(
        tmp_path / "clean.jsonl",
        [
            {
                "channel": "3d_multiturn",
                "messages": [
                    {"role": "system", "content": "3D agent"},
                    {"role": "user", "content": "Make a sphere"},
                    {"role": "assistant", "content": "<think>\nMake sphere.\n</think>\n\nDone.", "loss": True},
                ],
            },
            {
                "channel": "coding",
                "messages": [
                    {"role": "system", "content": "Coding agent"},
                    {"role": "user", "content": "Write mul(a,b)"},
                    {"role": "assistant", "content": "<think>\nReturn a*b.\n</think>\n\n```python\ndef mul(a, b):\n    return a * b\n```", "loss": True},
                ],
            },
        ],
    )

    mock_worker = tmp_path / "mock_worker.py"
    mock_worker.write_text(
        """import json, os, sys
from pathlib import Path
s_id, s_dir, _ = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3])
assert os.environ.get("CLAUDE_KIMI_CONFIG_DIR", "").startswith(str(s_dir))
assert os.environ.get("CLAUDE_DEEPSEEK_CONFIG_DIR", "").startswith(str(s_dir))
assert os.environ.get("LLM_GATEWAY_SKIP_PREFLIGHT") == "1"
model_name = os.environ.get("MOCK_MODEL", "kimi-k3.1-pro")
rep = {
    "slice_id": s_id,
    "verdict": "pass",
    "scores": {"completion": 4.8, "reasoning": 4.7, "protocol": 4.9, "purity": 4.8, "rsi_value": 4.6},
    "summary_zh": "clean slice",
    "issues": [],
    "gold_examples": [{"row": 0, "why_good_zh": "clean"}],
    "new_python_checks_to_promote": [{"name": "demo_rule", "severity": "P2", "why_zh": "demo", "sketch": "check x"}],
}
(s_dir / "slice_report.json").write_text(json.dumps(rep), encoding="utf-8")
print(json.dumps({"is_error": False, "session_id": f"sid-{s_id}", "num_turns": 3, "modelUsage": {model_name: {"inputTokens": 200, "cacheReadInputTokens": 300, "outputTokens": 120}}}))
""",
        encoding="utf-8",
    )

    out_dir = tmp_path / "qa_run"
    rcpt_path = tmp_path / "ds_data_qa_receipt.json"
    rcpt, rc = harness.run_harness(
        dataset=ds,
        out_dir=out_dir,
        receipt_output=rcpt_path,
        workers=2,
        worker_timeout=15.0,
        worker_cmd_override=[sys.executable, str(mock_worker)],
    )
    assert rc == 0
    assert rcpt["status"] == "pass"
    assert rcpt["provider"] == "kimi"
    assert rcpt["model"] == "kimi-k3.1-pro"
    assert rcpt["slices_ok"] == 2
    assert rcpt["token_usage_total"]["total_tokens"] == 1240
    assert rcpt["token_usage_total"]["cache_read_input_tokens"] == 600
    assert (out_dir / "QA_REPORT.md").is_file()
    assert (out_dir / "qa_report.json").is_file()
    assert (out_dir / "prep" / "slices" / "3d_multiturn" / "SLICE_QA.md").is_file()
    assert rcpt_path.is_file()

    # --resume reuses completed verified slices without re-invoking worker
    rcpt_res, rc_res = harness.run_harness(
        dataset=ds,
        out_dir=out_dir,
        receipt_output=tmp_path / "ds_data_qa_receipt_resume.json",
        workers=2,
        resume=True,
        worker_cmd_override=[sys.executable, "-c", "raise SystemExit(99)"],
    )
    assert rc_res == 0
    assert rcpt_res["slices_ok"] == 2

    # Gate 3 SHA-256 binding verification (pass vs mismatch vs blocked)
    man_ok = {"data_sha256": rcpt["input_sha256"]}
    assert harness.verify_data_qa_receipt_binding(man_ok, rcpt)["binding_ok"] is True
    assert harness.verify_data_qa_receipt_binding({"data_sha256": "0" * 64}, rcpt)["binding_ok"] is False
    assert harness.verify_data_qa_receipt_binding(man_ok, {**rcpt, "status": "blocked"})["binding_ok"] is False

    # Refuses overwriting existing different receipt
    with pytest.raises(RuntimeError, match="overwrite"):
        harness._write_immutable_receipt(rcpt_path, {**rcpt, "status": "blocked"})

    # Refuses symlink output path
    real_dir = tmp_path / "real_out"
    real_dir.mkdir()
    link_dir = tmp_path / "link_out"
    link_dir.symlink_to(real_dir, target_is_directory=True)
    with pytest.raises(ValueError, match="symlink"):
        harness.run_harness(
            dataset=ds,
            out_dir=link_dir / "run",
            workers=1,
            dry_run=True,
        )

    # Model drift must return exit code 3 (incomplete)
    env_drift = {"MOCK_MODEL": "claude-sonnet-4-5"}
    old_val = None
    import os
    old_val = os.environ.get("MOCK_MODEL")
    os.environ.update(env_drift)
    try:
        rcpt_d, rc_d = harness.run_harness(
            dataset=ds,
            out_dir=tmp_path / "qa_drift",
            workers=2,
            worker_timeout=15.0,
            worker_cmd_override=[sys.executable, str(mock_worker)],
            require_deepseek_model=True,
        )
        assert rc_d == 3
        assert rcpt_d["status"] == "incomplete"
        assert len(rcpt_d["failed_slices"]) == 2
    finally:
        if old_val is None:
            os.environ.pop("MOCK_MODEL", None)
        else:
            os.environ["MOCK_MODEL"] = old_val


def test_harness_cli_self_test_and_request_dry_run(tmp_path: Path) -> None:
    res = subprocess.run(
        [sys.executable, str(REPO_ROOT / "rsi" / "data_qa_harness.py"), "--self-test"],
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert res.returncode == 0, res.stderr
    assert json.loads(res.stdout)["status"] == "pass"

    train_p, _, _ = _sample_dataset(tmp_path)
    req_p = tmp_path / "req.json"
    out_rcpt = tmp_path / "dry_receipt.json"
    req_p.write_text(
        json.dumps({"dataset": str(train_p), "out_dir": str(tmp_path / "dry_out"), "workers": 4, "dry_run": True}),
        encoding="utf-8",
    )
    res2 = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "rsi" / "data_qa_harness.py"),
            "--request",
            str(req_p),
            "--output",
            str(out_rcpt),
        ],
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert res2.returncode == 0, res2.stderr
    doc = json.loads(res2.stdout)
    assert doc["status"] == "dry_run_ok"
    assert out_rcpt.is_file()

    # Provider / model pool mismatch must be rejected in BOTH directions (no silent API pool swap!)
    with pytest.raises(ValueError, match="Provider/model mismatch"):
        harness.run_harness(
            dataset=train_p,
            out_dir=tmp_path / "mismatch_out_1",
            provider="kimi",
            model="deepseek-v4.1-flash-1017",
            dry_run=True,
        )
    with pytest.raises(ValueError, match="Provider/model mismatch"):
        harness.run_harness(
            dataset=train_p,
            out_dir=tmp_path / "mismatch_out_2",
            provider="deepseek",
            model="kimi-k3.1-pro",
            dry_run=True,
        )
