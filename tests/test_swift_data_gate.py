"""Unit tests for rsi/swift_data_gate.py (ms-swift 4.5.2 RSI data contract)."""
from __future__ import annotations

import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rsi import swift_data_gate as gate  # noqa: E402


def _clean_agent_row():
    return {
        "channel": "3d_multiturn",
        "tools": json.dumps([
            {
                "type": "function",
                "function": {
                    "name": "Bash",
                    "description": "Run shell command",
                    "parameters": {"type": "object", "properties": {"command": {"type": "string"}}, "required": ["command"]},
                },
            }
        ]),
        "messages": [
            {"role": "system", "content": "You are a 3D agent."},
            {"role": "user", "content": "<image>Build a lantern pavilion."},
            {"role": "assistant", "content": "<think>\nPlan geometry and lighting.\n</think>\n", "loss": True},
            {"role": "tool_call", "content": '{"name": "Bash", "arguments": {"command": "ls"}}', "loss": True},
            {"role": "tool_response", "content": '{"status": "ok", "img": "<image>"}'},
            {"role": "assistant", "content": "<think>\nPreview looks clean.\n</think>\n\nDone.", "loss": True},
        ],
        "images": ["/tmp/ref.png", "/tmp/out.png"],
    }


def test_clean_agent_row_passes():
    issues = gate.validate_row(_clean_agent_row(), mode="sft", require_channel=True)
    assert issues == []


def test_duplicate_tools_in_system_and_top_level_blocked():
    r = _clean_agent_row()
    r["messages"][0]["content"] = "# Tools\n\n<tools>\n{}\n</tools>"
    codes = {c for c, _ in gate.validate_row(r)}
    assert "duplicate_tools_in_system_and_top_level" in codes


def test_parallel_tool_call_loss_mismatch_blocked():
    r = _clean_agent_row()
    r["messages"].insert(
        4,
        {"role": "tool_call", "content": '{"name": "Bash", "arguments": {"command": "pwd"}}', "loss": False},
    )
    codes = {c for c, _ in gate.validate_row(r)}
    assert "parallel_tool_call_loss_mismatch" in codes


def test_terminal_bench_warning_and_legacy_slash_think_blocked():
    r = {
        "channel": "coding",
        "messages": [
            {"role": "system", "content": "/think"},
            {"role": "user", "content": "Previous response had warnings:\nWARNINGS: - Extra text detected"},
            {"role": "assistant", "content": "<think>\n\n</think>\n\n```js\nconst x = 1", "loss": True},
        ],
    }
    codes = {c for c, _ in gate.validate_row(r)}
    assert "legacy_slash_think_system" in codes
    assert "terminal_bench_warning_leak" in codes
    assert "visible_unclosed_code_fence" in codes


def test_math_channel_frontend_and_unfilled_placeholder_blocked():
    r = {
        "channel": "math_stem",
        "messages": [
            {"role": "user", "content": "Solve in [city]"},
            {
                "role": "assistant",
                "content": "<think>\nOk\n</think>\n\n```html\n<!DOCTYPE html><div>[city]</div>\n```",
                "loss": True,
            },
        ],
    }
    codes = {c for c, _ in gate.validate_row(r)}
    assert "math_channel_contains_frontend_code" in codes
    assert "unfilled_bracket_placeholder" in codes


def test_private_ops_and_no_content_and_sys_reminder_blocked():
    r = {
        "channel": "swe_agent",
        "messages": [
            {"role": "user", "content": "Fix bug"},
            {"role": "assistant", "content": "<system-reminder>compact now</system-reminder>", "loss": True},
            {"role": "user", "content": "Continue"},
            {
                "role": "assistant",
                "content": "<think>\nSaw (no content) on /opt/internal-cluster/user_a/run_v3\n</think>\n\nDone.",
                "loss": True,
            },
        ],
    }
    codes = {c for c, _ in gate.validate_row(r)}
    assert "assistant_starts_with_system_reminder" in codes
    assert "trainable_no_content_placeholder" in codes
    assert "private_infra_or_ops_leak" in codes


def test_dpo_contract_enforced():
    r = _clean_agent_row()
    r["rejected_response"] = [{"role": "user", "content": "illegal"}, {"role": "assistant", "content": "bad"}]
    codes = {c for c, _ in gate.validate_row(r, mode="dpo")}
    assert "dpo_rejected_contains_user" in codes


def test_audit_jsonl_detects_exact_dup_and_channel_stats(tmp_path: Path):
    p = tmp_path / "sample.jsonl"
    row = _clean_agent_row()
    line = json.dumps(row, ensure_ascii=False)
    p.write_text(line + "\n" + line + "\n", encoding="utf-8")
    rep = gate.audit_jsonl(p, mode="sft", require_channel=True)
    assert rep["status"] == "pass"
    assert rep["rows"] == 2
    assert rep["channels"] == {"3d_multiturn": 2}
    assert rep["p1_defects"]["exact_duplicate_row"] == 1
