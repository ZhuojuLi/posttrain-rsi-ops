"""Unit tests for rsi/return_audit.py and rsi/red.py v2 return_audit integration."""
from __future__ import annotations

import json
import os
from pathlib import Path
import sys
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
RSI_DIR = REPO_ROOT / "rsi"
if str(RSI_DIR) not in sys.path:
    sys.path.insert(0, str(RSI_DIR))

import red  # noqa: E402
import return_audit as ra  # noqa: E402


def _make_oai_sse(
    *,
    model: str = "eval-platform-model",
    reasoning: str = "",
    content: str = "",
    tool_calls: list[tuple[str, str]] | None = None,
    finish_reason: str = "stop",
) -> dict:
    chunks: list[str] = []
    if reasoning:
        chunks.append(
            "data: "
            + json.dumps({
                "object": "chat.completion.chunk",
                "model": model,
                "choices": [{"index": 0, "delta": {"role": "assistant", "reasoning": reasoning}, "finish_reason": None}],
            })
        )
    if content:
        chunks.append(
            "data: "
            + json.dumps({
                "object": "chat.completion.chunk",
                "model": model,
                "choices": [{"index": 0, "delta": {"content": content}, "finish_reason": None}],
            })
        )
    for idx, (name, args) in enumerate(tool_calls or []):
        chunks.append(
            "data: "
            + json.dumps({
                "object": "chat.completion.chunk",
                "model": model,
                "choices": [{
                    "index": 0,
                    "delta": {"tool_calls": [{"index": idx, "id": f"call_{idx}", "function": {"name": name, "arguments": args}}]},
                    "finish_reason": None,
                }],
            })
        )
    chunks.append(
        "data: "
        + json.dumps({
            "object": "chat.completion.chunk",
            "model": model,
            "choices": [{"index": 0, "delta": {}, "finish_reason": finish_reason}],
            "usage": {"prompt_tokens": 100, "completion_tokens": 40, "total_tokens": 140},
        })
    )
    chunks.append("data: [DONE]")
    return {"response": chunks, "elapsed": 1.25}


def _make_anthropic_sse(
    *,
    model: str = "claude-sonnet-4-6",
    thinking: str = "",
    text: str = "",
    tool_uses: list[tuple[str, dict]] | None = None,
    stop_reason: str = "end_turn",
) -> list[str]:
    chunks = [
        "event: message_start\ndata: " + json.dumps({"type": "message_start", "message": {"model": model, "usage": {"input_tokens": 50}}}),
    ]
    bidx = 0
    if thinking:
        chunks.append("data: " + json.dumps({"type": "content_block_start", "index": bidx, "content_block": {"type": "thinking", "thinking": ""}}))
        chunks.append("data: " + json.dumps({"type": "content_block_delta", "index": bidx, "delta": {"type": "thinking_delta", "thinking": thinking}}))
        bidx += 1
    if text:
        chunks.append("data: " + json.dumps({"type": "content_block_start", "index": bidx, "content_block": {"type": "text", "text": ""}}))
        chunks.append("data: " + json.dumps({"type": "content_block_delta", "index": bidx, "delta": {"type": "text_delta", "text": text}}))
        bidx += 1
    for name, inp in tool_uses or []:
        chunks.append("data: " + json.dumps({"type": "content_block_start", "index": bidx, "content_block": {"type": "tool_use", "id": f"tu_{bidx}", "name": name, "input": {}}}))
        chunks.append("data: " + json.dumps({"type": "content_block_delta", "index": bidx, "delta": {"type": "input_json_delta", "partial_json": json.dumps(inp)}}))
        bidx += 1
    chunks.append("data: " + json.dumps({"type": "message_delta", "delta": {"stop_reason": stop_reason}, "usage": {"output_tokens": 25}}))
    return chunks


def test_parse_dual_protocol_and_health_flags():
    declared = {"shell", "write_file"}
    # 1. OpenAI with undeclared tool + bad json + (no content) leak
    oai = _make_oai_sse(
        reasoning="think",
        content="(no content)",
        tool_calls=[("ghost_tool", "{bad json"), ("write_file", '{"path": "a.py"}')],
        finish_reason="tool_calls",
    )
    parsed = ra.parse_stream_response(oai, declared_tools=declared)
    assert parsed["protocol"] == "openai"
    assert parsed["has_no_content_leak"] is True
    assert parsed["undeclared_tools"] == ["ghost_tool"]
    assert parsed["invalid_tool_json_count"] == 1
    assert parsed["is_parallel_tool_call"] is True

    # 2. Anthropic JSON-encoded string (like sota_resp) with tool_use & thinking
    ant_str = json.dumps(_make_anthropic_sse(
        model="claude-sonnet-4-6",
        thinking="check status",
        text="running exec",
        tool_uses=[("shell", {"cmd": "ls"})],
        stop_reason="tool_use",
    ))
    parsed_ant = ra.parse_stream_response(ant_str, declared_tools=declared)
    assert parsed_ant["protocol"] == "anthropic"
    assert parsed_ant["models"] == ["claude-sonnet-4-6"]
    assert parsed_ant["finish_reason"] == "tool_use"
    assert parsed_ant["reasoning_chars"] == len("check status")
    assert parsed_ant["content_chars"] == len("running exec")
    assert parsed_ant["tool_call_names"] == ["shell"]
    assert parsed_ant["invalid_tool_json_count"] == 0
    assert parsed_ant["undeclared_tools"] == []


def test_parse_judge_detail_unreverses_polarity_accurately():
    judge_norm = {
        "result": "G",
        "is_reverse": False,
        "response": [
            '```json\n{"correctness": "Response_1", "completeness": "Response_2", '
            '"helpfulness": "Equally_Good", "instruction_following": "Response_1", '
            '"context_coherence": "Equally_Good"}\n```'
        ],
    }
    p1 = ra.parse_judge_detail(judge_norm)
    assert p1["verdict"] == "G"
    assert p1["dimensions"] == {
        "correctness": "G",
        "completeness": "B",
        "helpfulness": "S",
        "instruction_following": "G",
        "context_coherence": "S",
    }

    # Same raw Response_1/Response_2 strings when is_reverse=True MUST flip G <-> B!
    judge_rev = dict(judge_norm, result="B", is_reverse=True)
    p2 = ra.parse_judge_detail(judge_rev)
    assert p2["verdict"] == "B"
    assert p2["dimensions"]["correctness"] == "B"
    assert p2["dimensions"]["completeness"] == "G"
    assert p2["dimensions"]["helpfulness"] == "S"


def test_stage1_audit_and_red_ingest_integration(tmp_path: Path):
    ceph_path = tmp_path / "797999" / "dynamic_20260828.jsonl"
    ceph_path.parent.mkdir(parents=True)

    fake_secret = "sk" + "-live-AbCdEfGhIjKlMnOpQrStUvWxYz123456"
    rows = [
        {
            "id": "case-oai-001",
            "channel_id": 43,
            "eval_method": "completion",
            "headers": {"Authorization": f"Bearer {fake_secret}"},
            "token_name": "internal_secret_token",
            "data": {
                "messages": [
                    {"role": "system", "content": "You are a PPT assistant."},
                    {"role": "user", "content": f"Update slides with key {fake_secret} and export cleanly."},
                ],
                "tools": [
                    {"type": "function", "function": {"name": "patch_pptd"}},
                    {"type": "function", "function": {"name": "shell"}},
                ],
                "max_tokens": 8192,
                "reasoning_effort": "high",
            },
            "result": _make_oai_sse(
                reasoning="Check file first",
                content="Checking slide state.",
                tool_calls=[("shell", '{"cmd": "ls"}')],
                finish_reason="tool_calls",
            ),
            "submit_top_result": _make_oai_sse(
                reasoning="x" * 3500,
                content="(no content)",
                tool_calls=[("shell", '{"cmd": "ls"}')],
                finish_reason="tool_calls",
            ),
            "sota_resp": json.dumps(_make_oai_sse(
                model="cross-family-judge",
                reasoning="Batch patch all 3 slides",
                content="Patching 3 slides in parallel.",
                tool_calls=[
                    ("patch_pptd", '{"slide": 1}'),
                    ("patch_pptd", '{"slide": 2}'),
                    ("patch_pptd", '{"slide": 3}'),
                ],
                finish_reason="tool_calls",
            )["response"]),
            "gsb_detail_submit_top": {
                "result": "G",
                "is_reverse": False,
                "response": ['{"correctness":"Response_1","completeness":"Equally_Good","helpfulness":"Response_1","instruction_following":"Response_1","context_coherence":"Equally_Good"}'],
            },
            "gsb_detail_sota": {
                "result": "B",
                "is_reverse": True,
                "response": ['{"correctness":"Equally_Good","completeness":"Response_1","helpfulness":"Response_1","instruction_following":"Response_1","context_coherence":"Equally_Good"}'],
            },
        },
        {
            "id": "case-ant-002",
            "channel_id": 280,
            "eval_method": "claude",
            "data": {
                "messages": [{"role": "user", "content": "Task already completed, confirm status."}],
                "tools": [{"name": "exec"}],
                "max_tokens": 4096,
            },
            "result": {"response": _make_anthropic_sse(model="eval-platform-model", thinking="All done.", text="Completed cleanly.", stop_reason="end_turn")},
            "submit_top_result": {"response": _make_anthropic_sse(model="eval-platform-model", thinking="Check again", tool_uses=[("exec", {"cmd": "ls"})], stop_reason="tool_use")},
            "sota_resp": json.dumps(_make_anthropic_sse(model="claude-sonnet-4-6", tool_uses=[("exec", {"cmd": "ls"})], stop_reason="tool_use")),
            "gsb_detail_submit_top": {
                "result": "G",
                "is_reverse": True,
                "response": ['{"correctness":"Response_2","completeness":"Equally_Good","helpfulness":"Response_2","instruction_following":"Response_2","context_coherence":"Response_2"}'],
            },
            "gsb_detail_sota": {
                "result": "G",
                "is_reverse": False,
                "response": ['{"correctness":"Response_1","completeness":"Equally_Good","helpfulness":"Response_1","instruction_following":"Equally_Good","context_coherence":"Response_1"}'],
            },
        },
    ]
    ceph_path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    out_dir = tmp_path / "audit_out"
    receipt_path = tmp_path / "audit_receipt.json"
    receipt, rc = ra.run_return_audit_pipeline(
        submit_id="797999",
        ceph_jsonl=ceph_path,
        out_dir=out_dir,
        output_receipt=receipt_path,
    )
    assert rc == 0
    assert receipt["status"] == "pass"
    assert receipt["gsb_20_counts"] == {"G": 2, "S": 0, "B": 0}
    assert receipt["gsb_20_sota_counts"] == {"G": 1, "S": 0, "B": 1}

    # Verify zero credential leak across ALL written files
    for fname in ("return_audit.json", "RETURN_AUDIT_REPORT.md", "case_dossiers.md", "forbidden_keys.json"):
        txt = (out_dir / fname).read_text(encoding="utf-8")
        assert fake_secret not in txt, f"Secret leaked in {fname}!"
        assert "internal_secret_token" not in txt
    assert fake_secret not in receipt_path.read_text(encoding="utf-8")

    audit_doc = json.loads((out_dir / "return_audit.json").read_text(encoding="utf-8"))
    assert audit_doc["summary"]["sota_models"] == {"claude-sonnet-4-6": 1, "cross-family-judge": 1}
    assert audit_doc["summary"]["arm_macro"]["submit_top"]["no_content_leaks"] == 1
    assert audit_doc["summary"]["arm_macro"]["ours"]["no_content_leaks"] == 0
    assert "lower_tool_parallelism_vs_sota" in audit_doc["cases"][0]["diagnostic_tags"]
    assert "clean_stop_win" in audit_doc["cases"][1]["diagnostic_tags"]

    # Verify forbidden_keys.json is non-empty and marked do_not_train=True
    forb = json.loads((out_dir / "forbidden_keys.json").read_text(encoding="utf-8"))
    assert forb["do_not_train"] is True
    assert forb["unique_key_count"] >= 2

    # Verify red.py ingest_round accepts v2 return_audit.json seamlessly!
    result_path = tmp_path / "result.json"
    result_path.write_text(
        json.dumps({
            "submit_id": "797999",
            "datasets": [{"file": str(ceph_path), "valid_rows": 2, "invalid_lines": []}],
            "published_rankings": [{
                "track": "default",
                "dataset": "0",
                "rank": 1,
                "metrics": {"total_case": "300", "gsb": "90:130:80", "baseline_submit_id": "797732", "dataset_version": "20261204000000"},
            }],
        }),
        encoding="utf-8",
    )
    round_dir = tmp_path / "rounds" / "r-test-797999"
    manifest, weakness = red.ingest_round(
        suite="test-797999",
        policy="test-policy",
        result_path=result_path,
        audit_path=out_dir / "return_audit.json",
        out_dir=round_dir,
        allowed_roots_override={tmp_path / "rounds"},
    )
    assert len(manifest["cases"]) == 2
    causes = {f["cause"] for f in weakness["findings"]}
    assert "ceph20_sota_judge_loss" in causes
    assert "platform_gsb_bad_vs_797732" in causes


def test_symlink_refusal_and_immutable_receipt_and_mocked_stage2(tmp_path: Path):
    ceph_path = tmp_path / "797888" / "dynamic_20260828.jsonl"
    ceph_path.parent.mkdir(parents=True)
    row = {
        "id": "case-warn-001",
        "channel_id": 183,
        "eval_method": "completion",
        "data": {"messages": [{"role": "user", "content": "Say hi"}], "max_tokens": 16},
        "result": _make_oai_sse(reasoning="thinking too long...", content="", finish_reason="length"),
        "submit_top_result": _make_oai_sse(content="Hi!", finish_reason="stop"),
        "gsb_detail_submit_top": {"result": "B", "is_reverse": False, "response": ['{"correctness":"Response_2"}']},
    }
    ceph_path.write_text(json.dumps(row) + "\n", encoding="utf-8")

    # 1. Symlink out-dir must be refused
    real_dir = tmp_path / "real_out"
    real_dir.mkdir()
    sym_dir = tmp_path / "sym_out"
    sym_dir.symlink_to(real_dir)
    with pytest.raises(ValueError, match="symlink"):
        ra.run_return_audit_pipeline(submit_id="797888", ceph_jsonl=ceph_path, out_dir=sym_dir)

    # 2. Mocked Stage-2 DeepSeek worker runs end-to-end and returns rc=4 (flagged_review due to length_cut)
    mock_worker = tmp_path / "mock_worker.py"
    mock_worker.write_text(
        """#!/usr/bin/env python3
import json, pathlib, sys
review_dir, out_json = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2])
assert (review_dir / "case_dossiers.md").is_file()
doc = {
  "submit_id": "797888",
  "overall_verdict": "mixed_needs_targeted_fix",
  "training_health_assessment_zh": "小预算题发生 length 截断，需补极短思考直答正例。",
  "strengths_to_preserve": [],
  "serving_or_template_fixes": [],
  "per_case_autopsy": [{
    "case_idx": 1, "vs_top": "B", "vs_sota": None,
    "repair_owner": "model_posttrain",
    "what_happened_zh": "max_tokens=16 下思考吃光预算",
    "why_won_or_lost_zh": "空正文截断失分",
    "action_zh": "补充短预算直答正例"
  }],
  "targeted_data_specs": [{
    "spec_id": "tiny_budget_direct_reply",
    "priority": "P0",
    "domain": "direct_answer",
    "evidence_case_indices": [1],
    "capability_gap_zh": "超短输出预算下思考未及时收敛",
    "positive_behavior_zh": "极短思考后直接输出完整答案",
    "negative_antipattern_zh": "在简单问候上长篇思考导致截断",
    "suggested_count": 32,
    "acceptance_check_zh": "tiny_budget 截断率=0%",
    "do_not_copy_benchmark_prompt": True
  }]
}
out_json.write_text(json.dumps(doc, ensure_ascii=False, indent=2), encoding="utf-8")
print(json.dumps({"is_error": False, "session_id": "sess-mock-1", "modelUsage": {"deepseek-r1": {"inputTokens": 100, "outputTokens": 50}}}))
""",
        encoding="utf-8",
    )
    out_dir = tmp_path / "stage2_out"
    rec_path = tmp_path / "stage2_receipt.json"
    receipt, rc = ra.run_return_audit_pipeline(
        submit_id="797888",
        ceph_jsonl=ceph_path,
        out_dir=out_dir,
        deep_review="deepseek",
        output_receipt=rec_path,
        worker_cmd_override=[sys.executable, str(mock_worker)],
    )
    assert rc == 4  # flagged_review because of length_cut warning
    assert receipt["status"] == "flagged_review"
    assert receipt["deep_review"]["ok"] is True
    assert receipt["deep_review"]["targeted_data_specs_count"] == 1
    report_txt = (out_dir / "RETURN_AUDIT_REPORT.md").read_text(encoding="utf-8")
    assert "tiny_budget_direct_reply" in report_txt
    assert "Stage-2 深度语义尸检与定向造数蓝图" in report_txt

    # 3. Immutable receipt refuses overwriting with different content
    with pytest.raises(RuntimeError, match="overwrite"):
        ra._write_immutable_receipt(rec_path, {"tampered": True})
