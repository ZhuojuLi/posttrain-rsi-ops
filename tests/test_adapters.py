import json
from agentfork.adapters import agy, claude, codex, pi


def test_agy_parse_transcript_separates_data_and_code_reads(tmp_path):
    tp = tmp_path / "transcript.jsonl"
    rows = [
        {
            "type": "PLANNER_RESPONSE",
            "created_at": "2026-11-30T03:00:00Z",
            "model": "gemini-4-hydrogen-tiered-high",
            "input_tokens": 20_000,
            "cache_read_tokens": 210_000,
            "output_tokens": 500,
            "tool_calls": [
                {"name": "read_file", "args": {"Path": "/repo/app.py"}},
                {"name": "read_file", "args": {"Path": "/repo/train.jsonl"}},
                {"name": "read_file", "args": {"Path": "/repo/app.py"}},
            ],
        }
    ]
    tp.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")

    rec = agy.parse_transcript(
        str(tp),
        cid="abc12345",
        start_utc_str="2026-11-30T00:00:00",
        cut_10m_str="2026-11-30T02:55:00",
        cut_30m_str="2026-11-30T02:35:00",
        cut_2h_str="2026-11-30T01:05:00",
    )
    assert rec is not None
    assert rec.cli == "agy"
    assert rec.max_ctx == 230_000
    assert rec.over200k == 1
    assert rec.read_30m == 3
    assert rec.data_read_30m == 1
    assert rec.code_read_30m == 2
    assert rec.top_read_30m == ["app.py", 2]


def test_claude_parse_transcript(tmp_path):
    tp = tmp_path / "sess.jsonl"
    row = {
        "type": "assistant",
        "timestamp": "2026-11-30T03:05:00.000Z",
        "message": {
            "model": "claude-sonnet-4",
            "usage": {
                "input_tokens": 10_000,
                "cache_creation_input_tokens": 5_000,
                "cache_read_input_tokens": 190_000,
                "output_tokens": 800,
            },
            "content": [{"type": "tool_use", "name": "Read", "input": {"file_path": "/tmp/run.log"}}],
        },
    }
    tp.write_text(json.dumps(row) + "\n", encoding="utf-8")
    rec = claude.parse_transcript(
        str(tp),
        cid="c1",
        start_utc_str="2026-11-30T00:00:00",
        cut_10m_str="2026-11-30T03:00:00",
        cut_30m_str="2026-11-30T02:40:00",
        cut_2h_str="2026-11-30T01:00:00",
    )
    assert rec is not None
    assert rec.cli == "claude"
    assert rec.max_ctx == 205_000
    assert rec.over200k == 1
    assert rec.data_read_30m == 1


def test_codex_parse_transcript_dedups_repeated_token_count(tmp_path):
    tp = tmp_path / "rollout.jsonl"
    rows = [
        {"type": "turn_context", "timestamp": "2026-11-30T03:00:00Z", "payload": {"model": "gpt-5.3-codex"}},
        {
            "type": "event_msg",
            "timestamp": "2026-11-30T03:01:00Z",
            "payload": {
                "type": "token_count",
                "info": {
                    "total_token_usage": {"total_tokens": 50_000},
                    "last_token_usage": {"input_tokens": 49_500, "cached_input_tokens": 40_000, "output_tokens": 500},
                },
            },
        },
        # Duplicate snapshot with identical total_tokens must be ignored
        {
            "type": "event_msg",
            "timestamp": "2026-11-30T03:01:02Z",
            "payload": {
                "type": "token_count",
                "info": {
                    "total_token_usage": {"total_tokens": 50_000},
                    "last_token_usage": {"input_tokens": 49_500, "cached_input_tokens": 40_000, "output_tokens": 500},
                },
            },
        },
    ]
    tp.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    rec = codex.parse_transcript(
        str(tp),
        cid="x1",
        start_utc_str="2026-11-30T00:00:00",
        cut_10m_str="2026-11-30T02:55:00",
        cut_30m_str="2026-11-30T02:35:00",
        cut_2h_str="2026-11-30T01:05:00",
    )
    assert rec is not None
    assert rec.turns == 1
    assert rec.tot == 50_000
    assert rec.cac == 40_000
    assert rec.unc == 9_500
    assert "gpt-5.3-codex" in rec.models


def test_pi_parse_transcript(tmp_path):
    tp = tmp_path / "pi.jsonl"
    row = {
        "type": "message",
        "timestamp": "2026-11-30T03:05:00Z",
        "message": {
            "model": "codex-gpt-6.2-sol",
            "usage": {"input": 10_000, "cacheRead": 50_000, "cacheWrite": 0, "output": 300},
        },
    }
    tp.write_text(json.dumps(row) + "\n", encoding="utf-8")
    rec = pi.parse_transcript(
        str(tp),
        cid="p1",
        start_utc_str="2026-11-30T00:00:00",
        cut_10m_str="2026-11-30T03:00:00",
        cut_30m_str="2026-11-30T02:40:00",
        cut_2h_str="2026-11-30T01:00:00",
    )
    assert rec is not None
    assert rec.cli == "pi"
    assert rec.max_ctx == 60_000
    assert rec.tot == 60_300
