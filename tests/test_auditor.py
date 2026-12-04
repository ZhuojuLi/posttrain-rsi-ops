from agentfork.core.auditor import evaluate_alerts
from agentfork.core.config import DEFAULT_CONFIG


def _make_diag(sessions):
    return {
        "generated_at": "2026-11-30 12:00:00 CST",
        "day": "2026-11-30",
        "targets": ["agy", "claude", "codex", "pi"],
        "summary": {
            "active_sessions_today": len(sessions),
            "total_tokens": sum(s["tot"] for s in sessions),
            "uncached_tokens": 0,
            "cached_tokens": 0,
            "cache_rate_pct": 90.0,
            "output_tokens": 0,
            "burn_10m": sum(s["tok_10m"] for s in sessions),
            "burn_2h": sum(s["tot"] for s in sessions),
            "by_cli": {},
            "by_model": {},
        },
        "sessions": sessions,
    }


def test_normal_code_reads_under_200k_do_not_false_alarm():
    sess = {
        "cli": "agy",
        "cid": "b8849991",
        "status": "IDLE",
        "window": "",
        "tot": 4_400_000,
        "tok_10m": 0,
        "turns_10m": 0,
        "over200k": 0,
        "max_ctx": 195_000,
        "poll_30m": 0,
        "read_30m": 35,
        "data_read_30m": 2,
        "code_read_30m": 33,
        "top_read_30m": ["README.md", 3],
        "models": {"gemini-4-neon-medium": 4_400_000},
    }
    alerts = evaluate_alerts(_make_diag([sess]), DEFAULT_CONFIG)
    assert alerts == []


def test_data_log_naked_read_triggers_alert():
    sess = {
        "cli": "agy",
        "cid": "deadbeef",
        "status": "RUN",
        "window": "tmux agy:1.1",
        "tot": 5_000_000,
        "tok_10m": 1_000_000,
        "turns_10m": 2,
        "over200k": 0,
        "max_ctx": 150_000,
        "poll_30m": 0,
        "read_30m": 25,
        "data_read_30m": 22,
        "code_read_30m": 3,
        "top_read_30m": ["train.log", 22],
        "models": {"gemini-4-neon-medium": 5_000_000},
    }
    alerts = evaluate_alerts(_make_diag([sess]), DEFAULT_CONFIG)
    assert len(alerts) == 1
    assert alerts[0]["key"] == "read_data:agy:deadbeef"
    assert "train.log" in alerts[0]["text"]


def test_over200k_merges_top_read_hint_and_suppresses_duplicate_code_read():
    sess = {
        "cli": "agy",
        "cid": "faa82077",
        "status": "RUN",
        "window": "tmux agy:1.1",
        "tot": 18_000_000,
        "tok_10m": 10_000_000,
        "turns_10m": 10,
        "over200k": 40,
        "max_ctx": 380_000,
        "poll_30m": 0,
        "read_30m": 90,
        "data_read_30m": 1,
        "code_read_30m": 89,
        "top_read_30m": ["team_runner_v5.py", 30],
        "models": {"gemini-4-hydrogen-tiered-high": 18_000_000},
    }
    alerts = evaluate_alerts(_make_diag([sess]), DEFAULT_CONFIG)
    keys = [a["key"] for a in alerts]
    assert keys == ["over200k:agy:faa82077"]
    assert "team_runner_v5.py" in alerts[0]["text"]
