import json
from agentfork.adapters import agy, claude
from agentfork.core.config import DEFAULT_CONFIG


def test_agy_pre_tool_use_blocks_4x_custom_agents():
    # 1. define_subagent blocked
    r1 = agy.handle_pre_tool_use({"toolCall": {"name": "define_subagent", "args": {"Name": "my-agent"}}}, DEFAULT_CONFIG)
    assert r1["decision"] == "deny"
    assert "4x" in r1["reason"]

    # 2. Custom TypeName blocked
    r2 = agy.handle_pre_tool_use(
        {"toolCall": {"name": "invoke_subagent", "args": {"TypeName": "fast-scout", "Role": "Scout", "Prompt": "scan"}}},
        DEFAULT_CONFIG,
    )
    assert r2["decision"] == "deny"

    # 3. CLI `agy --agent custom` blocked
    r3 = agy.handle_pre_tool_use(
        {"toolCall": {"name": "run_command", "args": {"CommandLine": "agy -p --agent custom 'hi'"}}},
        DEFAULT_CONFIG,
    )
    assert r3["decision"] == "deny"


def test_agy_pre_tool_use_routes_lightweight_builtin_to_flash():
    r = agy.handle_pre_tool_use(
        {
            "modelName": "gemini-4-hydrogen-tiered-high",
            "toolCall": {
                "name": "invoke_subagent",
                "args": {"TypeName": "research", "Role": "Codebase Scout", "Prompt": "Find line ranges"},
            },
        },
        DEFAULT_CONFIG,
    )
    assert r["decision"] == "allow"
    assert r["overwrite"]["Model"] == "flash"

    # High-stakes role stays on inherit
    r2 = agy.handle_pre_tool_use(
        {
            "modelName": "gemini-4-hydrogen-tiered-high",
            "toolCall": {
                "name": "invoke_subagent",
                "args": {"TypeName": "self", "Role": "Core Algorithm Architect", "Prompt": "Design solver"},
            },
        },
        DEFAULT_CONFIG,
    )
    assert r2 == {"decision": "allow"}


def test_agy_post_invocation_180k_dedup_and_reset(tmp_path):
    tp = tmp_path / "t.jsonl"
    sp = str(tmp_path / "state.json")
    tp.write_text(json.dumps({"type": "PLANNER_RESPONSE", "input_tokens": 10_000, "cache_read_tokens": 180_000}) + "\n")

    # Top-level -> user_markdown with empty systemMessage (0 tokens)
    r1 = agy.handle_post_invocation(
        {"conversationId": "c1", "transcriptPath": str(tp)},
        DEFAULT_CONFIG,
        state_path=sp,
        subagent_override=False,
    )
    assert r1["injectSteps"][0]["systemMessage"]["systemMessage"] == ""
    assert "190k" in r1["injectSteps"][0]["systemMessage"]["metadata"]["user_markdown"]

    # Same tier -> deduped
    r2 = agy.handle_post_invocation(
        {"conversationId": "c1", "transcriptPath": str(tp)},
        DEFAULT_CONFIG,
        state_path=sp,
        subagent_override=False,
    )
    assert r2 == {}

    # Compact drops below 140k -> resets
    with tp.open("a") as f:
        f.write(json.dumps({"type": "PLANNER_RESPONSE", "input_tokens": 5_000, "cache_read_tokens": 35_000}) + "\n")
    assert agy.handle_post_invocation(
        {"conversationId": "c1", "transcriptPath": str(tp)},
        DEFAULT_CONFIG,
        state_path=sp,
        subagent_override=False,
    ) == {}

    # Subagent at 270k -> urgent systemMessage handoff
    with tp.open("a") as f:
        f.write(json.dumps({"type": "PLANNER_RESPONSE", "input_tokens": 10_000, "cache_read_tokens": 260_000}) + "\n")
    r3 = agy.handle_post_invocation(
        {"conversationId": "c1", "transcriptPath": str(tp)},
        DEFAULT_CONFIG,
        state_path=sp,
        subagent_override=True,
    )
    assert "Urgent" in r3["injectSteps"][0]["systemMessage"]["systemMessage"]


def test_claude_hook_fires_at_180k(tmp_path):
    tp = tmp_path / "claude.jsonl"
    sp = str(tmp_path / "state.json")
    tp.write_text(json.dumps({
        "type": "assistant",
        "message": {"usage": {"input_tokens": 20_000, "cache_read_input_tokens": 170_000, "output_tokens": 200}},
    }) + "\n")
    r = claude.handle_claude_hook({"session_id": "s1", "transcript_path": str(tp)}, DEFAULT_CONFIG, state_path=sp)
    assert "190k" in r["systemMessage"]
