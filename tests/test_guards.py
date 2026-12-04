import copy
import io
import json

from agentfork.adapters import agy, claude
from agentfork.cli import main
from agentfork.core.config import DEFAULT_CONFIG
from agentfork.guards.scope_guard import check_scope_guard
from agentfork.guards.secret_guard import check_secret_guard, scan_text_for_secrets


def test_secret_guard_blocks_live_patterns_and_allows_placeholders():
    fake_sk = "sk" + "-projAbCdEfGhIjKlMnOpQrStUvWx9999"
    fake_gh = "gh" + "p_" + "AbCdEfGhIjKlMnOpQrStUvWx123456"
    fake_pem = "-----BEGIN " + "OPENSSH PRIVATE KEY-----\nabc"

    assert scan_text_for_secrets(f"API_KEY={fake_sk}") == ["OpenAI/Anthropic API key"]
    assert scan_text_for_secrets(f"token: {fake_gh}") == ["GitHub personal access token"]
    assert scan_text_for_secrets(fake_pem) == ["private key block"]

    # Safe placeholders should NOT trigger false positives
    assert scan_text_for_secrets("API_KEY=" + "sk" + "-test-fake-your_example_placeholder_key_123456") == []
    assert scan_text_for_secrets("token=" + "gh" + "p_example_dummy_value_placeholder") == []

    # Hook deny reason must never echo back the secret string itself
    res = check_secret_guard("write_file", {"Path": "out.md", "Content": fake_sk}, DEFAULT_CONFIG)
    assert res is not None and res["decision"] == "deny"
    assert fake_sk not in res["reason"]


def test_scope_guard_blocks_protected_paths_and_shell_mutations():
    cfg = copy.deepcopy(DEFAULT_CONFIG)
    cfg["protected_paths"] = ["**/decisions.md", "/frozen/eval/*"]

    # Blocked direct edit to decisions.md
    r1 = check_scope_guard("edit_file", {"Path": "/repo/shared/proj/decisions.md", "Replacement": "x"}, cfg)
    assert r1 is not None and r1["decision"] == "deny"

    # Blocked shell redirect to protected path
    r2 = check_scope_guard("run_command", {"CommandLine": "echo hi >> /repo/shared/proj/decisions.md"}, cfg)
    assert r2 is not None and r2["decision"] == "deny"

    # Allowed read-only shell inspection of protected path
    r3 = check_scope_guard("run_command", {"CommandLine": "cat /repo/shared/proj/decisions.md"}, cfg)
    assert r3 is None

    # Allowed normal edit outside protected paths
    r4 = check_scope_guard("write_file", {"Path": "/repo/shared/proj/inbox/proposal.md", "Content": "ok"}, cfg)
    assert r4 is None


def test_guards_wired_into_agy_and_claude_pre_tool_hooks():
    cfg = copy.deepcopy(DEFAULT_CONFIG)
    cfg["protected_paths"] = ["**/decisions.md"]
    fake_sk = "sk" + "-antAbCdEfGhIjKlMnOpQrStUvWx7777"

    # AGY blocks secret write
    r_agy = agy.handle_pre_tool_use(
        {"toolCall": {"name": "write_file", "args": {"Path": "report.md", "Content": fake_sk}}},
        cfg,
    )
    assert r_agy["decision"] == "deny"
    assert "Secret Guard" in r_agy["reason"]

    # Claude blocks protected path edit
    r_claude = claude.handle_claude_pre_tool_use(
        {"tool_name": "Edit", "tool_input": {"file_path": "shared/3d/decisions.md", "new_string": "changed"}},
        cfg,
    )
    assert r_claude["decision"] == "deny"
    assert r_claude["hookSpecificOutput"]["permissionDecision"] == "deny"


def test_cli_hook_claude_pre_tool_use_roundtrip(monkeypatch, capsys):
    fake_gh = "gh" + "p_" + "ZzYyXxWwVvUuTtSsRrQqPpOo123456"
    payload = json.dumps({"tool_name": "Write", "tool_input": {"file_path": "a.txt", "content": fake_gh}})
    monkeypatch.setattr("sys.stdin", io.StringIO(payload))
    rc = main(["hook", "claude", "pre-tool-use"])
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    assert out["decision"] == "deny"
