import json
import os
import subprocess
import pytest

from agentfork.cli import main
from agentfork.core.config import DEFAULT_CONFIG
from agentfork.workflows.blind_research import (
    parse_researcher_spec,
    run_blind_research,
    verify_research_run,
)


def test_parse_researcher_spec():
    s1 = parse_researcher_spec("agy:pro", 1)
    assert (s1.name, s1.cli, s1.model) == ("researcher-1", "agy", "pro")

    s2 = parse_researcher_spec("reviewer_b=codex:gpt-5", 2)
    assert (s2.name, s2.cli, s2.model) == ("reviewer_b", "codex", "gpt-5")

    s3 = parse_researcher_spec("claude", 3)
    assert (s3.name, s3.cli, s3.model) == ("researcher-3", "claude", "")


def test_blind_research_enforces_isolation_and_synthesizes(tmp_path):
    seen_prompts = {}

    def fake_runner(cmd, cwd, timeout):
        prompt = cmd[-1]
        if "stage=researcher-1 |" in prompt:
            seen_prompts["r1"] = prompt
            body = (
                "# Independent Report A\n\n"
                "## Executive Summary\nFinding A verified from primary benchmark at file.py:10 with exact denominator N=100.\n"
                "## Primary Evidence\nBench A shows 2.1x speedup under CP=1 with binpack enabled.\n"
                "## Sources\n- [brief](research-brief.md)\n"
            )
            return subprocess.CompletedProcess(cmd, 0, stdout=body, stderr="")
        if "stage=researcher-2 |" in prompt:
            seen_prompts["r2"] = prompt
            body = (
                "# Independent Report B\n\n"
                "## Executive Summary\nFinding B highlights memory pressure at 128K requiring TP=4 PP=2 and recomputation.\n"
                "## Primary Evidence\nMemory trace shows peak 68 GiB per rank on 80GB Hopper cards.\n"
                "## Sources\n- [brief](research-brief.md)\n"
            )
            return subprocess.CompletedProcess(cmd, 0, stdout=body, stderr="")
        if "stage=synthesize |" in prompt:
            seen_prompts["syn"] = prompt
            body = (
                "# Consolidated Synthesis\n\n"
                "## Consensus & Disagreements\nBoth agree CP=1 helps packing; Report A focuses on throughput while Report B highlights memory headroom.\n"
                "## Independent Reports\n- [Report A](researcher-1-report.md)\n- [Report B](researcher-2-report.md)\n"
            )
            return subprocess.CompletedProcess(cmd, 0, stdout=body, stderr="")
        raise AssertionError(f"Unexpected prompt: {prompt[:80]}")

    out_dir = tmp_path / "run-blind"
    summary = run_blind_research(
        "Long Context SFT Packing",
        ["Does CP>1 hurt packing?", "What memory envelope holds?"],
        cfg=DEFAULT_CONFIG,
        work_dir=str(tmp_path),
        out_dir=str(out_dir),
        runner=fake_runner,
    )

    assert summary["succeeded"] is True
    assert summary["verification"]["status"] == "ok"
    assert "BLIND ISOLATION" in seen_prompts["r1"]
    assert "BLIND ISOLATION" in seen_prompts["r2"]
    assert "Upstream Handoffs:" not in seen_prompts["r1"]
    assert "Upstream Handoffs:" not in seen_prompts["r2"]
    # Synthesizer sees BOTH independent reports
    assert "Finding A verified" in seen_prompts["syn"]
    assert "Finding B highlights" in seen_prompts["syn"]
    assert os.path.isfile(out_dir / "research-brief.md")
    assert os.path.isfile(out_dir / "manifest.json")
    assert os.path.isfile(out_dir / "README.md")


def test_verify_research_run_catches_placeholders_links_clones_and_secrets(tmp_path):
    rdir = tmp_path / "bad-run"
    rdir.mkdir()
    (rdir / "manifest.json").write_text(
        json.dumps({"report_files": ["a-report.md", "b-report.md"], "synthesis_file": "README.md"}),
        encoding="utf-8",
    )
    same_text = "Long enough body text for independent report testing. " * 4 + "\nSee [missing](no-such-file.md)\n"
    (rdir / "a-report.md").write_text(same_text, encoding="utf-8")
    (rdir / "b-report.md").write_text(same_text, encoding="utf-8")
    fake_secret = "sk-" + "liveAbCdEfGhIjKlMnOpQrStUvWx1234"
    (rdir / "README.md").write_text(
        f"# Synthesis\n【待完成】\nLeaked token {fake_secret}\n" + ("padding text " * 15),
        encoding="utf-8",
    )

    report = verify_research_run(str(rdir))
    assert report["status"] == "failed"
    joined = "\n".join(report["errors"])
    assert "Broken relative link" in joined
    assert "Non-independent identical reports" in joined
    assert "Unfinished placeholder" in joined
    assert "Potential secret detected" in joined


def test_cli_research_dry_run_and_verify(tmp_path, capsys):
    rc = main([
        "research", "run",
        "--topic", "Eval Strategy",
        "--question", "How to compare models fairly?",
        "--researcher", "agy:pro",
        "--researcher", "codex",
        "--cwd", str(tmp_path),
        "--dry-run", "--json",
    ])
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    assert out["succeeded"] is True
    assert [r["stage"] for r in out["results"]] == ["researcher-1", "researcher-2", "synthesize"]
