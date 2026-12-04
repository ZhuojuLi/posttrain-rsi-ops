from agentfork.core.triage import triage_task


def test_triage_small_task_routes_direct(tmp_path):
    d = triage_task("Fix a typo in README.md", work_dir=str(tmp_path))
    assert d.tier == "small"
    assert d.strategy == "direct"


def test_triage_readonly_small_question(tmp_path):
    d = triage_task("Explain what auditor.py does", work_dir=str(tmp_path))
    assert d.tier == "small"
    assert d.readonly is True


def test_triage_medium_task_routes_fast_3stage(tmp_path):
    d = triage_task("Implement pagination fix and add unit test", work_dir=str(tmp_path), verify_cmd="pytest -q")
    assert d.tier == "medium"
    assert d.strategy == "fast-3stage"


def test_triage_large_task_with_giant_file_routes_brain_dag(tmp_path):
    giant = tmp_path / "team_runner_v5.py"
    giant.write_text("# line\n" * 1000, encoding="utf-8")
    d = triage_task(
        "Refactor team_runner_v5.py into modular components and verify with pytest",
        work_dir=str(tmp_path),
        verify_cmd="pytest -q",
    )
    assert d.tier == "large"
    assert d.strategy == "brain-dag"
    assert any("team_runner_v5.py" in f for f in d.large_files_found)
