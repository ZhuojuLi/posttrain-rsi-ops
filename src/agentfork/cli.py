"""Unified CLI entry point for AgentFork + AI Employees."""

from __future__ import annotations

import argparse
import json
import sys

from agentfork import __version__
from agentfork.adapters import agy, claude
from agentfork.core.auditor import collect_diagnostics, evaluate_alerts, render_markdown_report, run_watch
from agentfork.core.config import load_config
from agentfork.core.orchestrator import load_workflow, run_goal, run_stage, run_workflow
from agentfork.core.schema import WorkerStage
from agentfork.core.skills import discover_skills
from agentfork.core.triage import triage_task
from agentfork.workflows.blind_research import (
    parse_researcher_spec,
    run_blind_research,
    verify_research_run,
)


def _cmd_audit(args: argparse.Namespace) -> int:
    cfg = load_config(args.config)
    targets = [t.strip() for t in args.targets.split(",") if t.strip()] if args.targets else None
    diag = collect_diagnostics(cfg, targets=targets)
    alerts = evaluate_alerts(diag, cfg)
    if args.json:
        print(json.dumps({"diagnostics": diag, "alerts": alerts}, ensure_ascii=False, indent=2))
    else:
        print(render_markdown_report(diag, alerts))
    return 0


def _cmd_watch(args: argparse.Namespace) -> int:
    cfg = load_config(args.config)
    targets = [t.strip() for t in args.targets.split(",") if t.strip()] if args.targets else None
    return run_watch(cfg, dry_run=args.dry_run, targets=targets)


def _cmd_hook(args: argparse.Namespace) -> int:
    try:
        raw = sys.stdin.read()
        payload = json.loads(raw) if raw.strip() else {}
        if not isinstance(payload, dict):
            payload = {}
        cfg = load_config(args.config)
        if args.provider == "agy" and args.event == "pre-tool-use":
            out = agy.handle_pre_tool_use(payload, cfg)
        elif args.provider == "agy" and args.event == "post-invocation":
            out = agy.handle_post_invocation(payload, cfg)
        elif args.provider == "claude" and args.event == "pre-tool-use":
            out = claude.handle_claude_pre_tool_use(payload, cfg)
        elif args.provider == "claude" and args.event in ("post-tool-use", "stop"):
            out = claude.handle_claude_hook(payload, cfg)
        else:
            out = {}
        sys.stdout.write(json.dumps(out, ensure_ascii=False) + "\n")
    except Exception:
        # Fail-open so hooks never crash an active coding session
        fallback = {"decision": "allow"} if args.event == "pre-tool-use" else {}
        sys.stdout.write(json.dumps(fallback) + "\n")
    return 0


def _cmd_skills(args: argparse.Namespace) -> int:
    cfg = load_config(args.config)
    items = discover_skills(cfg.get("skills_dirs") or [], work_dir=args.cwd or ".")
    if args.json:
        print(json.dumps([s.to_dict() for s in items], ensure_ascii=False, indent=2))
        return 0
    if not items:
        print("No skills discovered.")
        return 0
    print(f"Discovered {len(items)} skill(s):")
    for s in items:
        desc = f" — {s.description}" if s.description else ""
        print(f"- {s.name}{desc}\n  {s.path}")
    return 0


def _cmd_fork(args: argparse.Namespace) -> int:
    cfg = load_config(args.config)
    stage = WorkerStage(
        name=args.name or args.role,
        role=args.role,
        prompt=args.prompt,
        cli=args.cli or "",
        model=args.model or "",
        cwd=args.cwd or "",
        timeout_sec=args.timeout,
        handoff_out=args.handoff or "",
        skills=list(args.skill or []),
        context_files=list(args.context or []),
        project=args.project or "",
        readonly=bool(args.readonly),
    )
    res = run_stage(stage, cfg=cfg, work_dir=args.cwd or ".", dep_handoffs={}, dry_run=args.dry_run)
    if args.json:
        print(json.dumps(res.to_dict(), ensure_ascii=False, indent=2))
    else:
        extras = f" skills={res.skills}" if res.skills else ""
        print(f"[{res.stage}] cli={res.cli} model={res.model or 'default'} rc={res.returncode} ({res.duration_sec}s){extras}")
        print(f"handoff: {res.handoff_path}")
        if res.stdout_tail:
            print(res.stdout_tail)
    return res.returncode


def _cmd_run(args: argparse.Namespace) -> int:
    cfg = load_config(args.config)
    stages = load_workflow(args.workflow)
    results = run_workflow(
        stages,
        cfg=cfg,
        work_dir=args.cwd or ".",
        max_workers=args.max_workers,
        dry_run=args.dry_run,
    )
    if args.json:
        print(json.dumps([r.to_dict() for r in results], ensure_ascii=False, indent=2))
    else:
        for r in results:
            extras = f" skills={r.skills}" if r.skills else ""
            print(f"- [{r.stage}] role={r.role} cli={r.cli} model={r.model or 'default'} rc={r.returncode} ({r.duration_sec}s){extras} -> {r.handoff_path}")
    return 0


def _cmd_goal(args: argparse.Namespace) -> int:
    cfg = load_config(args.config)
    summary = run_goal(
        args.objective,
        cfg=cfg,
        work_dir=args.cwd or ".",
        verify_cmd=args.verify or "",
        max_retries=args.max_retries,
        use_brain_planner=not args.no_brain_plan,
        max_workers=args.max_workers,
        skills=list(args.skill or []),
        context_files=list(args.context or []),
        project=args.project or "",
        dry_run=args.dry_run,
    )
    if args.json:
        print(json.dumps(summary, ensure_ascii=False, indent=2))
    else:
        status = "OK" if summary["succeeded"] else "FAILED"
        print(f"AgentFork Goal [{status}] run_id={summary['run_id']} retries={summary['retries_used']}")
        print(f"Run dir: {summary['run_dir']}")
        for r in summary["results"]:
            print(f"- [{r['stage']}] role={r['role']} cli={r['cli']} model={r['model'] or 'default'} rc={r['returncode']} ({r['duration_sec']}s) -> {r['handoff_path']}")
    return 0 if summary["succeeded"] else 1


def _cmd_auto(args: argparse.Namespace) -> int:
    cfg = load_config(args.config)
    work_dir = args.cwd or "."
    decision = triage_task(args.task, work_dir=work_dir, verify_cmd=args.verify or "")
    s_list = list(args.skill or [])
    c_list = list(args.context or [])
    project = args.project or ""

    if decision.tier == "small":
        role = "scout" if decision.readonly else "coder"
        stage = WorkerStage(
            name=f"direct-{role}",
            role=role,
            prompt=args.task,
            cwd=work_dir,
            skills=s_list,
            context_files=c_list,
            project=project,
            readonly=decision.readonly,
        )
        res = run_stage(stage, cfg=cfg, work_dir=work_dir, dep_handoffs={}, dry_run=args.dry_run)
        out = {"triage": decision.to_dict(), "mode": "direct", "succeeded": res.returncode == 0, "results": [res.to_dict()]}
    elif decision.tier == "medium":
        summary = run_goal(
            args.task,
            cfg=cfg,
            work_dir=work_dir,
            verify_cmd=args.verify or "",
            max_retries=args.max_retries,
            use_brain_planner=False,
            max_workers=args.max_workers,
            skills=s_list,
            context_files=c_list,
            project=project,
            dry_run=args.dry_run,
        )
        out = {"triage": decision.to_dict(), "mode": "fast-3stage", **summary}
    else:
        summary = run_goal(
            args.task,
            cfg=cfg,
            work_dir=work_dir,
            verify_cmd=args.verify or "",
            max_retries=args.max_retries,
            use_brain_planner=True,
            max_workers=args.max_workers,
            skills=s_list,
            context_files=c_list,
            project=project,
            dry_run=args.dry_run,
        )
        out = {"triage": decision.to_dict(), "mode": "brain-dag", **summary}

    if args.json:
        print(json.dumps(out, ensure_ascii=False, indent=2))
    else:
        print(f"AgentFork Auto Triage: tier={decision.tier.upper()} strategy={decision.strategy} (score={decision.score})")
        print(f"Reasons: {'; '.join(decision.reasons)}")
        for r in out["results"]:
            print(f"- [{r['stage']}] role={r['role']} cli={r['cli']} model={r['model'] or 'default'} rc={r['returncode']} ({r['duration_sec']}s) -> {r['handoff_path']}")
    return 0 if out["succeeded"] else 1


def _cmd_research_run(args: argparse.Namespace) -> int:
    cfg = load_config(args.config)
    specs = [parse_researcher_spec(raw, i) for i, raw in enumerate(args.researcher or [], 1)]
    syn_cli, syn_model = "", ""
    if args.synthesizer:
        if ":" in args.synthesizer:
            syn_cli, syn_model = [x.strip() for x in args.synthesizer.split(":", 1)]
        else:
            syn_cli = args.synthesizer.strip()

    summary = run_blind_research(
        args.topic,
        args.question,
        cfg=cfg,
        work_dir=args.cwd or ".",
        out_dir=args.out_dir or "",
        researchers=specs or None,
        synthesizer_cli=syn_cli,
        synthesizer_model=syn_model,
        skills=list(args.skill or []),
        context_files=list(args.context or []),
        project=args.project or "",
        max_workers=args.max_workers,
        dry_run=args.dry_run,
    )
    if args.json:
        print(json.dumps(summary, ensure_ascii=False, indent=2))
    else:
        status = "OK" if summary["succeeded"] else "FAILED"
        print(f"AgentFork Blind Research [{status}] run_id={summary['run_id']}")
        print(f"Run dir: {summary['run_dir']}")
        for r in summary["results"]:
            print(f"- [{r['stage']}] cli={r['cli']} model={r['model'] or 'default'} rc={r['returncode']} ({r['duration_sec']}s) -> {r['handoff_path']}")
        ver = summary["verification"]
        print(f"Verification: {ver['status']}" + (f" ({len(ver['errors'])} error(s))" if ver.get("errors") else ""))
    return 0 if summary["succeeded"] else 1


def _cmd_research_verify(args: argparse.Namespace) -> int:
    report = verify_research_run(
        args.run_dir,
        min_chars=args.min_chars,
        require_synthesis=not args.no_synthesis,
    )
    if args.json:
        print(json.dumps(report, ensure_ascii=False, indent=2))
    else:
        print(f"Verification [{report['status'].upper()}]: {report['run_dir']}")
        for err in report["errors"]:
            print(f"  ERROR: {err}")
        for warn in report["warnings"]:
            print(f"  WARN:  {warn}")
    return 0 if report["status"] == "ok" else 1


def _add_context_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--skill", action="append", help="Mount a skill by name or path (repeatable)")
    parser.add_argument("--context", action="append", help="Attach a reference context file (repeatable)")
    parser.add_argument("--project", help="Project slug for auto-injecting shared/<project>/decisions.md")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="agentfork",
        description="AgentFork + AI Employees: Brain/Worker orchestration, skill mounting, blind research, and zero-token guardrails.",
    )
    parser.add_argument("--version", action="version", version=f"agentfork {__version__}")
    parser.add_argument("--config", help="Path to custom agentfork config.json")
    sub = parser.add_subparsers(dest="command", required=True)

    p_audit = sub.add_parser("audit", help="Print cross-CLI token & context audit report.")
    p_audit.add_argument("--targets", help="Comma-separated CLIs (default: agy,claude,codex,pi)")
    p_audit.add_argument("--json", action="store_true", help="Output JSON instead of Markdown")
    p_audit.set_defaults(func=_cmd_audit)

    p_watch = sub.add_parser("watch", help="Run zero-token watchdog and send alerts on anomaly.")
    p_watch.add_argument("--targets", help="Comma-separated CLIs (default: agy,claude,codex,pi)")
    p_watch.add_argument("--dry-run", action="store_true", help="Preview alert without sending")
    p_watch.set_defaults(func=_cmd_watch)

    p_hook = sub.add_parser("hook", help="Lifecycle hook entry point for native CLIs.")
    p_hook.add_argument("provider", choices=["agy", "claude"])
    p_hook.add_argument("event", choices=["pre-tool-use", "post-invocation", "post-tool-use", "stop"])
    p_hook.set_defaults(func=_cmd_hook)

    p_skills = sub.add_parser("skills", help="List discoverable skills from configured skills_dirs.")
    p_skills.add_argument("--cwd", help="Working directory")
    p_skills.add_argument("--json", action="store_true", help="Output JSON")
    p_skills.set_defaults(func=_cmd_skills)

    p_fork = sub.add_parser("fork", help="Fork a single short-lived worker using role routing.")
    p_fork.add_argument("prompt", help="Task prompt for the forked worker")
    p_fork.add_argument("--role", default="coder", help="Role key from config.roles (brain|scout|coder|verifier)")
    p_fork.add_argument("--name", help="Stage/handoff name")
    p_fork.add_argument("--cli", choices=["agy", "claude", "codex", "pi"], help="Override CLI backend")
    p_fork.add_argument("--model", help="Override model name")
    p_fork.add_argument("--cwd", help="Working directory")
    p_fork.add_argument("--handoff", help="Explicit handoff output file path")
    p_fork.add_argument("--timeout", type=int, default=600, help="Worker timeout in seconds")
    p_fork.add_argument("--readonly", action="store_true", help="Restrict worker instructions to read-only scope")
    _add_context_args(p_fork)
    p_fork.add_argument("--dry-run", action="store_true", help="Print resolved command without running")
    p_fork.add_argument("--json", action="store_true", help="Output JSON result")
    p_fork.set_defaults(func=_cmd_fork)

    p_run = sub.add_parser("run", help="Run a multi-stage Brain/Worker DAG workflow JSON.")
    p_run.add_argument("workflow", help="Path to workflow JSON file")
    p_run.add_argument("--cwd", help="Working directory")
    p_run.add_argument("--max-workers", type=int, default=4, help="Max parallel workers per DAG wave")
    p_run.add_argument("--dry-run", action="store_true", help="Preview execution plan without spawning CLIs")
    p_run.add_argument("--json", action="store_true", help="Output JSON results")
    p_run.set_defaults(func=_cmd_run)

    p_goal = sub.add_parser("goal", help="Autonomously plan, execute, verify, and retry a natural-language goal.")
    p_goal.add_argument("objective", help="High-level goal description")
    p_goal.add_argument("--verify", help="Explicit verification command (e.g. 'pytest -q')")
    p_goal.add_argument("--max-retries", type=int, default=2, help="Auto fix->verify retries on failure (default: 2)")
    p_goal.add_argument("--no-brain-plan", action="store_true", help="Skip Brain LLM planning and use deterministic Scout->Coder->Verifier")
    p_goal.add_argument("--cwd", help="Working directory")
    p_goal.add_argument("--max-workers", type=int, default=4, help="Max parallel workers per wave")
    _add_context_args(p_goal)
    p_goal.add_argument("--dry-run", action="store_true", help="Preview planned stages without spawning CLIs")
    p_goal.add_argument("--json", action="store_true", help="Output JSON summary")
    p_goal.set_defaults(func=_cmd_goal)

    p_auto = sub.add_parser("auto", help="Auto-triage task size (small/medium/large) with 0 LLM tokens and route optimally.")
    p_auto.add_argument("task", help="Task description")
    p_auto.add_argument("--verify", help="Optional verification command")
    p_auto.add_argument("--max-retries", type=int, default=2, help="Auto retries for medium/large tasks")
    p_auto.add_argument("--cwd", help="Working directory")
    p_auto.add_argument("--max-workers", type=int, default=4, help="Max parallel workers per wave")
    _add_context_args(p_auto)
    p_auto.add_argument("--dry-run", action="store_true", help="Preview triage & execution plan without spawning CLIs")
    p_auto.add_argument("--json", action="store_true", help="Output JSON result")
    p_auto.set_defaults(func=_cmd_auto)

    p_res = sub.add_parser("research", help="Run or verify multi-model parallel blind research workflows.")
    res_sub = p_res.add_subparsers(dest="research_cmd", required=True)

    p_res_run = res_sub.add_parser("run", help="Dispatch parallel blind researchers then synthesize disagreements.")
    p_res_run.add_argument("--topic", required=True, help="Research topic")
    p_res_run.add_argument("--question", action="append", required=True, help="Research question (repeatable)")
    p_res_run.add_argument("--researcher", action="append", help="Researcher spec `cli[:model]` or `name=cli[:model]` (repeatable, >=2)")
    p_res_run.add_argument("--synthesizer", help="Synthesizer spec `cli[:model]` (default: config roles.synthesizer)")
    p_res_run.add_argument("--out-dir", help="Explicit output directory for brief, reports, and synthesis")
    p_res_run.add_argument("--cwd", help="Working directory")
    p_res_run.add_argument("--max-workers", type=int, default=4, help="Max parallel workers")
    _add_context_args(p_res_run)
    p_res_run.add_argument("--dry-run", action="store_true", help="Preview blind research plan without spawning CLIs")
    p_res_run.add_argument("--json", action="store_true", help="Output JSON summary")
    p_res_run.set_defaults(func=_cmd_research_run)

    p_res_ver = res_sub.add_parser("verify", help="Run deterministic 0-token gate checks on a research run directory.")
    p_res_ver.add_argument("run_dir", help="Research output directory to verify")
    p_res_ver.add_argument("--min-chars", type=int, default=120, help="Minimum character count per report")
    p_res_ver.add_argument("--no-synthesis", action="store_true", help="Only verify independent reports (skip README.md)")
    p_res_ver.add_argument("--json", action="store_true", help="Output JSON report")
    p_res_ver.set_defaults(func=_cmd_research_verify)

    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
