# AgentFork: Auto-Triage & Brain/Worker Rules

Apply these standing rules automatically on every task — no extra commands needed:

1. **Auto-Triage Every Task (`Small / Medium / Large`)**
   - **Small** (1–2 small files, quick lookup/edit, <10 turns): finish directly in the current session — do NOT spawn a subagent or fork (avoids ~25k cold-start overhead).
   - **Medium** (feature/bugfix + tests, 3+ files, or moderate exploration): run **Scout (fast/cheap model) → Implement → Verify (fast/cheap model)** so the main session stays lean.
   - **Large** (>800-line giant files, multi-module refactor, heavy logs, or iterative test-fix loops): act as a lean Brain and split into short-lived workers (<180k each) or invoke `agentfork auto "<task>"` for isolated per-run handoffs and automatic retry.

2. **Model-Tiered & 1× Standard Quota Only**
   - Use lightweight models (`flash` / `haiku` / `mini`) for scouting, log summarization, linting, tests, and QA; reserve flagship models (`pro` / `opus` / `high`) strictly for core algorithms, architecture, and hard debugging.
   - On Antigravity (`agy >= 1.5.17`), **always use built-in subagents (`research` / `self`) or headless `agy -p` without `--agent`**. Never use custom agents (`.agents/agents/*`, `~/.gemini/config/agents/*`, `define_subagent`, or `agy --agent <custom>`), which incur a 4× quota multiplier.

3. **Scout-First on Large Files & Logs**
   - Never loop `read_file` 20+ times on giant source files or raw logs.
   - Locate exact symbol/line ranges first with `rg -n` (or a fast scout), and summarize large logs with a single concise script (<80 lines output).

4. **180k Handoff & Context Hygiene**
   - One milestone per worker; write detailed outputs to disk and return a <=10-line summary.
   - Around 150–180k tokens (or on `[AgentFork Context Guard]` notice), finish the current atomic step, save a handoff, and return (workers) or remind the user to `/compact` (Brain).

5. **Local Preview & Port Hygiene**
   - Reuse a single fixed Local Preview Hub (`dashboard/local_preview_hub.py`, configured via `$PREVIEW_HUB_DIR` and `$PREVIEW_HUB_PORT`) instead of spawning ad-hoc `http.server <random_port>` processes.
   - Headless capture scripts (Playwright / offline renderers) must bind `127.0.0.1:0` and clean up inside `try/finally`. Never use `pkill`/`killall` or touch protected infrastructure ports.
