# Third-Party Notices

This repository incorporates and extends **AgentFork**, originally created by
`aprilvkuo` and AgentFork Contributors under the MIT License.

- Upstream repository: https://github.com/aprilvkuo/AgentFork
- Baseline upstream commit: `c285fd7` (`2026-11-30`, v0.2.0)
- License: MIT (see [LICENSE](LICENSE))

## Extensions in `posttrain-rsi-ops`

Built on top of the AgentFork core (`core/`, `adapters/`, `rules/`, `systemd/`):

1. Stage-level Skill discovery/mounting and project decision-ledger context injection (`src/agentfork/core/skills.py`).
2. Generalized multi-model parallel blind-research workflow and offline verification gate (`src/agentfork/workflows/blind_research.py`).
3. Pluggable zero-token PreToolUse guardrails (`src/agentfork/guards/secret_guard.py`, `src/agentfork/guards/scope_guard.py`).
4. Opt-in isolated installer flags (`install.sh`) preserving local skill/config boundaries.
