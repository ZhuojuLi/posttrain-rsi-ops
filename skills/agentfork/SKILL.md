---
name: agentfork
description: >-
  Apply the AgentFork Brain/Worker separation paradigm inside posttrain-rsi-ops across
  agy, claude, codex, and pi: fork short-lived model-tiered workers, mount reusable
  domain skills and project decisions per stage, run parallel blind-research
  workflows with 0-token verification gates, and enforce context/secret/scope guardrails.
---

# AgentFork Skill (`posttrain-rsi-ops` Edition)

Use **AgentFork** whenever a task risks context bloat (`>180k`), spans large files (`>800` lines),
needs domain skills mounted onto short-lived workers, or benefits from independent multi-model
blind research / cross-CLI token auditing.

## 1. Discover & Mount Skills

```bash
agentfork skills                                    # List skills in ./skills
agentfork fork --role scout --skill agentfork --project example-posttrain-project \
  "Audit launch topology and dataset gate rules" --dry-run
```

## 2. Auto-Triage & Autonomous Goal Loop (`auto` / `goal` / `run`)

```bash
agentfork auto "Fix typo in README.md" --dry-run
agentfork auto "Add schema check for SFT traces" --skill base-preserving-sft-mix \
  --verify "pytest -q" --dry-run
agentfork run config/workflows/coding-with-skills.json --cwd /path/to/repo --dry-run
```

## 3. Parallel Blind Research & Offline Gate (`research`)

Dispatches 2+ heterogeneous researchers in parallel (`blind=True`, `readonly=True`) and runs
a deterministic 0-token verification gate (completeness, placeholders, links, independence, secrets):

```bash
agentfork research run \
  --topic "Long-Context SFT Efficiency" \
  --question "How does packing interact with CP>1?" \
  --researcher agy:pro --researcher codex \
  --dry-run

agentfork research verify /path/to/research-run
```

## 4. Cross-CLI Audit & Guardrails (Zero LLM Tokens)

```bash
agentfork audit                     # Audit agy + claude + codex + pi today
agentfork watch --dry-run           # Preview watchdog alerts
```

Built-in zero-token PreToolUse guards:
- **4x Guard (`agy`)**: blocks `define_subagent`, custom `TypeName`, and `agy --agent <custom>`.
- **Secret Guard**: blocks writing/echoing live API keys, tokens, and private keys.
- **Scope Guard**: blocks writes/mutations to configured `protected_paths` (e.g., `**/decisions.md`).
- **Context Guard**: `180k / 260k` handoff & `/compact` alerts with reset below `140k`.
