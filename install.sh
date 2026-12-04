#!/usr/bin/env bash
set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TARGETS="agy,claude,codex,pi"
DRY_RUN=0
WIRE_SKILLS=0
WIRE_HOOKS=0
WIRE_RULES=0
ENABLE_TIMER=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --targets) TARGETS="$2"; shift 2 ;;
    --wire-skills) WIRE_SKILLS=1; shift ;;
    --wire-hooks) WIRE_HOOKS=1; shift ;;
    --wire-rules) WIRE_RULES=1; shift ;;
    --full) WIRE_SKILLS=1; WIRE_HOOKS=1; WIRE_RULES=1; shift ;;
    --enable-timer) ENABLE_TIMER=1; shift ;;
    --dry-run) DRY_RUN=1; shift ;;
    -h|--help)
      cat <<'HELP'
Usage: ./install.sh [options]

Default (safe isolated mode):
  Installs ~/.local/bin/agentfork and creates ~/.config/agentfork/config.json
  pointing to this repository's skills/ and shared/ directories.
  Does NOT modify ~/.gemini/, ~/.agents/, ~/.claude/, ~/.codex/, or ~/.pi/.

Opt-in flags:
  --targets agy,claude,codex,pi   CLIs to configure when using --wire-* flags
  --wire-skills                   Symlink skills/agentfork into target CLI skill dirs
  --wire-hooks                    Register zero-token hooks in agy/claude configs
  --wire-rules                    Idempotently inject rules/brain-worker.md block
  --full                          Enable --wire-skills --wire-hooks --wire-rules
  --enable-timer                  Enable 5-minute systemd --user watchdog timer
  --dry-run                       Print planned actions without changing files
HELP
      exit 0
      ;;
    *) echo "Unknown arg: $1" >&2; exit 1 ;;
  esac
done

run() {
  if [[ "$DRY_RUN" -eq 1 ]]; then
    echo "[dry-run] $*"
  else
    "$@"
  fi
}

sync_rule_block() {
  local target_file="$1"
  if [[ "$DRY_RUN" -eq 1 ]]; then
    echo "[dry-run] sync AgentFork rule block -> $target_file"
    return
  fi
  python3 - "$target_file" "$REPO_DIR/rules/brain-worker.md" <<'PY'
import os, re, sys
target, src = sys.argv[1], sys.argv[2]
os.makedirs(os.path.dirname(target), exist_ok=True)
with open(src, "r", encoding="utf-8") as f:
    body = f.read().strip()
block = f"<!-- AGENTFORK:START -->\n{body}\n<!-- AGENTFORK:END -->"
existing = ""
if os.path.isfile(target):
    with open(target, "r", encoding="utf-8") as f:
        existing = f.read()
if "<!-- AGENTFORK:START -->" in existing and "<!-- AGENTFORK:END -->" in existing:
    updated = re.sub(r"<!-- AGENTFORK:START -->.*?<!-- AGENTFORK:END -->", block, existing, flags=re.DOTALL)
elif existing.strip():
    updated = existing.rstrip() + "\n\n" + block + "\n"
else:
    updated = block + "\n"
with open(target, "w", encoding="utf-8") as f:
    f.write(updated)
print(f"    Synced always-on rule block in {target}")
PY
}

wire_agy_hooks() {
  python3 - "$HOME/.gemini/config/hooks.json" <<'PY'
import json, os, sys
path = sys.argv[1]
os.makedirs(os.path.dirname(path), exist_ok=True)
data = {}
if os.path.isfile(path):
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
data["subagent-model-router"] = {
    "enabled": True,
    "PreToolUse": [{
        "matcher": "invoke_subagent|define_subagent|run_command|write_file|edit_file",
        "hooks": [{"type": "command", "command": "~/.local/bin/agentfork hook agy pre-tool-use", "timeout": 5}],
    }],
}
data["context-guard"] = {
    "enabled": True,
    "PostInvocation": [
        {"type": "command", "command": "~/.local/bin/agentfork hook agy post-invocation", "timeout": 5}
    ],
}
with open(path, "w", encoding="utf-8") as f:
    json.dump(data, f, ensure_ascii=False, indent=2)
print(f"    Wired agy hooks in {path}")
PY
}

wire_claude_hooks() {
  python3 - "$HOME/.claude/settings.json" <<'PY'
import json, os, sys
path = sys.argv[1]
os.makedirs(os.path.dirname(path), exist_ok=True)
data = {}
if os.path.isfile(path):
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
hooks = data.setdefault("hooks", {})

stop_list = hooks.setdefault("Stop", [])
stop_cmd = os.path.expanduser("~/.local/bin/agentfork") + " hook claude stop"
if not any(
    isinstance(entry, dict) and any(h.get("command") == stop_cmd for h in (entry.get("hooks") or []) if isinstance(h, dict))
    for entry in stop_list
):
    stop_list.append({"hooks": [{"type": "command", "command": stop_cmd, "timeout": 5}]})

pre_list = hooks.setdefault("PreToolUse", [])
pre_cmd = os.path.expanduser("~/.local/bin/agentfork") + " hook claude pre-tool-use"
if not any(
    isinstance(entry, dict) and any(h.get("command") == pre_cmd for h in (entry.get("hooks") or []) if isinstance(h, dict))
    for entry in pre_list
):
    pre_list.append({
        "matcher": "Write|Edit|MultiEdit|Bash",
        "hooks": [{"type": "command", "command": pre_cmd, "timeout": 5}],
    })

with open(path, "w", encoding="utf-8") as f:
    json.dump(data, f, ensure_ascii=False, indent=2)
print(f"    Wired claude PreToolUse & Stop hooks in {path}")
PY
}

echo "==> Installing AgentFork CLI wrapper -> ~/.local/bin/agentfork"
run mkdir -p "$HOME/.local/bin" "$HOME/.config/agentfork"
if [[ "$DRY_RUN" -eq 0 ]]; then
  cat > "$HOME/.local/bin/agentfork" <<EOF
#!/usr/bin/env bash
PYTHONPATH="$REPO_DIR/src\${PYTHONPATH:+:\$PYTHONPATH}" exec python3 -m agentfork.cli "\$@"
EOF
  chmod +x "$HOME/.local/bin/agentfork"
else
  echo "[dry-run] write ~/.local/bin/agentfork (pointing to $REPO_DIR/src)"
fi

if [[ ! -f "$HOME/.config/agentfork/config.json" ]]; then
  echo "==> Creating default ~/.config/agentfork/config.json"
  if [[ "$DRY_RUN" -eq 0 ]]; then
    python3 - "$REPO_DIR/config/agentfork.example.json" "$HOME/.config/agentfork/config.json" "$REPO_DIR" <<'PY'
import json, os, sys
src, dst, repo = sys.argv[1], sys.argv[2], sys.argv[3]
cfg = json.load(open(src, "r", encoding="utf-8"))
cfg["skills_dirs"] = [os.path.join(repo, "skills")]
cfg["shared_dir"] = os.path.join(repo, "shared")
with open(dst, "w", encoding="utf-8") as f:
    json.dump(cfg, f, ensure_ascii=False, indent=2)
PY
  else
    echo "[dry-run] write ~/.config/agentfork/config.json with skills_dirs=[$REPO_DIR/skills], shared_dir=$REPO_DIR/shared"
  fi
fi

if [[ "$WIRE_SKILLS" -eq 1 || "$WIRE_HOOKS" -eq 1 || "$WIRE_RULES" -eq 1 ]]; then
  IFS=',' read -ra TARGET_ARR <<< "$TARGETS"
  for t in "${TARGET_ARR[@]}"; do
    case "$t" in
      agy)
        echo "==> Configuring agy"
        if [[ "$WIRE_SKILLS" -eq 1 ]]; then
          run mkdir -p "$HOME/.agents/skills"
          run ln -sfn "$REPO_DIR/skills/agentfork" "$HOME/.agents/skills/agentfork"
        fi
        if [[ "$WIRE_HOOKS" -eq 1 && "$DRY_RUN" -eq 0 ]]; then
          wire_agy_hooks
        elif [[ "$WIRE_HOOKS" -eq 1 ]]; then
          echo "[dry-run] wire agy hooks in ~/.gemini/config/hooks.json"
        fi
        if [[ "$WIRE_RULES" -eq 1 ]]; then
          if ! grep -q "Auto-Triage" "$HOME/.gemini/config/GEMINI.md" 2>/dev/null; then
            sync_rule_block "$HOME/.gemini/config/GEMINI.md"
          else
            echo "    ~/.gemini/config/GEMINI.md already contains Auto-Triage rules (kept intact)"
          fi
        fi
        ;;
      claude)
        echo "==> Configuring claude"
        if [[ "$WIRE_SKILLS" -eq 1 ]]; then
          run mkdir -p "$HOME/.claude/skills"
          run ln -sfn "$REPO_DIR/skills/agentfork" "$HOME/.claude/skills/agentfork"
        fi
        if [[ "$WIRE_HOOKS" -eq 1 && "$DRY_RUN" -eq 0 ]]; then
          wire_claude_hooks
        elif [[ "$WIRE_HOOKS" -eq 1 ]]; then
          echo "[dry-run] wire claude PreToolUse & Stop hooks in ~/.claude/settings.json"
        fi
        if [[ "$WIRE_RULES" -eq 1 ]]; then
          sync_rule_block "$HOME/.claude/CLAUDE.md"
        fi
        ;;
      codex)
        echo "==> Configuring codex"
        if [[ "$WIRE_SKILLS" -eq 1 ]]; then
          run mkdir -p "$HOME/.agents/skills"
          run ln -sfn "$REPO_DIR/skills/agentfork" "$HOME/.agents/skills/agentfork"
        fi
        if [[ "$WIRE_RULES" -eq 1 ]]; then
          sync_rule_block "$HOME/.codex/AGENTS.md"
        fi
        ;;
      pi)
        echo "==> Configuring pi"
        if [[ "$WIRE_SKILLS" -eq 1 ]]; then
          run mkdir -p "$HOME/.pi/agent/skills"
          run ln -sfn "$REPO_DIR/skills/agentfork" "$HOME/.pi/agent/skills/agentfork"
        fi
        if [[ "$WIRE_HOOKS" -eq 1 ]]; then
          run mkdir -p "$HOME/.pi/agent/extensions"
          run ln -sfn "$REPO_DIR/src/agentfork/extensions/pi/agentfork-guard.ts" "$HOME/.pi/agent/extensions/agentfork-guard.ts"
        fi
        if [[ "$WIRE_RULES" -eq 1 ]]; then
          sync_rule_block "$HOME/.pi/agent/AGENTS.md"
        fi
        ;;
      *)
        echo "Skipping unknown target: $t"
        ;;
    esac
  done
else
  echo "==> Safe isolated mode complete (global CLI configs untouched). Pass --wire-hooks / --wire-rules / --wire-skills to opt in."
fi

if [[ "$ENABLE_TIMER" -eq 1 ]]; then
  echo "==> Installing systemd user watchdog timer (agentfork-watch.timer)"
  run mkdir -p "$HOME/.config/systemd/user"
  run cp "$REPO_DIR/systemd/agentfork-watch.service" "$HOME/.config/systemd/user/"
  run cp "$REPO_DIR/systemd/agentfork-watch.timer" "$HOME/.config/systemd/user/"
  run systemctl --user daemon-reload
  run systemctl --user enable --now agentfork-watch.timer
fi

echo "==> Done!"
