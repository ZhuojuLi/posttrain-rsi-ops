#!/usr/bin/env python3
"""0-token Workspace Hygiene & Public-Projection Security Validator.

Scans strictly inside managed roots defined in rsi config (never follows symlinks
into training trees, never walks outside configured roots). Verifies ownership, size budgets,
configured public symlink targets, public directory allowlist,
broad RFC1918/path/holdout/credential leak checks (fail-closed on unreadable manifests),
and employee heartbeat freshness.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import stat
import sys
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "rsi") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "rsi"))
from contract import load_rsi_config  # noqa: E402

PUBLIC_FORBIDDEN_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("credential_sk", re.compile(r"\bsk-[A-Za-z0-9_\-]{12,}\b")),
    ("credential_bearer", re.compile(r"Bearer\s+[A-Za-z0-9._\-+/=]{8,}")),
    ("credential_gh", re.compile(r"\bgh[pousr]_[A-Za-z0-9_]{16,}\b")),
    ("private_ipv4_10", re.compile(r"\b10\.\d{1,3}\.\d{1,3}\.\d{1,3}\b")),
    ("private_ipv4_172", re.compile(r"\b172\.(?:1[6-9]|2\d|3[01])\.\d{1,3}\.\d{1,3}\b")),
    ("private_ipv4_192", re.compile(r"\b192\.168\.\d{1,3}\.\d{1,3}\b")),
    ("cgnat_ipv4_100", re.compile(r"\b100\.(?:6[4-9]|[7-9]\d|1[01]\d|12[0-7])\.\d{1,3}\.\d{1,3}\b")),
    ("loopback_ipv4", re.compile(r"\b127\.\d{1,3}\.\d{1,3}\.\d{1,3}\b")),
    ("unix_abs_path", re.compile(r"(?:^|[\s\"'(=:,])/(?:mnt|home|opt|etc|var|usr|root|tmp|run)/[A-Za-z0-9._/-]+")),
    ("host_gpu_id", re.compile(r"\bgpu(?:-?node-?)?\d{2,}\b", re.IGNORECASE)),
    ("container_prefix", re.compile(r"\b(?:sft|eval)-r\d+-[a-z0-9_-]+\b")),
    ("blind_holdout_marker", re.compile(r"\bblind_holdout\b", re.IGNORECASE)),
]

PUBLIC_ALLOWED_RELPATHS = {"index.html", "data/snapshot.json"}


def load_config() -> dict[str, Any]:
    return load_rsi_config()


def _collect_protected_ids(rsi_rounds: Path) -> tuple[set[str], list[str]]:
    """Collect protected case IDs fail-closed: any unparseable manifest is reported as an error."""
    ids: set[str] = set()
    errors: list[str] = []
    if not rsi_rounds.is_dir():
        return ids, errors
    for mf in sorted(rsi_rounds.glob("*/suite_manifest.json")):
        try:
            doc = json.loads(mf.read_text(encoding="utf-8"))
        except Exception as exc:
            errors.append(f"unreadable_manifest:{mf.parent.name}:{type(exc).__name__}")
            continue
        for c in doc.get("cases") or []:
            cid = str(c.get("id") or "")
            if not cid:
                continue
            has_conf = "confidential" in c
            is_restricted = (
                c.get("tier") == "blind_holdout"
                or bool(c.get("confidential"))
                or (not has_conf and c.get("tier") != "anchor")
                or len(cid) >= 16
            )
            if is_restricted:
                ids.add(cid)
    return ids, errors


def scan_public_text_for_leaks(text: str, protected_ids: set[str] | None = None) -> list[str]:
    hits: list[str] = []
    for name, pat in PUBLIC_FORBIDDEN_PATTERNS:
        if pat.search(text):
            hits.append(f"pattern:{name}")
    for hid in sorted(protected_ids or set()):
        matched = (
            (hid in text)
            if len(hid) >= 4
            else bool(re.search(rf"(?<![A-Za-z0-9_-]){re.escape(hid)}(?![A-Za-z0-9_-])", text))
        )
        if matched:
            hits.append(f"protected_case_id:{hid[:8]}..")
            if len(hits) >= 16:
                break
    return hits


def validate_all(cfg: dict[str, Any], *, require_public_files: bool = True) -> dict[str, Any]:
    now_utc = datetime.now(timezone.utc)
    checks: list[dict[str, Any]] = []
    uid = os.getuid()

    def add(name: str, ok: bool, detail: str, severity: str = "error") -> None:
        checks.append({
            "name": name,
            "status": "pass" if ok else ("warn" if severity == "warn" else "fail"),
            "detail": detail,
        })

    # 1. Runtime root & permissions
    rt = Path(cfg["runtime_root"])
    priv_board = Path(cfg["paths"]["board_private_root"])
    pub_board = Path(cfg["paths"]["board_public_root"])
    if rt.is_dir():
        st_rt = rt.stat()
        add("runtime_root_owner", st_rt.st_uid == uid, f"uid={st_rt.st_uid} expected={uid}")
    else:
        add("runtime_root_owner", False, f"missing runtime_root {rt}")

    if priv_board.is_dir():
        mode = stat.S_IMODE(priv_board.stat().st_mode)
        add("private_board_mode", (mode & 0o007) == 0, f"mode={oct(mode)} (world access must be 0)")
    else:
        add("private_board_mode", False, f"missing {priv_board}")

    if pub_board.is_dir():
        mode = stat.S_IMODE(pub_board.stat().st_mode)
        add("public_board_mode", (mode & 0o005) == 0o005, f"mode={oct(mode)} (world rx required for HTTP)")
    else:
        add("public_board_mode", False, f"missing {pub_board}")

    # 2. Configured public aliases must point strictly to D/board/public
    pub_resolved = pub_board.resolve()
    alias_issues: list[str] = []
    alias_targets: list[tuple[str, Path]] = []
    primary_alias = (cfg.get("paths") or {}).get("public_symlink_target")
    if primary_alias:
        alias_targets.append(("primary", Path(primary_alias)))
    legacy_alias = (cfg.get("paths") or {}).get("public_legacy_symlink_target")
    if legacy_alias:
        alias_targets.append(("legacy", Path(legacy_alias)))
    for label, link in alias_targets:
        if not link.is_symlink():
            alias_issues.append(f"{label}:not_symlink")
        else:
            target = link.resolve()
            if target != pub_resolved:
                alias_issues.append(f"{label}:points_to_wrong_root({target.name})")
    add(
        "public_aliases_clean",
        not alias_issues,
        "configured public aliases point strictly to D/board/public" if not alias_issues else "; ".join(alias_issues),
    )

    # 3. Code-plane file size cap
    oversized_code: list[str] = []
    for sub in ("src", "rsi", "train-ops", "dashboard"):
        d = REPO_ROOT / sub
        if not d.is_dir():
            continue
        for p in d.rglob("*"):
            if p.is_symlink() or not p.is_file() or "__pycache__" in p.parts:
                continue
            if p.stat().st_size > 5 * 1024 * 1024:
                oversized_code.append(f"{p.relative_to(REPO_ROOT)}({p.stat().st_size}B)")
    add("code_plane_size_cap", not oversized_code, "all managed source files <= 5 MiB" if not oversized_code else f"oversized={oversized_code[:5]}")

    # 4. Train zone budget
    train_runs = Path(cfg["paths"]["train_runs"])
    train_issues: list[str] = []
    latest_train_hb: datetime | None = None
    if train_runs.is_dir():
        for rdir in sorted(train_runs.iterdir()):
            if not rdir.is_dir() or rdir.is_symlink():
                continue
            sp = rdir / "status.json"
            if sp.is_file():
                if sp.stat().st_size > 256 * 1024:
                    train_issues.append(f"{rdir.name}/status.json>256KiB")
                try:
                    sdoc = json.loads(sp.read_text(encoding="utf-8"))
                    hb = sdoc.get("heartbeat_at")
                    if hb:
                        dt = datetime.fromisoformat(hb)
                        if latest_train_hb is None or dt > latest_train_hb:
                            latest_train_hb = dt
                except Exception as exc:
                    train_issues.append(f"{rdir.name}/status.json invalid:{type(exc).__name__}")
            diag = rdir / "diagnostics"
            if diag.is_dir():
                diag_bytes = sum(f.stat().st_size for f in diag.rglob("*") if f.is_file() and not f.is_symlink())
                if diag_bytes > 20 * 1024 * 1024:
                    train_issues.append(f"{rdir.name}/diagnostics>20MiB")
    add("train_zone_budget", not train_issues, "status <= 256 KiB, diagnostics <= 20 MiB" if not train_issues else "; ".join(train_issues))

    # 5. RSI zone budget + heartbeat
    rsi_state = Path(cfg["paths"]["rsi_state"])
    rsi_issues: list[str] = []
    rsi_hb: datetime | None = None
    if rsi_state.is_file():
        if rsi_state.stat().st_size > 256 * 1024:
            rsi_issues.append("state.json>256KiB")
        try:
            st_doc = json.loads(rsi_state.read_text(encoding="utf-8"))
            if st_doc.get("last_heartbeat_at"):
                rsi_hb = datetime.fromisoformat(st_doc["last_heartbeat_at"])
        except Exception as exc:
            rsi_issues.append(f"state.json invalid:{type(exc).__name__}")
    for jp_key in ("rsi_board_jsonl", "rsi_ledger_jsonl", "rsi_negative_memory_jsonl"):
        raw_jp = (cfg.get("paths") or {}).get(jp_key)
        if not raw_jp:
            continue
        jp = Path(raw_jp)
        if jp.is_symlink():
            rsi_issues.append(f"{jp.name}:symlink_forbidden")
        elif jp.is_file() and jp.stat().st_size > 50 * 1024 * 1024:
            rsi_issues.append(f"{jp.name}>50MiB")
    add("rsi_zone_budget", not rsi_issues, "state <= 256 KiB, jsonl <= 50 MiB" if not rsi_issues else "; ".join(rsi_issues))

    # 6. Heartbeat freshness
    t_stale = float(cfg["cadence_seconds"]["train_ops_stale_after"])
    r_stale = float(cfg["cadence_seconds"]["rsi_lead_stale_after"])
    if latest_train_hb is not None:
        age = (now_utc - latest_train_hb).total_seconds()
        add("train_ops_heartbeat", age <= t_stale, f"age={int(age)}s limit={int(t_stale)}s", severity="warn")
    else:
        add("train_ops_heartbeat", False, "no status.json heartbeat yet", severity="warn")

    if rsi_hb is not None:
        age = (now_utc - rsi_hb).total_seconds()
        add("rsi_lead_heartbeat", age <= r_stale, f"age={int(age)}s limit={int(r_stale)}s", severity="warn")
    else:
        add("rsi_lead_heartbeat", False, "no rsi/state.json heartbeat yet", severity="warn")

    # 7. Public directory allowlist, symlink ban, size cap, and fail-closed leak scan
    pub_files: list[str] = []
    pub_symlinks: list[str] = []
    pub_total_bytes = 0
    pub_leaks: list[str] = []
    protected_ids, mf_errors = _collect_protected_ids(Path(cfg["paths"]["rsi_rounds"]))

    if pub_board.is_dir():
        for p in sorted(pub_board.rglob("*")):
            rel = str(p.relative_to(pub_board)).replace("\\", "/")
            if p.is_symlink():
                pub_symlinks.append(rel)
                continue
            if p.is_file():
                pub_files.append(rel)
                pub_total_bytes += p.stat().st_size
                if rel.endswith((".html", ".json", ".txt", ".js", ".css")):
                    txt = p.read_text(encoding="utf-8", errors="replace")
                    hits = scan_public_text_for_leaks(txt, protected_ids)
                    if hits:
                        pub_leaks.append(f"{rel}:{','.join(hits)}")

    unexpected_pub = sorted(set(pub_files) - PUBLIC_ALLOWED_RELPATHS)
    missing_pub = sorted(PUBLIC_ALLOWED_RELPATHS - set(pub_files)) if require_public_files else []
    add(
        "public_allowlist",
        not unexpected_pub and not missing_pub and not pub_symlinks,
        f"files={pub_files}" if (not unexpected_pub and not missing_pub and not pub_symlinks)
        else f"unexpected={unexpected_pub} missing={missing_pub} symlinks={pub_symlinks}",
    )
    add(
        "public_size_budget",
        pub_total_bytes <= 5 * 1024 * 1024,
        f"total={pub_total_bytes}B limit={5 * 1024 * 1024}B",
    )
    add(
        "public_leak_scan",
        not pub_leaks and not mf_errors,
        f"0 leaks across {len(pub_files)} public files (checked {len(protected_ids)} protected IDs)"
        if (not pub_leaks and not mf_errors) else f"LEAKS={pub_leaks} MANIFEST_ERRORS={mf_errors}",
    )

    overall = "fail" if any(c["status"] == "fail" for c in checks) else ("warn" if any(c["status"] == "warn" for c in checks) else "pass")
    return {
        "v": 1,
        "status": overall,
        "checked_at": now_utc.isoformat(),
        "checks": checks,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Validate AI employee workspace isolation and public board safety.")
    ap.add_argument("--allow-empty-public", action="store_true", help="Do not fail if public board is not yet built.")
    args = ap.parse_args()
    cfg = load_config()
    report = validate_all(cfg, require_public_files=not args.allow_empty_public)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if report["status"] != "fail" else 2


if __name__ == "__main__":
    raise SystemExit(main())
