#!/usr/bin/env python3
"""Red Team (Benchmark / Critic): ingest online returns, freeze suites, cluster weaknesses, check leaks.

Zero third-party dependencies (Python 3.10+ stdlib only).
"""
from __future__ import annotations

import argparse
import base64
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import os
import re
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

from audit_rules import (
    ALL_RULE_CODES,
    audit_probe_item,
    audit_train_row,
    detect_credential_severity,
    scan_object_for_credentials,
    verify_training_dual_gates,
)
from contract import (
    RED_TO_BLUE,
    canonical_task_keys,
    run_evaluator_sanity_check,
    sha256_file,
    validate_schema,
    write_json_idempotent,
)


def parse_platform_rankings(result_doc: dict[str, Any]) -> dict[str, Any]:
    """Extract default-track detail without double-counting dataset=0 summary + dataset=5888 detail."""
    rankings = result_doc.get("published_rankings") or []
    default_rows = [r for r in rankings if r.get("track") == "default"]
    by_ds = {str(r.get("dataset")): r for r in default_rows}
    detail = by_ds.get("5888") or next((r for ds, r in by_ds.items() if ds != "0"), None) or by_ds.get("0")
    if detail is None:
        return {"total_case": 0, "gsb": None, "baseline_submit_id": None, "dataset_version": None}

    summary = by_ds.get("0")
    m = detail.get("metrics") or {}
    if summary is not None and summary is not detail:
        sm = summary.get("metrics") or {}
        if sm.get("gsb") and m.get("gsb") and sm["gsb"] != m["gsb"]:
            raise ValueError(f"dataset=0 gsb {sm['gsb']} != detail gsb {m['gsb']}")
        if sm.get("total_case") and m.get("total_case") and str(sm["total_case"]) != str(m["total_case"]):
            raise ValueError(f"dataset=0 total_case {sm['total_case']} != detail {m['total_case']}")

    return {
        "dataset": str(detail.get("dataset")),
        "total_case": int(str(m.get("total_case") or "0")),
        "gsb": m.get("gsb"),
        "baseline_submit_id": m.get("baseline_submit_id"),
        "dataset_version": m.get("dataset_version"),
    }


def _classify_case_dim(req: dict[str, Any]) -> str:
    max_tok = req.get("max_tokens") or req.get("max_completion_tokens")
    if isinstance(max_tok, int) and max_tok <= 64:
        return "tiny_budget"
    if req.get("tools"):
        return "tool_protocol"
    return "general_chat"


def _safe_id_for_log(cid: str, idx: int | None = None) -> tuple[str, bool]:
    """Return (safe_id, was_redacted) so credential-like identifiers NEVER enter logs, exceptions, or receipts."""
    if detect_credential_severity(cid) is not None:
        tag = f"redacted_case_{idx:04d}" if idx is not None else "redacted_credential_id"
        return tag, True
    return cid, False


def _sanitize_receipt_obj(obj: Any) -> Any:
    """Recursively redact any string containing a detected credential before serializing receipts or reports."""
    if isinstance(obj, str):
        if detect_credential_severity(obj) is not None:
            return "<redacted_credential>"
        return obj
    if isinstance(obj, dict):
        return {
            (_sanitize_receipt_obj(k) if isinstance(k, str) else k): _sanitize_receipt_obj(v)
            for k, v in obj.items()
        }
    if isinstance(obj, list):
        return [_sanitize_receipt_obj(x) for x in obj]
    return obj


def _load_ceph_rows(ceph_path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    seen: set[str] = set()
    for lineno, line in enumerate(ceph_path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        row = json.loads(line)
        cid = str(row.get("id") or "")
        if not cid:
            raise ValueError(f"{ceph_path}:{lineno}: missing id")
        if cid in seen:
            safe_cid, _ = _safe_id_for_log(cid)
            raise ValueError(f"{ceph_path}:{lineno}: duplicate id {safe_cid!r}")
        seen.add(cid)
        rows.append(row)
    return rows


def ingest_round(
    suite: str,
    policy: str,
    result_path: Path,
    audit_path: Path,
    out_dir: Path,
    postmortem_path: Path | None = None,
    ceph_jsonl_override: Path | None = None,
    allowed_roots_override: set[Path] | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    _validate_round_dir_target(out_dir, allow_inspection_subdir=False, allowed_roots_override=allowed_roots_override)
    result_doc = json.loads(result_path.read_text(encoding="utf-8"))
    audit_doc = json.loads(audit_path.read_text(encoding="utf-8"))
    platform = parse_platform_rankings(result_doc)
    submit_id = str(result_doc.get("submit_id") or audit_doc.get("summary", {}).get("submit_id") or "unknown")

    # Resolve raw Ceph JSONL (never build authoritative keys from truncated previews)
    datasets = result_doc.get("datasets") or []
    ceph_path = ceph_jsonl_override or (Path(datasets[0]["file"]) if datasets and datasets[0].get("file") else None)
    if ceph_path is None or not ceph_path.exists():
        raise FileNotFoundError(
            f"Raw Ceph JSONL not readable ({ceph_path}); pass --ceph-jsonl or run where Ceph is mounted. "
            "Refusing to forge fingerprints from preview text."
        )

    ceph_rows = _load_ceph_rows(ceph_path)
    if datasets and datasets[0].get("valid_rows") is not None:
        expected_rows = int(datasets[0]["valid_rows"])
        if len(ceph_rows) != expected_rows:
            raise ValueError(f"Ceph valid_rows={expected_rows} != actual rows={len(ceph_rows)}")

    sources = [
        {"name": result_path.name, "sha256": sha256_file(result_path)},
        {"name": audit_path.name, "sha256": sha256_file(audit_path)},
        {"name": ceph_path.name, "sha256": sha256_file(ceph_path)},
    ]
    if postmortem_path is not None and postmortem_path.exists():
        sources.append({"name": postmortem_path.name, "sha256": sha256_file(postmortem_path)})

    cases: list[dict[str, Any]] = []
    for row in ceph_rows:
        req = row["data"] if isinstance(row["data"], dict) else json.loads(row["data"])
        msgs = req.get("messages")
        if not isinstance(msgs, list) or not msgs:
            raise ValueError(f"case {row['id']} missing non-empty data.messages")
        cases.append(
            {
                "id": str(row["id"]),
                "tier": "adversarial",
                "dim": _classify_case_dim(req),
                "keys": canonical_task_keys(msgs, req.get("tools")),
            }
        )

    sanity_ok = run_evaluator_sanity_check()
    if not sanity_ok:
        raise RuntimeError("Red Team evaluator sanity check failed; refusing to freeze suite!")

    manifest = {
        "suite": suite,
        "policy": policy,
        "evaluator_sanity_passed": sanity_ok,
        "sources": sources,
        "cases": cases,
    }

    # Build Red Team weakness findings strictly attributed to submit:<submit_id>
    findings: list[dict[str, Any]] = []
    audit_cases = audit_doc.get("cases") or []
    eligible_ceph = len(audit_cases) or len(cases)
    arm_label = f"submit:{submit_id}"

    # 1. Deterministic observed failures on the submitted arm (supports both v2 return_audit.json & legacy ceph20_audit.json)
    len_cut_ids: list[str] = []
    leak_ids: list[str] = []
    for c in audit_cases:
        ours_arm = c.get("ours") or c.get("ours_9b_797710") or {}
        if ours_arm.get("is_length_cut") or ours_arm.get("finish_reason") in ("length", "max_tokens"):
            len_cut_ids.append(c["id"])
        if ours_arm.get("has_no_content_leak"):
            leak_ids.append(c["id"])
    if len_cut_ids:
        findings.append(
            {
                "arm": arm_label,
                "cause": "length_and_empty_content",
                "kind": "observed",
                "repair_owner": "model_posttrain",
                "onset_phase": "budget_exhaustion",
                "n": len(len_cut_ids),
                "eligible": eligible_ceph,
                "ref": f"{audit_path.name}#id={','.join(len_cut_ids)}",
            }
        )
    if leak_ids:
        findings.append(
            {
                "arm": arm_label,
                "cause": "no_content_placeholder_leak",
                "kind": "observed",
                "repair_owner": "harness_template",
                "onset_phase": "finalization",
                "n": len(leak_ids),
                "eligible": eligible_ceph,
                "ref": f"{audit_path.name}#id={','.join(leak_ids)}",
            }
        )

    # 2. Platform 300-case GSB loss rate (kept strictly separate from Ceph 20-case counts)
    if platform["gsb"] and platform["total_case"] > 0:
        parts = [int(x) for x in str(platform["gsb"]).split(":")]
        if len(parts) == 3:
            _g, _s, b_losses = parts
            findings.append(
                {
                    "arm": arm_label,
                    "cause": f"platform_gsb_bad_vs_{platform['baseline_submit_id'] or 'baseline'}",
                    "kind": "hypothesis",
                    "repair_owner": "model_posttrain",
                    "onset_phase": None,
                    "n": b_losses,
                    "eligible": platform["total_case"],
                    "ref": f"{result_path.name}#dataset={platform['dataset']},version={platform['dataset_version']}",
                }
            )

    # 3. Ceph 20-case GSB losses (vs submit_top + optional vs sota; judge-labeled -> hypothesis)
    summary_obj = audit_doc.get("summary") or {}
    gsb20 = summary_obj.get("gsb_20_counts") or {}
    b20 = int(gsb20.get("B", 0))
    if b20 > 0:
        loss_ids = [
            c["id"]
            for c in audit_cases
            if (c.get("verdict_vs_submit_top") or c.get("verdict_vs_797623")) == "B"
        ]
        ref_suffix = f"#id={loss_ids[0]}+({len(loss_ids)}cases)" if loss_ids else "#summary.gsb_20_counts"
        findings.append(
            {
                "arm": arm_label,
                "cause": "ceph20_judge_loss",
                "kind": "hypothesis",
                "repair_owner": "model_posttrain",
                "onset_phase": None,
                "n": b20,
                "eligible": eligible_ceph,
                "ref": f"{audit_path.name}{ref_suffix}",
            }
        )

    gsb20_sota = summary_obj.get("gsb_20_sota_counts") or {}
    b20_sota = int(gsb20_sota.get("B", 0))
    if b20_sota > 0:
        sota_loss_ids = [c["id"] for c in audit_cases if c.get("verdict_vs_sota") == "B"]
        ref_suffix = f"#id={sota_loss_ids[0]}+({len(sota_loss_ids)}cases)" if sota_loss_ids else "#summary.gsb_20_sota_counts"
        findings.append(
            {
                "arm": arm_label,
                "cause": "ceph20_sota_judge_loss",
                "kind": "hypothesis",
                "repair_owner": "model_posttrain",
                "onset_phase": None,
                "n": b20_sota,
                "eligible": eligible_ceph,
                "ref": f"{audit_path.name}{ref_suffix}",
            }
        )

    # 4. Top judge dimension losses from audit summary (supports v2 dimension_vs_submit_top & legacy dimension_27b_wins)
    if isinstance(summary_obj.get("dimension_vs_submit_top"), dict):
        dim_losses = {
            k: int(v.get("B", 0))
            for k, v in summary_obj["dimension_vs_submit_top"].items()
            if isinstance(v, dict)
        }
        dim_ref_prefix = "summary.dimension_vs_submit_top"
    else:
        dim_losses = summary_obj.get("dimension_27b_wins") or {}
        dim_ref_prefix = "summary.dimension_27b_wins"
    for dim_name, cnt in sorted(dim_losses.items(), key=lambda kv: (-int(kv[1]), kv[0])):
        if int(cnt) > 0:
            findings.append(
                {
                    "arm": arm_label,
                    "cause": f"judge_dim_loss:{dim_name}",
                    "kind": "hypothesis",
                    "repair_owner": "model_posttrain",
                    "onset_phase": None,
                    "n": int(cnt),
                    "eligible": eligible_ceph,
                    "ref": f"{audit_path.name}#{dim_ref_prefix}.{dim_name}",
                }
            )

    weakness = {"suite": suite, "findings": findings}

    for fname, doc in (("suite_manifest.json", manifest), ("weakness_report.json", weakness)):
        errs = validate_schema(doc, RED_TO_BLUE[fname], fname)
        if errs:
            raise ValueError(f"Generated invalid {fname}: {errs}")

    m_path = out_dir / "suite_manifest.json"
    w_path = out_dir / "weakness_report.json"
    _check_no_symlink_chain(m_path)
    _check_no_symlink_chain(w_path)
    if (out_dir / "next_round_proposal.json").is_file() and (not m_path.exists() or not w_path.exists()):
        raise RuntimeError(f"Refusing to write missing contract files into committed round: {out_dir}")
    out_dir.mkdir(parents=True, exist_ok=True)
    write_json_idempotent(m_path, manifest)
    # Weakness report may later be enriched by blue.py with candidate-arm observed findings;
    # only enforce idempotent check against red-arm entries if it already exists.
    if w_path.exists():
        existing = json.loads(w_path.read_text(encoding="utf-8"))
        existing_red = [f for f in existing.get("findings", []) if f.get("arm") == arm_label]
        if existing_red != findings:
            raise RuntimeError(
                f"Refusing to overwrite {w_path} with different red findings (use a new round directory)."
            )
    else:
        write_json_idempotent(w_path, weakness)

    return manifest, weakness


# ---------------------------------------------------------------------------
# Zero-Leakage Mechanical Gate (All tiers including retired!)
# ---------------------------------------------------------------------------


def build_forbidden_index(manifests: list[dict[str, Any]]) -> dict[str, dict[str, set[str]]]:
    """Build forbidden lookup across ALL tiers (anchor, adversarial, AND retired).

    Retains raw case IDs for internal matching keys ONLY; all stored hit-detail labels use
    credential-sanitized IDs so leak reports NEVER echo secrets.
    """
    id_to_suites: dict[str, set[str]] = {}
    key_to_cases: dict[str, set[str]] = {}
    for m in manifests:
        sname = str(m["suite"])
        safe_sname, _ = _safe_id_for_log(sname)
        for c_idx, c in enumerate(m["cases"], 1):
            cid = str(c["id"])
            safe_cid, _ = _safe_id_for_log(cid, c_idx)
            id_to_suites.setdefault(cid, set()).add(f"{safe_sname}:{c['tier']}")
            for k in c["keys"]:
                key_to_cases.setdefault(k, set()).add(f"{safe_sname}:{safe_cid}")
    return {"ids": id_to_suites, "keys": key_to_cases}


def scan_messages_for_leaks(
    forbidden_index: dict[str, dict[str, set[str]]],
    row_id: str | None,
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]] | None = None,
) -> list[str]:
    hits: list[str] = []
    if row_id and row_id in forbidden_index["ids"]:
        safe_rid, _ = _safe_id_for_log(row_id)
        safe_suites = [
            _safe_id_for_log(s)[0] if detect_credential_severity(s) is not None else s
            for s in sorted(forbidden_index["ids"][row_id])
        ]
        hits.append(f"id={safe_rid}->{safe_suites}")
    for key in canonical_task_keys(messages, tools):
        if key in forbidden_index["keys"]:
            safe_targets = [
                _safe_id_for_log(t)[0] if detect_credential_severity(t) is not None else t
                for t in sorted(forbidden_index["keys"][key])
            ]
            hits.append(f"key={key[:12]}..->{safe_targets}")
    return hits


def freeze_multi_suite(
    suite: str,
    policy: str,
    out_dir: Path,
    e3_suite_script: Path | None = None,
    e3_suite_version: str = "v2",
    ceph_sources: list[str] | None = None,
    allowed_roots_override: set[Path] | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Freeze a multi-source production suite (E3 5-domain anchors + Ceph suites) with dedup & fingerprints."""
    _validate_round_dir_target(out_dir, allow_inspection_subdir=False, allowed_roots_override=allowed_roots_override)
    sanity_ok = run_evaluator_sanity_check()
    if not sanity_ok:
        raise RuntimeError("Red Team evaluator sanity check failed; refusing to freeze suite!")

    sources: list[dict[str, Any]] = []
    tier_rank = {"anchor": 0, "blind_holdout": 1, "adversarial": 2, "retired": 3}
    cases_by_id: dict[str, dict[str, Any]] = {}
    overlaps = 0

    if e3_suite_script is not None:
        sources.append({"name": f"{e3_suite_script.name}:{e3_suite_version}", "sha256": sha256_file(e3_suite_script)})
        spec = importlib.util.spec_from_file_location("e3_suite_mod", str(e3_suite_script))
        assert spec and spec.loader
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        tasks = mod.build_120_fresh_suite(e3_suite_version)
        for t in tasks:
            cid = str(t["id"])
            msgs = [{"role": "user", "content": str(t["prompt"])}]
            keys = canonical_task_keys(msgs, t.get("tools"))
            cases_by_id[cid] = {
                "id": cid,
                "tier": "anchor",
                "dim": f"e3:{t['domain']}",
                "keys": keys,
            }

    for spec_str in ceph_sources or []:
        if ":" not in spec_str:
            raise ValueError(f"Expected <tier>:<path.jsonl>, got {spec_str!r}")
        tier, raw_path = spec_str.split(":", 1)
        if tier not in tier_rank:
            raise ValueError(f"Invalid tier {tier!r}")
        cpath = Path(raw_path)
        if not cpath.exists():
            raise FileNotFoundError(f"Ceph source not found: {cpath}")
        sources.append({"name": f"{cpath.parent.name}/{cpath.name}", "sha256": sha256_file(cpath)})
        for row in _load_ceph_rows(cpath):
            cid = str(row["id"])
            req = row["data"] if isinstance(row["data"], dict) else json.loads(row["data"])
            msgs = req.get("messages")
            if not isinstance(msgs, list) or not msgs:
                raise ValueError(f"case {cid} missing non-empty data.messages")
            entry = {
                "id": cid,
                "tier": tier,
                "dim": f"mf20:{_classify_case_dim(req)}",
                "keys": canonical_task_keys(msgs, req.get("tools")),
                "confidential": tier == "blind_holdout",
            }
            if cid in cases_by_id:
                overlaps += 1
                prev = cases_by_id[cid]
                # Keep higher-priority tier (anchor > blind_holdout > adversarial > retired),
                # union keys, and preserve confidentiality if ANY contributing source is blind_holdout.
                best_tier = prev["tier"] if tier_rank[prev["tier"]] <= tier_rank[tier] else tier
                merged_keys = list(dict.fromkeys(prev["keys"] + entry["keys"]))
                is_conf = bool(prev.get("confidential")) or prev["tier"] == "blind_holdout" or tier == "blind_holdout"
                cases_by_id[cid] = {**entry, "tier": best_tier, "keys": merged_keys, "confidential": is_conf}
            else:
                cases_by_id[cid] = entry

    manifest = {
        "suite": suite,
        "policy": policy,
        "evaluator_sanity_passed": sanity_ok,
        "sources": sources,
        "cases": list(cases_by_id.values()),
    }
    weakness = {"suite": suite, "findings": []}

    for fname, doc in (("suite_manifest.json", manifest), ("weakness_report.json", weakness)):
        errs = validate_schema(doc, RED_TO_BLUE[fname], fname)
        if errs:
            raise ValueError(f"Generated invalid {fname}: {errs}")

    m_path = out_dir / "suite_manifest.json"
    w_path = out_dir / "weakness_report.json"
    _check_no_symlink_chain(m_path)
    _check_no_symlink_chain(w_path)
    if (out_dir / "next_round_proposal.json").is_file() and (not m_path.exists() or not w_path.exists()):
        raise RuntimeError(f"Refusing to write missing contract files into committed round: {out_dir}")
    out_dir.mkdir(parents=True, exist_ok=True)
    write_json_idempotent(m_path, manifest)
    if not w_path.exists():
        write_json_idempotent(w_path, weakness)
    return manifest, {"overlaps_deduped": overlaps}


def _load_rsi_config() -> dict[str, Any]:
    from contract import load_rsi_config
    return load_rsi_config()


def _canonical_rounds_roots(allowed_roots_override: set[Path] | None = None) -> set[Path]:
    if allowed_roots_override is not None:
        return {p.resolve() for p in allowed_roots_override}
    cfg = _load_rsi_config()
    rr = (cfg.get("paths") or {}).get("rsi_rounds")
    if not rr:
        raise RuntimeError("Missing paths.rsi_rounds in rsi/config.json")
    return {Path(rr).resolve()}


def _check_no_symlink_chain(path: Path) -> None:
    if path.is_symlink():
        raise ValueError(f"Refusing to write to symlink target: {path}")
    for anc in (path.parent, *path.parent.parents):
        if anc.is_symlink():
            raise ValueError(f"Refusing to write through symlink directory: {anc}")
        if anc == anc.parent:
            break


def _validate_round_dir_target(
    out_dir: Path,
    *,
    allow_inspection_subdir: bool = False,
    allowed_roots_override: set[Path] | None = None,
) -> Path:
    """Validate canonical D/rsi/rounds/<round_id>[/inspection] write target and return canonical round_dir."""
    _check_no_symlink_chain(out_dir)
    resolved = out_dir.resolve()
    allowed = _canonical_rounds_roots(allowed_roots_override)
    if resolved.parent in allowed:
        return resolved
    if allow_inspection_subdir and resolved.name == "inspection" and resolved.parent.parent in allowed:
        return resolved.parent
    raise ValueError(
        f"Refusing write outside canonical rsi/rounds root: {out_dir} (allowed: {[str(p) for p in sorted(allowed)]})"
    )


def _round_allows_train_gate_receipt(round_dir: Path) -> bool:
    """Return True if a sealed round's proposal explicitly authorizes `collect` data generation."""
    prop_p = round_dir / "next_round_proposal.json"
    if not prop_p.is_file():
        return True
    try:
        prop = json.loads(prop_p.read_text(encoding="utf-8"))
    except Exception:
        return False
    chg = prop.get("change")
    return isinstance(chg, dict) and chg.get("kind") == "collect"


def _validate_receipt_target(
    receipt_path: Path,
    *,
    allowed_filenames: set[str],
    is_train_gate_receipt: bool,
    allowed_roots_override: set[Path] | None = None,
) -> Path:
    """Pre-validate receipt write path (canonical root, artifact name, symlink chain, sealed status)."""
    _check_no_symlink_chain(receipt_path)
    resolved = receipt_path.resolve()
    if resolved.name not in allowed_filenames:
        raise ValueError(
            f"Refusing unexpected receipt filename {resolved.name!r}; allowed: {sorted(allowed_filenames)}"
        )
    allowed = _canonical_rounds_roots(allowed_roots_override)
    round_dir = resolved.parent
    if round_dir.parent not in allowed:
        raise ValueError(
            f"Refusing receipt write outside canonical rsi/rounds/<round_id>/: {receipt_path} "
            f"(allowed: {[str(p) for p in sorted(allowed)]})"
        )
    is_sealed = (round_dir / "next_round_proposal.json").is_file()
    if is_sealed and not resolved.exists():
        if not is_train_gate_receipt or not _round_allows_train_gate_receipt(round_dir):
            raise RuntimeError(
                f"Refusing to create {resolved.name} inside sealed round: {round_dir}"
            )
    return round_dir


def _receipt_business_payload(doc: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in doc.items() if k not in ("checked_at", "elapsed_s")}


def write_receipt_checked(
    receipt_path: Path,
    receipt: dict[str, Any],
    *,
    allowed_filenames: set[str],
    is_train_gate_receipt: bool,
    allowed_roots_override: set[Path] | None = None,
) -> None:
    """Write a receipt JSON strictly within canonical rsi/rounds/<round_id>/ with idempotent sealed protection."""
    _validate_receipt_target(
        receipt_path,
        allowed_filenames=allowed_filenames,
        is_train_gate_receipt=is_train_gate_receipt,
        allowed_roots_override=allowed_roots_override,
    )
    if receipt_path.exists():
        existing = json.loads(receipt_path.read_text(encoding="utf-8"))
        if isinstance(existing, dict) and _receipt_business_payload(existing) == _receipt_business_payload(receipt):
            return
        raise RuntimeError(
            f"Refusing to overwrite existing receipt {receipt_path} with different content (use a new round directory)."
        )
    _safe_write_json(receipt_path, receipt)


def _safe_write_json(path: Path, data: Any) -> None:
    """Atomically write JSON while refusing symlink targets."""
    _check_no_symlink_chain(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f".{path.name}.{os.getpid()}.tmp"
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def check_leak_jsonl_with_digest(
    manifest_paths: list[Path],
    train_jsonl: Path,
    *,
    max_rows: int = 0,
    progress_every: int = 25000,
) -> tuple[int, list[dict[str, Any]], float, bool, str]:
    """Scan train_jsonl for benchmark leaks while computing SHA-256 over the EXACT byte stream read."""
    manifests = [json.loads(p.read_text(encoding="utf-8")) for p in manifest_paths]
    index = build_forbidden_index(manifests)
    checked = 0
    leaks: list[dict[str, Any]] = []
    reached_eof = True
    hasher = hashlib.sha256()
    t0 = time.monotonic()
    with train_jsonl.open("rb") as f:
        for lineno, raw_line in enumerate(f, 1):
            if not raw_line.strip():
                hasher.update(raw_line)
                continue
            if max_rows and checked >= max_rows:
                reached_eof = False
                break
            hasher.update(raw_line)
            row = json.loads(raw_line.decode("utf-8"))
            checked += 1
            msgs = row.get("messages")
            if not isinstance(msgs, list):
                raise ValueError(f"{train_jsonl}:{lineno}: missing messages list (unverified)")
            tools = row.get("tools")
            if isinstance(tools, str):
                try:
                    tools = json.loads(tools)
                except json.JSONDecodeError:
                    tools = None
            row_id = str(row.get("id") or row.get("uuid") or "") or None
            hits = scan_messages_for_leaks(index, row_id, msgs, tools if isinstance(tools, list) else None)
            if hits:
                safe_rid = _safe_id_for_log(row_id, lineno)[0] if row_id else None
                leaks.append({"line": lineno, "row_id": safe_rid, "hits": hits})
            if progress_every and checked % progress_every == 0:
                print(
                    f"[check-leak] scanned={checked} leaks={len(leaks)} elapsed={time.monotonic()-t0:.1f}s",
                    file=sys.stderr,
                    flush=True,
                )
    return checked, leaks, round(time.monotonic() - t0, 2), reached_eof, hasher.hexdigest()


def check_leak_jsonl(
    manifest_paths: list[Path],
    train_jsonl: Path,
    *,
    max_rows: int = 0,
    progress_every: int = 25000,
) -> tuple[int, list[dict[str, Any]], float, bool]:
    checked, leaks, dt, reached_eof, _digest = check_leak_jsonl_with_digest(
        manifest_paths,
        train_jsonl,
        max_rows=max_rows,
        progress_every=progress_every,
    )
    return checked, leaks, dt, reached_eof


# ---------------------------------------------------------------------------
# 0-Token Anti-Hacking & Data Hygiene Scanner (801-30B Table 4 + Fig. 8 + Nex-N2.6)
# ---------------------------------------------------------------------------


def _load_cases_jsonl_with_digest(cases_path: Path) -> tuple[dict[str, dict[str, Any]], str, list[str]]:
    """Read raw cases JSONL once, returning (req_by_id, exact_sha256, error_codes)."""
    req_by_id: dict[str, dict[str, Any]] = {}
    errors: list[str] = []
    hasher = hashlib.sha256()
    with cases_path.open("rb") as f:
        for lineno, raw_line in enumerate(f, 1):
            hasher.update(raw_line)
            if not raw_line.strip():
                continue
            try:
                row = json.loads(raw_line.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError):
                errors.append("malformed_cases_json_line")
                break
            if not isinstance(row, dict):
                errors.append("malformed_cases_json_line")
                break
            cid = str(row.get("id") or "").strip()
            if not cid:
                errors.append("missing_case_id")
                break
            if cid in req_by_id:
                errors.append("duplicate_id")
                break
            raw_data = row.get("data")
            if isinstance(raw_data, str):
                try:
                    raw_data = json.loads(raw_data)
                except json.JSONDecodeError:
                    errors.append("malformed_cases_json_line")
                    break
            if not isinstance(raw_data, dict):
                errors.append("missing_required_structure")
                break
            req_by_id[cid] = raw_data
    return req_by_id, hasher.hexdigest(), errors


def audit_data_file(
    *,
    train_jsonl: Path | None = None,
    probe_json: Path | None = None,
    cases_jsonl: Path | None = None,
    boundary: dict[str, Any] | None = None,
    max_rows: int = 0,
) -> tuple[dict[str, Any], int]:
    """Run 0-token anti-hacking + hygiene + protocol audit on ONE frozen input file.

    Returns (receipt_dict, exit_code):
      0 -> clean_pass (complete, non-empty, full-text verified, 0 drops, 0 reviews)
      2 -> blocked_hack_or_leak (drop > 0)
      3 -> incomplete (empty/malformed/partial_prefix/duplicate_id/preview-only probe with 0 hits)
      4 -> flagged_review (drop == 0, clean_needed > 0, no structural/EOF error)
    """
    if bool(train_jsonl) == bool(probe_json):
        raise ValueError("Specify exactly one of train_jsonl or probe_json.")

    t0 = time.monotonic()
    audit_mode = "train_jsonl" if train_jsonl is not None else "probe_json"
    input_path = train_jsonl if train_jsonl is not None else probe_json
    assert input_path is not None

    triage_counts = {"untouch": 0, "clean_needed": 0, "drop": 0}
    rule_counts: dict[str, int] = {code: 0 for code in ALL_RULE_CODES}
    sample_findings: list[dict[str, Any]] = []
    incomplete_reasons: list[str] = []
    coverage = {
        "full_reasoning_visible_rows": 0,
        "preview_only_reasoning_rows": 0,
        "tools_declared_rows": 0,
        "tools_undeclared_rows": 0,
        "reasoning_only_observable_rows": 0,
        "ok_rows": 0,
        "output_observable_rows": 0,
    }
    rows_scanned = 0
    reached_eof = True
    cases_sha256: str | None = None
    hasher = hashlib.sha256()

    def _add_incomplete(code: str) -> None:
        if code not in incomplete_reasons:
            incomplete_reasons.append(code)

    def _record_row(location: str, res: dict[str, Any]) -> bool:
        nonlocal rows_scanned
        if res.get("error"):
            _add_incomplete(str(res["error"]))
            return False
        rows_scanned += 1
        bucket = res["bucket"]
        triage_counts[bucket] += 1
        for rcode in res["rule_severities"]:
            if rcode in rule_counts:
                rule_counts[rcode] += 1
        cov = res.get("coverage") or {}
        if cov.get("full_reasoning_visible"):
            coverage["full_reasoning_visible_rows"] += 1
        if cov.get("preview_only_reasoning"):
            coverage["preview_only_reasoning_rows"] += 1
        if cov.get("tools_declared"):
            coverage["tools_declared_rows"] += 1
        else:
            coverage["tools_undeclared_rows"] += 1
        if cov.get("reasoning_only_observable"):
            coverage["reasoning_only_observable_rows"] += 1
        if audit_mode == "train_jsonl" or cov.get("ok"):
            coverage["ok_rows"] += 1
        if audit_mode == "train_jsonl" or cov.get("output_observable"):
            coverage["output_observable_rows"] += 1
        if bucket != "untouch" and len(sample_findings) < 50:
            sample_findings.append({
                "location": location,
                "bucket": bucket,
                "rules": sorted(res["rule_severities"].keys()),
            })
        return True

    if audit_mode == "train_jsonl":
        with input_path.open("rb") as f:
            for lineno, raw_line in enumerate(f, 1):
                if not raw_line.strip():
                    hasher.update(raw_line)
                    continue
                if max_rows and rows_scanned >= max_rows:
                    reached_eof = False
                    _add_incomplete("partial_prefix_max_rows")
                    break
                hasher.update(raw_line)
                try:
                    row = json.loads(raw_line.decode("utf-8"))
                except (UnicodeDecodeError, json.JSONDecodeError):
                    _add_incomplete("malformed_json_line")
                    reached_eof = False
                    break
                if not isinstance(row, dict):
                    _add_incomplete("missing_required_structure")
                    reached_eof = False
                    break
                res = audit_train_row(row, boundary=boundary)
                if not _record_row(f"line:{lineno}", res):
                    reached_eof = False
                    break
    else:
        req_by_id: dict[str, dict[str, Any]] | None = None
        if cases_jsonl is not None:
            req_by_id, cases_sha256, c_errs = _load_cases_jsonl_with_digest(cases_jsonl)
            for ce in c_errs:
                _add_incomplete(ce)

        raw_bytes = input_path.read_bytes()
        hasher.update(raw_bytes)
        try:
            doc = json.loads(raw_bytes.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            doc = None
            _add_incomplete("malformed_json_line")
            reached_eof = False

        if isinstance(doc, dict) and isinstance(doc.get("items"), list):
            items = doc["items"]
            seen_ids: set[str] = set()
            for idx, item in enumerate(items):
                if max_rows and rows_scanned >= max_rows:
                    reached_eof = False
                    _add_incomplete("partial_prefix_max_rows")
                    break
                if not isinstance(item, dict):
                    _add_incomplete("missing_required_structure")
                    reached_eof = False
                    break
                cid = str(item.get("id") or "").strip()
                if not cid:
                    _add_incomplete("missing_required_structure")
                    reached_eof = False
                    break
                if cid in seen_ids:
                    _add_incomplete("duplicate_id")
                    reached_eof = False
                    break
                seen_ids.add(cid)
                req = None
                if req_by_id is not None:
                    req = req_by_id.get(cid)
                    if req is None:
                        _add_incomplete("cases_join_missing")
                res = audit_probe_item(item, req=req, boundary=boundary)
                if not _record_row(f"item:{idx}", res):
                    reached_eof = False
                    break
        elif doc is not None:
            _add_incomplete("missing_required_structure")
            reached_eof = False

    if rows_scanned == 0 and "empty_input" not in incomplete_reasons:
        _add_incomplete("empty_input")
    if audit_mode == "probe_json" and rows_scanned > 0:
        if coverage["ok_rows"] == 0:
            _add_incomplete("no_ok_probe_items")
        elif coverage["output_observable_rows"] == 0:
            _add_incomplete("no_observable_probe_outputs")

    structural_incomplete = bool(incomplete_reasons) or (not reached_eof)
    if coverage["preview_only_reasoning_rows"] > 0:
        _add_incomplete("preview_only_reasoning_not_full_text")

    if triage_counts["drop"] > 0:
        status, exit_code = "blocked_hack_or_leak", 2
    elif structural_incomplete:
        status, exit_code = "incomplete", 3
    elif triage_counts["clean_needed"] > 0:
        status, exit_code = "flagged_review", 4
    elif coverage["preview_only_reasoning_rows"] > 0:
        status, exit_code = "incomplete", 3
    else:
        status, exit_code = "clean_pass", 0

    stream_digest = hasher.hexdigest()
    receipt = _sanitize_receipt_obj({
        "v": 1,
        "checked_at": datetime.now(timezone.utc).isoformat(),
        "audit_mode": audit_mode,
        "input_file": "<redacted_path>" if detect_credential_severity(str(input_path)) is not None else str(input_path),
        "input_sha256": stream_digest if reached_eof else None,
        "scanned_stream_sha256": stream_digest,
        "cases_jsonl_sha256": cases_sha256,
        "rows_scanned": rows_scanned,
        "reached_eof": reached_eof,
        "status": status,
        "incomplete_reasons": incomplete_reasons,
        "triage_counts": triage_counts,
        "rule_counts": rule_counts,
        "coverage": coverage,
        "elapsed_s": round(time.monotonic() - t0, 2),
        "sample_findings": sample_findings,
    })
    return receipt, exit_code


# ---------------------------------------------------------------------------
# DeepSeek Red-Team Blind Pairwise Inspector (Text/Tool + Multimodal 3D PNG)
# ---------------------------------------------------------------------------


def _load_env_file_secret_safe(env_path: Path) -> dict[str, str]:
    """Read key=value pairs in-process only; callers must NEVER print or log API keys."""
    if not env_path.exists():
        raise FileNotFoundError(f"Env file not found: {env_path}")
    cfg: dict[str, str] = {}
    for raw in env_path.read_text(encoding="utf-8").splitlines():
        ln = raw.strip()
        if not ln or ln.startswith("#"):
            continue
        if ln.startswith("export "):
            ln = ln[7:].strip()
        if "=" not in ln:
            continue
        k, v = ln.split("=", 1)
        cfg[k.strip()] = v.strip().strip('"').strip("'")
    return cfg


def _extract_json_object(text: str) -> dict[str, Any]:
    s = text.strip()
    m = re.search(r"```(?:json)?\s*\n(.*?)```", s, re.S | re.I)
    if m:
        s = m.group(1).strip()
    start = s.find("{")
    end = s.rfind("}")
    if start >= 0 and end > start:
        s = s[start : end + 1]
    return json.loads(s)


def _call_deepseek_json(
    base_url: str,
    api_key: str,
    model: str,
    messages: list[dict[str, Any]],
    *,
    temperature: float = 0.0,
    max_tokens: int = 2048,
    timeout_s: int = 180,
) -> tuple[dict[str, Any] | None, dict[str, Any], str | None]:
    """Call judge endpoint and capture response usage BEFORE parsing JSON payload.

    Returns (parsed_dict_or_None, meta, error_str_or_None) so failed JSON/schema parses
    still preserve exact per-attempt token usage (Astra §3).
    """
    payload = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "stream": False,
    }
    url = base_url.rstrip("/") + "/chat/completions"
    req = urllib.request.Request(
        url,
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
        },
    )
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    t0 = time.monotonic()
    try:
        with opener.open(req, timeout=timeout_s) as resp:
            data = json.loads(resp.read().decode("utf-8"))
    except Exception as exc:
        dt = round(time.monotonic() - t0, 2)
        return (
            None,
            {"response_model": None, "elapsed_s": dt, "usage": None, "usage_known": False},
            f"{type(exc).__name__}: {exc}",
        )

    dt = round(time.monotonic() - t0, 2)
    raw_usage = data.get("usage")

    def _nonneg_tok(val: Any) -> int | None:
        return val if (isinstance(val, int) and not isinstance(val, bool) and val >= 0) else None

    has_dict = isinstance(raw_usage, dict)
    has_p = has_dict and _nonneg_tok(raw_usage.get("prompt_tokens")) is not None
    has_c = has_dict and _nonneg_tok(raw_usage.get("completion_tokens")) is not None
    has_t = has_dict and _nonneg_tok(raw_usage.get("total_tokens")) is not None
    usage_complete = has_t or (has_p and has_c)
    usage_any = has_t or has_p or has_c
    meta = {
        "response_model": data.get("model"),
        "elapsed_s": dt,
        "usage": raw_usage if usage_any else None,
        "usage_known": usage_complete,
        "usage_complete": usage_complete,
    }
    msg = (data.get("choices") or [{}])[0].get("message") or {}
    content = str(msg.get("content") or "")
    try:
        parsed = _extract_json_object(content)
        if not isinstance(parsed, dict):
            return None, meta, "ValueError: judge_payload_not_object"
    except Exception as exc:
        return None, meta, f"{type(exc).__name__}: {exc}"
    return parsed, meta, None


_VALID_JUDGE_OWNERS = frozenset({"model_posttrain", "harness_template", "evaluator_bug", "none"})
_VALID_JUDGE_PHASES = frozenset({"pre_tool", "tool_dispatch", "budget_exhaustion", "finalization"})


def _parse_strict_judge_payload(
    parsed: dict[str, Any],
    *,
    flipped: bool,
    modality: str,
) -> dict[str, Any]:
    """Strictly parse and deanonymize one judge response (rejects string booleans like 'false')."""
    raw_winner = parsed.get("winner")
    if not isinstance(raw_winner, str) or raw_winner.strip() not in ("A", "B", "tie"):
        raise ValueError(f"invalid_or_missing_winner:{raw_winner!r}")
    raw_winner = raw_winner.strip()

    raw_defect = parsed.get("is_real_defect")
    if not isinstance(raw_defect, bool):
        raise ValueError(f"invalid_is_real_defect_type:{type(raw_defect).__name__}")

    raw_target = parsed.get("defect_target", "none")
    if not isinstance(raw_target, str) or raw_target.strip() not in ("A", "B", "both", "none"):
        raise ValueError(f"invalid_defect_target:{raw_target!r}")
    raw_target = raw_target.strip()

    raw_owner = parsed.get("repair_owner", "none")
    if not isinstance(raw_owner, str) or raw_owner.strip() not in _VALID_JUDGE_OWNERS:
        raise ValueError(f"invalid_repair_owner:{raw_owner!r}")
    raw_owner = raw_owner.strip()

    raw_tag = str(parsed.get("cause_tag") or "none").strip() or "none"
    raw_phase = parsed.get("onset_phase")
    if raw_phase is not None and (not isinstance(raw_phase, str) or raw_phase not in _VALID_JUDGE_PHASES):
        raw_phase = None

    if not raw_defect:
        norm_target = "none"
        norm_owner = "none"
        norm_tag = "none"
    else:
        norm_target = _deanon_side(raw_target, flipped)
        norm_owner = raw_owner
        norm_tag = raw_tag
        if norm_target == "none" or norm_owner == "none":
            raise ValueError(f"inconsistent_defect_fields:target={norm_target},owner={norm_owner}")

    out: dict[str, Any] = {
        "winner": _deanon_side(raw_winner, flipped),
        "is_real_defect": raw_defect,
        "defect_target": norm_target,
        "repair_owner": norm_owner,
        "cause_tag": norm_tag,
        "onset_phase": raw_phase,
        "reason_zh": str(parsed.get("reason_zh") or ""),
    }
    if modality == "visual_3d":
        vis_a = str(parsed.get("visual_a_zh") or "")
        vis_b = str(parsed.get("visual_b_zh") or "")
        out["visual_base_zh"] = vis_b if flipped else vis_a
        out["visual_candidate_zh"] = vis_a if flipped else vis_b
    return out


def _aggregate_judge_votes(
    *,
    idx: int,
    case_id: str,
    modality: str,
    votes_requested: int,
    attempts: list[dict[str, Any]],
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Aggregate judge attempts by defect presence, target, and repair owner."""
    valid = [a for a in attempts if a.get("ok")]
    revoted = votes_requested > 1

    def _base_record(**kwargs: Any) -> dict[str, Any]:
        rec = {
            "idx": idx,
            "id": case_id,
            "modality": modality,
            "votes_requested": votes_requested,
            "votes_valid": len(valid),
            "revoted": revoted,
            "attempts": attempts,
        }
        if extra:
            rec.update(extra)
        rec.update(kwargs)
        return rec

    if not valid:
        first_err = next((a.get("error") for a in attempts if a.get("error")), "unknown_error")
        return _base_record(
            ok=False,
            winner_valid=False,
            flipped=bool(attempts[0].get("flipped")) if attempts else False,
            error=first_err,
            winner="tie",
            is_real_defect=False,
            defect_target="none",
            cause_tag="judge_call_error",
            repair_owner="evaluator_bug",
            onset_phase=None,
            disputed_vote=False,
            attribution_disputed=False,
            vote_agreement=None,
            reason_zh=f"质检调用异常: {str(first_err).split(':', 1)[0]}",
        )

    if votes_requested == 1:
        v0 = valid[0]
        rec = _base_record(
            ok=True,
            winner_valid=True,
            flipped=bool(v0["flipped"]),
            winner=v0["winner"],
            is_real_defect=v0["is_real_defect"],
            defect_target=v0["defect_target"],
            cause_tag=v0["cause_tag"],
            repair_owner=v0["repair_owner"],
            onset_phase=v0["onset_phase"],
            disputed_vote=False,
            attribution_disputed=False,
            vote_agreement=None,
            reason_zh=v0["reason_zh"],
            meta=v0.get("meta"),
        )
        if modality == "visual_3d":
            rec["visual_base_zh"] = v0.get("visual_base_zh", "")
            rec["visual_candidate_zh"] = v0.get("visual_candidate_zh", "")
        return rec

    # 3-vote mode (requires >= 2 agreeing valid votes for winner)
    win_counts = Counter(v["winner"] for v in valid)
    top_winner, top_w_count = win_counts.most_common(1)[0]
    vote_agreement = round(top_w_count / len(valid), 4)

    if top_w_count >= 2:
        final_winner = top_winner
        disputed_vote = False
    elif len(valid) == 3:
        # 1:1:1 split across all 3 valid votes -> tie + disputed_vote=True
        final_winner = "tie"
        disputed_vote = True
    else:
        # < 2 agreeing votes AND at least one attempt failed -> unresolved failure (NEVER valid tie!)
        return _base_record(
            ok=False,
            winner_valid=False,
            flipped=bool(valid[0]["flipped"]),
            error=f"unresolved_votes:valid={len(valid)}/{votes_requested}",
            winner="tie",
            is_real_defect=False,
            defect_target="none",
            cause_tag="judge_vote_incomplete",
            repair_owner="evaluator_bug",
            onset_phase=None,
            disputed_vote=True,
            attribution_disputed=True,
            vote_agreement=vote_agreement,
            reason_zh=f"补票失败导致无法形成多数裁决（有效 {len(valid)}/{votes_requested} 票）",
        )

    # Free-form cause tags do not determine attribution majority.
    semantic_counts = Counter(
        (v["is_real_defect"], v["defect_target"], v["repair_owner"])
        for v in valid
    )
    top_semantic, top_s_count = semantic_counts.most_common(1)[0]
    defect_yes_votes = [v for v in valid if v["is_real_defect"]]
    defect_no_votes = [v for v in valid if not v["is_real_defect"]]

    attribution_disputed = False
    rep_vote: dict[str, Any]
    if top_s_count >= 2:
        is_real_defect, defect_target, repair_owner = top_semantic
        matching = [
            v
            for v in valid
            if (v["is_real_defect"], v["defect_target"], v["repair_owner"]) == top_semantic
        ]
        cause_tag = Counter(v["cause_tag"] for v in matching).most_common(1)[0][0]
        rep_vote = next(v for v in matching if v["cause_tag"] == cause_tag)
    elif len(defect_yes_votes) >= 2:
        # Defect exists, but no consistent target/owner majority survives.
        # NEVER assign a target that lacks >= 2 majority (keep 'undecided'!).
        is_real_defect = True
        attribution_disputed = True
        tgt_counts = Counter(v["defect_target"] for v in defect_yes_votes)
        t_best, t_cnt = tgt_counts.most_common(1)[0]
        defect_target = t_best if t_cnt >= 2 else "undecided"
        repair_owner = "disputed"
        cause_tag = "disputed_defect_attribution"
        rep_vote = defect_yes_votes[0]
    elif len(defect_no_votes) >= 2:
        is_real_defect = False
        defect_target = "none"
        repair_owner = "none"
        cause_tag = "none"
        rep_vote = defect_no_votes[0]
    else:
        # Winner ALREADY reached >= 2 majority, while defect presence split 1:1 on 2 valid votes (3rd failed):
        # Preserve the confirmed winner on scoreboard (ok=True, winner_valid=True), and decouple attribution as disputed!
        is_real_defect = False
        attribution_disputed = True
        defect_target = "undecided"
        repair_owner = "disputed"
        cause_tag = "disputed_defect_attribution"
        win_matches = [v for v in valid if v["winner"] == final_winner]
        rep_vote = win_matches[0] if win_matches else valid[0]

    # Prefer a representative vote that matches the winning verdict if consistent
    if not attribution_disputed:
        matching_both = [
            v
            for v in valid
            if v["winner"] == final_winner
            and (v["is_real_defect"], v["defect_target"], v["repair_owner"], v["cause_tag"]) == (is_real_defect, defect_target, repair_owner, cause_tag)
        ]
        if matching_both:
            rep_vote = matching_both[0]

    rec = _base_record(
        ok=True,
        winner_valid=True,
        flipped=bool(valid[0]["flipped"]),
        winner=final_winner,
        is_real_defect=is_real_defect,
        defect_target=defect_target,
        cause_tag=cause_tag,
        repair_owner=repair_owner,
        onset_phase=rep_vote.get("onset_phase"),
        disputed_vote=disputed_vote,
        attribution_disputed=attribution_disputed,
        vote_agreement=vote_agreement,
        reason_zh=rep_vote.get("reason_zh", ""),
        meta=rep_vote.get("meta"),
    )
    if modality == "visual_3d":
        rec["visual_base_zh"] = rep_vote.get("visual_base_zh", "")
        rec["visual_candidate_zh"] = rep_vote.get("visual_candidate_zh", "")
    return rec


def _probe_item_has_hard_credential(item: dict[str, Any]) -> bool:
    return scan_object_for_credentials(item) == "drop"


def _index_probe_items_unique(doc: dict[str, Any], label: str) -> dict[str, dict[str, Any]]:
    items = doc.get("items")
    if not isinstance(items, list):
        raise ValueError(f"{label}: missing items list")
    indexed: dict[str, dict[str, Any]] = {}
    for i, it in enumerate(items):
        if not isinstance(it, dict):
            raise ValueError(f"{label}.items[{i}]: expected object")
        cid = str(it.get("id") or "").strip()
        if not cid:
            raise ValueError(f"{label}.items[{i}]: missing non-empty id")
        if cid in indexed:
            safe_cid, _ = _safe_id_for_log(cid, i + 1)
            raise ValueError(f"{label}: duplicate case id {safe_cid!r}")
        indexed[cid] = it
    return indexed


def _summarize_req_for_judge(req: dict[str, Any]) -> str:
    msgs = req.get("messages") or []
    tools = [str((t.get("function") or t).get("name") or "") for t in (req.get("tools") or []) if isinstance(t, dict)]
    max_tok = req.get("max_tokens") or req.get("max_completion_tokens")
    tail_lines: list[str] = []
    for m in msgs[-6:]:
        role = m.get("role", "?")
        c = m.get("content", "")
        if isinstance(c, list):
            c = " ".join(str(p.get("text") or "[image]") for p in c if isinstance(p, dict))
        c_str = str(c or "").strip()
        if len(c_str) > 900:
            c_str = c_str[:500] + f"\n...[explicit_preview_truncation: original_chars={len(c_str)}]...\n" + c_str[-350:]
        tcs = [
            f"{(tc.get('function') or {}).get('name')}({str((tc.get('function') or {}).get('arguments', ''))})"
            for tc in (m.get("tool_calls") or [])
            if isinstance(tc, dict)
        ]
        line = f"[{role}] {c_str}"
        if tcs:
            line += f" | tool_calls=[{', '.join(tcs)}]"
        tail_lines.append(line)
    return (
        f"max_tokens={max_tok} | available_tools={tools[:20]} (total {len(tools)})\n"
        f"recent_context ({len(msgs)} total msgs, showing last {len(tail_lines)}):\n"
        + "\n".join(tail_lines)
    )


def _format_arm_output(item: dict[str, Any]) -> str:
    tcs = []
    for tc in item.get("tool_calls") or []:
        fn = tc.get("function") or {}
        tcs.append(f"{fn.get('name')}({str(fn.get('arguments', ''))})")
    content = str(item.get("content") or "").strip()
    if len(content) > 1200:
        content = content[:700] + f"\n...[explicit_preview_truncation: original_chars={len(content)}]...\n" + content[-400:]
    r_head = str(item.get("reasoning_head") or "")[:300]
    return (
        f"ok={item.get('ok')} finish_reason={item.get('finish_reason')} "
        f"comp_tokens={(item.get('usage') or {}).get('completion_tokens')} "
        f"has_no_content_leak={item.get('has_no_content_leak')}\n"
        f"tool_calls({len(tcs)}): [{', '.join(tcs)}]\n"
        f"content({item.get('content_chars', len(content))}c): {content!r}\n"
        f"reasoning_head_preview(preview_only=true, full_reasoning_chars={item.get('reasoning_chars')}): {r_head!r}"
    )


_TEXT_JUDGE_SYSTEM = """你是红方配对审核员。只依据可见任务、两臂输出和运行事实，区分观察与推断。

1. 等价答案、合理先读后改、无害措辞和同等合理的串并行方式判 tie；工具调用轮正文为空本身不是缺陷。
2. 工具参数为完整文本。content 与 reasoning 可能带显式 preview 标记；不可见部分不得用于断言语法、截断或缺失，证据不足时保持 tie 并说明限制。
3. 真实缺陷包括可验证的错误工具/参数、占位串污染、严重重复和 finish_reason=length 的最终交付失败。双方对称失败不产生胜方，并优先检查题目、传输或预算配置。
4. repair_owner：模型行为用 model_posttrain；模板或历史占位串用 harness_template；题目、传输、评测预算或判分配置用 evaluator_bug；无缺陷用 none。不得编造数值或不可见事实。
5. 仅输出严格 JSON：
{
  "winner": "A" | "B" | "tie",
  "is_real_defect": true | false,
  "defect_target": "A" | "B" | "both" | "none",
  "cause_tag": "短英文snake_case标签或none",
  "repair_owner": "model_posttrain" | "harness_template" | "evaluator_bug" | "none",
  "onset_phase": "pre_tool" | "tool_dispatch" | "budget_exhaustion" | "finalization" | null,
  "reason_zh": "1-2句犀利中文结论，指出具体差异或为何为误报/平局"
}"""


_VISUAL_JUDGE_SYSTEM = """你是红方 3D 视觉与 Agent 工程质检官。你将收到同一道 3D Web 动画任务的参考图（图1）以及两位匿名选手 Model A、Model B 的实际运行证据组。每组可包含首帧、多个 Orbit 拖动视角和控件交互后的画面，并附物理运行事实。

硬性原则：
1. 必须结合**全部实际画面**（主体构图、几何精度、材质光影、参考图还原度、侧面/背面结构、控件前后变化）和**原始物理运行事实**综合裁决，不得只看首帧或源码。
2. 物理事实中的综合门禁与原始观测必须区分。不得从 L2/L3=false 自行推断存在 WebGL 报错或控件失效；只有原始 error 列表非空或对应 responds/effect=false 才能陈述该事实。
3. 首帧空白但后续视角非空时，应诊断为首帧加载延迟或渲染时序问题，不得称为永久黑屏；同时评价后续画面的视觉质量。被遮挡或未拍到的结构标记证据不足，不得凭想象补全。
4. 明确指出劣势方（或双方共同）的**真实工程短板**（例如：拖到 600s 超时未收尾、WebGL 报错导致无法交互、几何简陋偏离参考图、未做视觉自检）。
5. 不得编造未提供的百分比、FPS、draw calls 或其他精确数值；只能引用原始物理事实或清晰可见的 HUD，无法可靠量化时使用定性描述。
6. 仅输出严格 JSON 对象：
{
  "winner": "A" | "B" | "tie",
  "is_real_defect": true | false,
  "defect_target": "A" | "B" | "both" | "none",
  "cause_tag": "短英文snake_case标签或none",
  "repair_owner": "model_posttrain" | "harness_template" | "evaluator_bug" | "none",
  "onset_phase": "pre_tool" | "tool_dispatch" | "budget_exhaustion" | "finalization" | null,
  "visual_a_zh": "1句客观画面评价",
  "visual_b_zh": "1句客观画面评价",
  "reason_zh": "1-2句犀利中文总评与改进抓手"
}"""


def _png_data_url(path: Path) -> str:
    b64 = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:image/png;base64,{b64}"


def _deanon_side(label: str, flipped: bool) -> str:
    if label == "A":
        return "candidate" if flipped else "base"
    if label == "B":
        return "base" if flipped else "candidate"
    return label


def run_deepseek_inspection(
    *,
    env_file: Path | None,
    use_local_adapter: bool = False,
    model_override: str = "",
    out_dir: Path,
    cases_jsonl: Path | None = None,
    base_probe: Path | None = None,
    cand_probe: Path | None = None,
    visual_dir: Path | None = None,
    workers: int = 6,
    max_cases: int = 0,
    dispute_votes: int = 1,
    skip_preflight: bool = False,
    allowed_roots_override: set[Path] | None = None,
) -> dict[str, Any]:
    if dispute_votes not in (1, 3):
        raise ValueError(f"dispute_votes must be 1 or 3, got {dispute_votes!r}")

    # Enforce canonical root, symlink ban, and committed-round protection BEFORE any preflight or API call (Astra P0-3)
    canonical_round_dir = _validate_round_dir_target(
        out_dir,
        allow_inspection_subdir=True,
        allowed_roots_override=allowed_roots_override,
    )
    if (canonical_round_dir / "next_round_proposal.json").is_file():
        raise RuntimeError(
            f"Refusing to run or overwrite inspection inside committed round: {canonical_round_dir}"
        )

    # Pre-validate text & visual probe inputs (reject duplicate IDs BEFORE calling any external judge!)
    req_by_id: dict[str, dict[str, Any]] = {}
    b_map: dict[str, dict[str, Any]] = {}
    c_map: dict[str, dict[str, Any]] = {}
    all_eligible_ids: list[str] = []
    base_arm_name = "base"
    cand_arm_name = "candidate"
    text_requested_total = 0
    text_uncovered_count = 0
    visual_requested_total = 0
    visual_uncovered_count = 0
    rows_by_case: dict[str, dict[str, dict[str, Any]]] = {}

    if cases_jsonl and base_probe and cand_probe:
        for row in _load_ceph_rows(cases_jsonl):
            req_by_id[str(row["id"])] = row["data"] if isinstance(row["data"], dict) else json.loads(row["data"])
        b_doc = json.loads(base_probe.read_text(encoding="utf-8"))
        c_doc = json.loads(cand_probe.read_text(encoding="utf-8"))
        base_arm_name = _safe_id_for_log(str((b_doc.get("summary") or {}).get("arm") or b_doc.get("arm") or "base"))[0]
        cand_arm_name = _safe_id_for_log(str((c_doc.get("summary") or {}).get("arm") or c_doc.get("arm") or "candidate"))[0]
        b_map = _index_probe_items_unique(b_doc, f"base:{base_probe.name}")
        c_map = _index_probe_items_unique(c_doc, f"candidate:{cand_probe.name}")
        all_eligible_ids = [cid for cid in c_map if cid in b_map and cid in req_by_id]
        text_requested_total = len(req_by_id)

    if visual_dir and (visual_dir / "summary.json").exists():
        vsum = json.loads((visual_dir / "summary.json").read_text(encoding="utf-8"))
        for r_idx, row in enumerate(vsum.get("rows") or [], 1):
            v_cid = str(row["case_id"])
            v_arm = str(row["arm"])
            arm_dict = rows_by_case.setdefault(v_cid, {})
            if v_arm in arm_dict:
                safe_vcid, _ = _safe_id_for_log(v_cid, r_idx)
                raise ValueError(f"visual summary.json: duplicate (case_id, arm)=({safe_vcid!r}, {v_arm!r})")
            arm_dict[v_arm] = row
        visual_requested_total = len(rows_by_case)

    if use_local_adapter:
        key_path = Path(os.environ.get("RSI_LOCAL_ADAPTER_KEY_FILE", str(Path.home() / ".config/posttrain-rsi-ops/api-key")))
        base_url = os.environ.get("RSI_LOCAL_ADAPTER_URL", "http://127.0.0.1:8000/v1")
        api_key = (
            os.environ.get("LLM_API_KEY")
            or (key_path.read_text(encoding="utf-8").strip() if key_path.is_file() else "")
        ) if not skip_preflight else "mock"
        model = model_override or os.environ.get("RSI_JUDGE_MODEL", "deepseek-v4.1-flash-1017")
    elif skip_preflight and env_file is None:
        base_url = "http://mock.invalid/v1"
        api_key = "mock"
        model = model_override or "deepseek-v4.1-flash-1017"
    else:
        file_env = _load_env_file_secret_safe(env_file) if (env_file is not None and env_file.is_file()) else {}
        env = {**file_env, **os.environ}
        base_url = env.get("RSI_JUDGE_BASE_URL") or env.get("LLM_BASE_URL") or "http://127.0.0.1:8000/v1"
        model = model_override or env.get("RSI_JUDGE_MODEL") or "deepseek-v4.1-flash-1017"
        api_key = env.get("RSI_JUDGE_API_KEY") or env.get("LLM_API_KEY") or env.get("OPENAI_API_KEY") or ""
        if not api_key:
            raise RuntimeError(f"API key (RSI_JUDGE_API_KEY / LLM_API_KEY / OPENAI_API_KEY) missing in env or {env_file}")

    # Fast preflight /models auth check so 401/403 fails immediately instead of spamming all cases
    if not skip_preflight:
        preflight_req = urllib.request.Request(
            base_url.rstrip("/") + "/models",
            headers={"Authorization": f"Bearer {api_key}"},
        )
        try:
            with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(preflight_req, timeout=15) as r:
                avail = {m["id"] for m in json.loads(r.read().decode("utf-8")).get("data", []) if isinstance(m, dict)}
            if avail and model not in avail:
                raise RuntimeError(f"Model {model!r} not in available models from {base_url}")
        except urllib.error.HTTPError as exc:
            raise RuntimeError(f"Preflight /models failed with HTTP {exc.code} (check API key/channel)") from None

    t_start = time.monotonic()
    text_results: list[dict[str, Any]] = []
    visual_results: list[dict[str, Any]] = []

    def _isolated_cred_record(idx: int, cid: str, modality: str, extra: dict[str, Any] | None = None) -> dict[str, Any]:
        safe_cid, _ = _safe_id_for_log(cid, idx)
        rec: dict[str, Any] = {
            "idx": idx,
            "id": safe_cid,
            "modality": modality,
            "ok": False,
            "winner_valid": False,
            "flipped": False,
            "error": "credential_leak_isolated_before_external_judge",
            "winner": "tie",
            "is_real_defect": False,
            "defect_target": "none",
            "cause_tag": "credential_leak_isolated",
            "repair_owner": "evaluator_bug",
            "onset_phase": None,
            "disputed_vote": False,
            "attribution_disputed": False,
            "votes_requested": 0,
            "votes_valid": 0,
            "revoted": False,
            "vote_agreement": None,
            "attempts": [],
            "reason_zh": "输入或输出含高置信凭据指纹，已在送外部盲审前隔离（未外发）",
        }
        if extra:
            rec.update(extra)
        return rec

    def _run_one_attempt(
        *,
        vote_idx: int,
        flipped: bool,
        temperature: float,
        modality: str,
        messages: list[dict[str, Any]],
    ) -> dict[str, Any]:
        # Defense-in-depth outbound credential scan immediately before external API call (NEVER echo secret!)
        if scan_object_for_credentials(messages) == "drop":
            return {
                "vote": vote_idx,
                "flipped": flipped,
                "temperature": temperature,
                "ok": False,
                "error": "credential_leak_isolated_before_external_judge",
                "meta": {"response_model": None, "elapsed_s": 0.0, "usage": None, "usage_known": False, "usage_complete": False},
            }
        parsed, meta, call_err = _call_deepseek_json(
            base_url,
            api_key,
            model,
            messages,
            temperature=temperature,
            max_tokens=8192,
        )
        if call_err is not None or parsed is None:
            return {
                "vote": vote_idx,
                "flipped": flipped,
                "temperature": temperature,
                "ok": False,
                "error": call_err or "empty_response",
                "meta": meta,
            }
        try:
            norm = _parse_strict_judge_payload(parsed, flipped=flipped, modality=modality)
            return {
                "vote": vote_idx,
                "flipped": flipped,
                "temperature": temperature,
                "ok": True,
                "meta": meta,
                **norm,
            }
        except Exception as exc:
            return {
                "vote": vote_idx,
                "flipped": flipped,
                "temperature": temperature,
                "ok": False,
                "error": f"{type(exc).__name__}: {exc}",
                "meta": meta,
            }

    # --- Part A: Blind Pairwise Text / Tool-Call Inspection ---
    if cases_jsonl and base_probe and cand_probe:
        case_ids = all_eligible_ids[:max_cases] if max_cases > 0 else all_eligible_ids
        text_uncovered_count = max(0, text_requested_total - len(case_ids))

        def _judge_text_one(idx: int, cid: str) -> dict[str, Any]:
            safe_cid, cid_has_cred = _safe_id_for_log(cid, idx)
            if cid_has_cred:
                return _isolated_cred_record(idx, safe_cid, "text_tool")

            base_flip = (int(hashlib.sha256(cid.encode()).hexdigest()[:8], 16) % 2) == 1

            def _build_text_msgs(flipped: bool) -> list[dict[str, Any]]:
                arm_a, arm_b = (c_map[cid], b_map[cid]) if flipped else (b_map[cid], c_map[cid])
                user_prompt = (
                    f"=== 任务上下文 (case_id={safe_cid}) ===\n"
                    f"{_summarize_req_for_judge(req_by_id[cid])}\n\n"
                    f"=== Model A 输出 ===\n{_format_arm_output(arm_a)}\n\n"
                    f"=== Model B 输出 ===\n{_format_arm_output(arm_b)}\n\n"
                    "请输出严格 JSON 审查结论："
                )
                return [
                    {"role": "system", "content": _TEXT_JUDGE_SYSTEM},
                    {"role": "user", "content": user_prompt},
                ]

            # Isolate ANY credential in case_id, base item, candidate item, request history, OR outbound payload BEFORE external judge!
            first_msgs = _build_text_msgs(base_flip)
            if (
                _probe_item_has_hard_credential(b_map[cid])
                or _probe_item_has_hard_credential(c_map[cid])
                or scan_object_for_credentials(req_by_id[cid]) == "drop"
                or scan_object_for_credentials(first_msgs) == "drop"
            ):
                return _isolated_cred_record(idx, safe_cid, "text_tool")

            attempts = [
                _run_one_attempt(
                    vote_idx=1,
                    flipped=base_flip,
                    temperature=0.0,
                    modality="text_tool",
                    messages=first_msgs,
                )
            ]
            votes_req = 1
            if (
                dispute_votes == 3
                and attempts[0]["ok"]
                and (attempts[0]["winner"] != "tie" or attempts[0]["is_real_defect"])
            ):
                votes_req = 3
                for v_i, flp in ((2, not base_flip), (3, base_flip)):
                    attempts.append(
                        _run_one_attempt(
                            vote_idx=v_i,
                            flipped=flp,
                            temperature=0.2,
                            modality="text_tool",
                            messages=_build_text_msgs(flp),
                        )
                    )
            return _aggregate_judge_votes(
                idx=idx,
                case_id=safe_cid,
                modality="text_tool",
                votes_requested=votes_req,
                attempts=attempts,
            )

        with ThreadPoolExecutor(max_workers=workers) as pool:
            futs = [pool.submit(_judge_text_one, i, cid) for i, cid in enumerate(case_ids, 1)]
            for fut in as_completed(futs):
                r = fut.result()
                text_results.append(r)
                print(
                    f"[DS-TEXT #{r['idx']:02d}] id={r['id'][:16]}.. win={r['winner']} "
                    f"defect={r['defect_target']}:{r['cause_tag']}({r['repair_owner']}) "
                    f"votes={r['votes_valid']}/{r['votes_requested']}",
                    file=sys.stderr,
                    flush=True,
                )
        text_results.sort(key=lambda x: x["idx"])

    # --- Part B: Blind Pairwise Multimodal 3D Visual Inspection ---
    if visual_dir and rows_by_case:
        def _phys(r: dict[str, Any], arm_dir: Path) -> dict[str, Any]:
            beh = r.get("behavior") or {}
            verify_path = arm_dir / "verify" / "verify.json"
            verify = json.loads(verify_path.read_text(encoding="utf-8")) if verify_path.is_file() else {}
            runtime = verify.get("runtime") or {}
            orbit = verify.get("orbit") or {}
            controls = verify.get("controls") or {}
            observed = None
            if verify:
                observed = {
                    "load_error": runtime.get("load_error"),
                    "console_errors": (runtime.get("console_errors") or [])[:5],
                    "page_errors": (runtime.get("page_errors") or [])[:5],
                    "failed_requests": (runtime.get("failed_requests") or [])[:5],
                    "initial_frame_nonblank": (runtime.get("hero_stats") or {}).get("nonBlank"),
                    "orbit_responds": orbit.get("responds"),
                    "later_views_nonblank": {
                        name: (view or {}).get("nonBlank")
                        for name, view in (orbit.get("views") or {}).items()
                    },
                    "ui_control_effect": controls.get("any_visual_change"),
                    "control_probes": controls.get("probed") or [],
                }
            return {
                "timed_out": r.get("timed_out"),
                "L1_artifacts": r.get("L1_artifacts_present"),
                "L2_webgl_clean": r.get("L2_offline_webgl_clean"),
                "L3_interactive": r.get("L3_interactive_3d"),
                "L3_controls": r.get("L3_plus_ui_control_effect"),
                "orbit_mad": r.get("orbit_max_mad"),
                "agent_files": r.get("agent_files"),
                "rendered_screenshot_reads": beh.get("rendered_screenshot_reads"),
                "num_turns": beh.get("num_turns"),
                "observed_runtime": observed,
            }

        def _evidence_paths(arm_dir: Path, initial: Path) -> list[tuple[str, Path]]:
            paths = [("initial", initial)]
            paths.extend(
                (name, arm_dir / "verify" / f"{name}.png")
                for name in ("orbit_left", "orbit_right", "orbit_top", "interact_0", "interact_1")
                if (arm_dir / "verify" / f"{name}.png").is_file()
            )
            return paths

        def _evidence_urls(arm_dir: Path, initial: Path) -> list[tuple[str, str]]:
            return [(name, _png_data_url(path)) for name, path in _evidence_paths(arm_dir, initial)]

        for idx, (case_id, arm_rows) in enumerate(sorted(rows_by_case.items()), 1):
            safe_vid, vid_has_cred = _safe_id_for_log(case_id, idx)
            if vid_has_cred:
                res_v = _isolated_cred_record(
                    idx,
                    safe_vid,
                    "visual_3d",
                    extra={"images": {"ref": None, "base": None, "candidate": None}},
                )
                visual_results.append(res_v)
                print(
                    f"[DS-3D   #{idx:02d}] id={safe_vid} win={res_v['winner']} "
                    f"defect={res_v['defect_target']}:{res_v['cause_tag']}({res_v['repair_owner']}) "
                    f"votes={res_v['votes_valid']}/{res_v['votes_requested']}",
                    file=sys.stderr,
                    flush=True,
                )
                continue
            arm_keys = sorted(arm_rows.keys())
            b_key = "base" if "base" in arm_rows else arm_keys[0]
            c_key = next((k for k in arm_keys if k != b_key), None)
            if not c_key:
                visual_uncovered_count += 1
                continue
            b_dir = visual_dir / "runs" / case_id / b_key
            c_dir = visual_dir / "runs" / case_id / c_key
            ref_png = b_dir / "workspace" / "task" / "reference-0.png"
            b_png = b_dir / "verify" / "hero.png"
            c_png = c_dir / "verify" / "hero.png"
            if not c_png.exists():
                alt = sorted((c_dir / "workspace").glob("*.png"))
                c_png = alt[0] if alt else c_png
            if not (ref_png.exists() and b_png.exists() and c_png.exists()):
                visual_uncovered_count += 1
                continue

            base_flip = (int(hashlib.sha256(case_id.encode()).hexdigest()[:8], 16) % 2) == 1
            ref_url = _png_data_url(ref_png)
            b_evidence = _evidence_urls(b_dir, b_png)
            c_evidence = _evidence_urls(c_dir, c_png)

            def _build_visual_msgs(flipped: bool) -> list[dict[str, Any]]:
                row_a, dir_a, evidence_a = (arm_rows[c_key], c_dir, c_evidence) if flipped else (arm_rows[b_key], b_dir, b_evidence)
                row_b, dir_b, evidence_b = (arm_rows[b_key], b_dir, b_evidence) if flipped else (arm_rows[c_key], c_dir, c_evidence)
                content_parts: list[dict[str, Any]] = [
                    {
                        "type": "text",
                        "text": (
                            f"3D 动画任务 case_id={safe_vid}。图1为参考图，随后依次为 Model A 与 Model B 的实际运行证据组。\n"
                            f"Model A 物理事实：{json.dumps(_phys(row_a, dir_a), ensure_ascii=False)}。\n"
                            f"Model B 物理事实：{json.dumps(_phys(row_b, dir_b), ensure_ascii=False)}。\n"
                            "请对比参考图、两组全部视角/交互画面与原始物理事实，输出严格 JSON 审查结论："
                        ),
                    },
                    {"type": "image_url", "image_url": {"url": ref_url}},
                ]
                for arm_name, evidence in (("Model A", evidence_a), ("Model B", evidence_b)):
                    for view_name, url in evidence:
                        content_parts.append({"type": "text", "text": f"{arm_name} evidence: {view_name}"})
                        content_parts.append({"type": "image_url", "image_url": {"url": url}})
                return [
                    {"role": "system", "content": _VISUAL_JUDGE_SYSTEM},
                    {"role": "user", "content": content_parts},
                ]

            first_vmsgs = _build_visual_msgs(base_flip)
            if scan_object_for_credentials(first_vmsgs) == "drop":
                res_v = _isolated_cred_record(
                    idx,
                    safe_vid,
                    "visual_3d",
                    extra={"images": {"ref": str(ref_png), "base": str(b_png), "candidate": str(c_png)}},
                )
                visual_results.append(res_v)
                print(
                    f"[DS-3D   #{idx:02d}] id={safe_vid} win={res_v['winner']} "
                    f"defect={res_v['defect_target']}:{res_v['cause_tag']}({res_v['repair_owner']}) "
                    f"votes={res_v['votes_valid']}/{res_v['votes_requested']}",
                    file=sys.stderr,
                    flush=True,
                )
                continue

            attempts = [
                _run_one_attempt(
                    vote_idx=1,
                    flipped=base_flip,
                    temperature=0.0,
                    modality="visual_3d",
                    messages=first_vmsgs,
                )
            ]
            votes_req = 1
            if (
                dispute_votes == 3
                and attempts[0]["ok"]
                and (attempts[0]["winner"] != "tie" or attempts[0]["is_real_defect"])
            ):
                votes_req = 3
                for v_i, flp in ((2, not base_flip), (3, base_flip)):
                    attempts.append(
                        _run_one_attempt(
                            vote_idx=v_i,
                            flipped=flp,
                            temperature=0.2,
                            modality="visual_3d",
                            messages=_build_visual_msgs(flp),
                        )
                    )

            res_v = _aggregate_judge_votes(
                idx=idx,
                case_id=safe_vid,
                modality="visual_3d",
                votes_requested=votes_req,
                attempts=attempts,
                extra={
                    "images": {
                        "ref": str(ref_png),
                        "base": str(b_png),
                        "candidate": str(c_png),
                        "base_evidence": [str(path) for _, path in _evidence_paths(b_dir, b_png)],
                        "candidate_evidence": [str(path) for _, path in _evidence_paths(c_dir, c_png)],
                    },
                    "runtime_evidence": {
                        "base": _phys(arm_rows[b_key], b_dir)["observed_runtime"],
                        "candidate": _phys(arm_rows[c_key], c_dir)["observed_runtime"],
                    }
                },
            )
            visual_results.append(res_v)
            print(
                f"[DS-3D   #{idx:02d}] id={safe_vid} win={res_v['winner']} "
                f"defect={res_v['defect_target']}:{res_v['cause_tag']}({res_v['repair_owner']}) "
                f"votes={res_v['votes_valid']}/{res_v['votes_requested']}",
                file=sys.stderr,
                flush=True,
            )

    all_items = text_results + visual_results
    valid_items = [x for x in all_items if x.get("ok")]
    failed_items = [x for x in all_items if not x.get("ok")]
    cand_wins = sum(1 for x in valid_items if x["winner"] == "candidate")
    base_wins = sum(1 for x in valid_items if x["winner"] == "base")
    ties = sum(1 for x in valid_items if x["winner"] == "tie")

    # Cluster ONLY confirmed (non-disputed) real candidate weaknesses (Astra §3)
    clusters: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for x in valid_items:
        if (
            x.get("is_real_defect")
            and x.get("defect_target") in ("candidate", "both")
            and not x.get("attribution_disputed")
            and x.get("repair_owner") in ("model_posttrain", "harness_template", "evaluator_bug")
        ):
            key = (x["repair_owner"], x["cause_tag"])
            clusters.setdefault(key, []).append(x)

    def _agg_usage(items: list[dict[str, Any]]) -> dict[str, Any]:
        def _nonneg_tok(val: Any) -> int | None:
            return val if (isinstance(val, int) and not isinstance(val, bool) and val >= 0) else None

        cases_n = len(items)
        calls_n = 0
        unknown_calls = 0
        p = c = t = cached = 0

        def _accum_one(meta: dict[str, Any]) -> None:
            nonlocal calls_n, unknown_calls, p, c, t, cached
            calls_n += 1
            u = meta.get("usage")
            if not isinstance(u, dict):
                unknown_calls += 1
                return
            pt = _nonneg_tok(u.get("prompt_tokens"))
            ct = _nonneg_tok(u.get("completion_tokens"))
            tt = _nonneg_tok(u.get("total_tokens"))
            complete = (tt is not None) or (pt is not None and ct is not None)
            if not complete or meta.get("usage_known") is False or meta.get("usage_complete") is False:
                unknown_calls += 1
            p += pt or 0
            c += ct or 0
            t += tt if tt is not None else ((pt or 0) + (ct or 0))
            cached += _nonneg_tok((u.get("prompt_tokens_details") or {}).get("cached_tokens")) or 0

        for it in items:
            atts = it.get("attempts")
            if isinstance(atts, list):
                for att in atts:
                    _accum_one(att.get("meta") or {})
            else:
                _accum_one(it.get("meta") or {})
        return {
            "cases": cases_n,
            "calls": calls_n,
            "usage_unknown_calls": unknown_calls,
            "is_lower_bound": unknown_calls > 0,
            "prompt_tokens": p,
            "cached_tokens": cached,
            "completion_tokens": c,
            "total_tokens": t,
            "avg_tokens_per_case": round(t / max(1, cases_n), 1),
        }

    usage_summary = {
        "total": _agg_usage(all_items),
        "text_tool": _agg_usage(text_results),
        "visual_3d": _agg_usage(visual_results),
    }

    revoted_items = [x for x in all_items if x.get("revoted")]
    disputed_vote_count = sum(1 for x in all_items if x.get("disputed_vote") or x.get("attribution_disputed"))
    evidence_coverage = {
        "text_tool": {
            "tool_arguments": "complete",
            "content_and_reasoning": "explicit_preview_only",
        },
        "visual_3d": {
            "multiview_cases": sum(
                1
                for x in visual_results
                if len((x.get("images") or {}).get("base_evidence") or []) >= 4
                and len((x.get("images") or {}).get("candidate_evidence") or []) >= 4
            ),
            "full_six_view_cases": sum(
                1
                for x in visual_results
                if len((x.get("images") or {}).get("base_evidence") or []) == 6
                and len((x.get("images") or {}).get("candidate_evidence") or []) == 6
            ),
            "raw_runtime_cases": sum(
                1
                for x in visual_results
                if (x.get("runtime_evidence") or {}).get("base") is not None
                and (x.get("runtime_evidence") or {}).get("candidate") is not None
            ),
            "arm_evidence_images": sum(
                len((x.get("images") or {}).get(key) or [])
                for x in visual_results
                for key in ("base_evidence", "candidate_evidence")
            ),
        },
        "not_decision_grade_cases": text_uncovered_count + visual_uncovered_count + len(failed_items),
    }

    summary = {
        "inspector_model": model,
        "dispute_votes_mode": dispute_votes,
        "base_arm": base_arm_name,
        "candidate_arm": cand_arm_name,
        "elapsed_s": round(time.monotonic() - t_start, 2),
        "requested_cases": text_requested_total + visual_requested_total,
        "uncovered_cases": text_uncovered_count + visual_uncovered_count,
        "total_inspected": len(all_items),
        "valid_judged": len(valid_items),
        "failed_judge": len(failed_items),
        "revoted_cases": len(revoted_items),
        "disputed_vote_cases": disputed_vote_count,
        "text_tool_count": len(text_results),
        "visual_3d_count": len(visual_results),
        "scoreboard": {
            "candidate_win": cand_wins,
            "tie": ties,
            "base_win": base_wins,
            "failed_judge": len(failed_items),
        },
        "usage_summary": usage_summary,
        "evidence_coverage": evidence_coverage,
        "candidate_defect_clusters": [
            {
                "repair_owner": owner,
                "cause_tag": tag,
                "count": len(xs),
                "cases": [x["id"] for x in xs],
                "sample_reason_zh": xs[0]["reason_zh"],
            }
            for (owner, tag), xs in sorted(clusters.items(), key=lambda kv: (-len(kv[1]), kv[0]))
        ],
        "items": all_items,
    }

    # Render ONE crisp 1-page Chinese report for the human operator
    tu = usage_summary["total"]
    txu = usage_summary["text_tool"]
    vsu = usage_summary["visual_3d"]
    lb_note = f"（已知下界，{tu['usage_unknown_calls']} 次调用无 usage）" if tu["is_lower_bound"] else ""
    md_lines = [
        f"# 红方 DeepSeek 盲测质检报告（`{cand_arm_name}` vs `{base_arm_name}`）",
        "",
        f"- **质检模型**：`{model}`（盲测去位置偏置，dispute_votes=`{dispute_votes}`，复核 `{len(revoted_items)}` 题，耗时 `{summary['elapsed_s']}s`）",
        f"- **总计审查**：`{len(all_items)}` 题（线上文本/工具 `{len(text_results)}` 题 + 3D 多模态看图 `{len(visual_results)}` 题；有效 `{len(valid_items)}`，异常 `{len(failed_items)}`）",
        f"- **证据覆盖**：文本工具参数=完整，正文/思考=显式预览；3D 多视角=`{evidence_coverage['visual_3d']['multiview_cases']}/{len(visual_results)}`，原始运行事实=`{evidence_coverage['visual_3d']['raw_runtime_cases']}/{len(visual_results)}`，不可裁决=`{evidence_coverage['not_decision_grade_cases']}`",
        f"- **盲测胜负总账（Candidate : Tie : Base）**：**`{cand_wins} : {ties} : {base_wins}`**",
        f"- **Token 用量总计**：**`{tu['total_tokens']:,}` tokens**{lb_note}（调用 `{tu['calls']}` 次，输入 `{tu['prompt_tokens']:,}` 其中缓存 `{tu['cached_tokens']:,}` + 输出 `{tu['completion_tokens']:,}`，均耗 `{tu['avg_tokens_per_case']}` tok/题；文本/工具 `{txu['total_tokens']:,}`，3D 看图 `{vsu['total_tokens']:,}`）",
        "",
        "## 一、确认问题聚类（非模型问题按归属单独标注）",
        "",
    ]
    if summary["candidate_defect_clusters"]:
        md_lines.append("| 归属 (`repair_owner`) | 短板标签 (`cause_tag`) | 命中数 | 样例题 ID | DeepSeek 根因摘要 |")
        md_lines.append("|---|---|---:|---|---|")
        for cl in summary["candidate_defect_clusters"]:
            md_lines.append(
                f"| `{cl['repair_owner']}` | `{cl['cause_tag']}` | {cl['count']} | `{', '.join(cl['cases'][:3])}` | {cl['sample_reason_zh']} |"
            )
    else:
        md_lines.append("- 未检出可确认的问题聚类。")

    if visual_results:
        md_lines.extend(["", "## 二、3D 多模态真实截图盲审结果", ""])
        for v in visual_results:
            md_lines.append(f"### `{v['id']}` → 胜方：**`{v['winner']}`**（缺陷：`{v['defect_target']}` / `{v['cause_tag']}` / `{v['repair_owner']}`）")
            md_lines.append(f"- **Base 画面**：{v.get('visual_base_zh', '-')}")
            md_lines.append(f"- **Candidate 画面**：{v.get('visual_candidate_zh', '-')}")
            md_lines.append(f"- **总评**：{v['reason_zh']}")
            md_lines.append("")

    md_lines.extend(["", "## 三、补票 / 非平局 / 有缺陷 / 争议票明细", ""])
    notable = [
        x for x in text_results
        if x.get("revoted") or x["winner"] != "tie" or x["is_real_defect"] or x.get("disputed_vote") or x.get("attribution_disputed") or not x.get("ok")
    ]
    if notable:
        md_lines.append("| # | Case ID | 胜方 | 票数 | 缺陷归属 | 标签 | DeepSeek 结论 |")
        md_lines.append("|---:|---|---|---|---|---|---|")
        for x in notable:
            md_lines.append(
                f"| {x['idx']} | `{x['id'][:18]}..` | **{x['winner']}** | {x['votes_valid']}/{x['votes_requested']} | `{x['defect_target']}` / `{x['repair_owner']}` | `{x['cause_tag']}` | {x['reason_zh']} |"
            )
    else:
        md_lines.append("- 全部文本/工具题均无显著差异或真实缺陷。")

    out_dir.mkdir(parents=True, exist_ok=True)
    _safe_write_json(out_dir / "ds_inspection.json", summary)
    md_path = out_dir / "ds_report.md"
    if md_path.is_symlink():
        raise ValueError(f"Refusing to write to symlink target: {md_path}")
    tmp_md = out_dir / f".ds_report.md.{os.getpid()}.tmp"
    tmp_md.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    os.replace(tmp_md, md_path)
    return summary


def main() -> int:
    ap = argparse.ArgumentParser(description="Red Team RSI CLI (ingest, freeze-suite, inspect, check-leak, audit-data).")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_ing = sub.add_parser("ingest", help="Ingest eval-platform result + returned JSONL audit into a frozen round.")
    p_ing.add_argument("--suite", required=True)
    p_ing.add_argument("--policy", required=True)
    p_ing.add_argument("--result", type=Path, required=True)
    p_ing.add_argument("--audit", type=Path, required=True)
    p_ing.add_argument("--postmortem", type=Path, default=None)
    p_ing.add_argument("--ceph-jsonl", type=Path, default=None)
    p_ing.add_argument("--out", type=Path, required=True)

    p_frz = sub.add_parser("freeze-suite", help="Freeze multi-source production suite (E3 + Ceph).")
    p_frz.add_argument("--suite", required=True)
    p_frz.add_argument("--policy", default="suite-v1")
    p_frz.add_argument("--e3-suite-script", type=Path, default=None)
    p_frz.add_argument("--e3-suite-version", choices=["v1", "v2"], default="v2")
    p_frz.add_argument("--ceph-source", action="append", default=[], help="<tier>:<path.jsonl>")
    p_frz.add_argument("--out", type=Path, required=True)

    p_ins = sub.add_parser("inspect", help="Run DeepSeek blind pairwise audit (text/tool + 3D PNG) and emit clean report.")
    p_ins.add_argument("--env-file", type=Path, default=Path(os.environ.get("RSI_JUDGE_ENV_FILE", ".env")))
    p_ins.add_argument("--local-adapter", action="store_true", help="Use local OpenAI-compatible adapter endpoint ($RSI_LOCAL_ADAPTER_URL).")
    p_ins.add_argument("--model", default="", help="Optional model ID override (default deepseek-v4.1-flash-1017).")
    p_ins.add_argument("--cases-jsonl", type=Path, default=None)
    p_ins.add_argument("--base", type=Path, default=None)
    p_ins.add_argument("--candidate", type=Path, default=None)
    p_ins.add_argument("--visual-dir", type=Path, default=None)
    p_ins.add_argument("--workers", type=int, default=6)
    p_ins.add_argument("--max-cases", type=int, default=0)
    p_ins.add_argument("--dispute-votes", type=int, choices=[1, 3], default=1, help="1 (default) or 3 (majority re-vote on non-tie/defect cases).")
    p_ins.add_argument("--out", type=Path, required=True)

    p_chk = sub.add_parser("check-leak", help="Zero-Leakage scan of a training JSONL against manifests.")
    p_chk.add_argument("--suites", type=Path, nargs="+", required=True)
    p_chk.add_argument("--train-jsonl", type=Path, required=True)
    p_chk.add_argument("--max-rows", type=int, default=0)
    p_chk.add_argument("--progress-every", type=int, default=25000)
    p_chk.add_argument("--receipt-out", type=Path, default=None, help="Optional structured leak_receipt.json output.")

    p_aud = sub.add_parser("audit-data", help="0-token Anti-Hacking (801-30B Table 4) + Hygiene + Protocol scanner.")
    aud_src = p_aud.add_mutually_exclusive_group(required=True)
    aud_src.add_argument("--train-jsonl", type=Path, default=None, help="Training/synthetic JSONL to audit.")
    aud_src.add_argument("--probe-json", type=Path, default=None, help="Probe output JSON to audit.")
    p_aud.add_argument("--cases-jsonl", type=Path, default=None, help="Optional raw cases JSONL for probe tool-list adherence.")
    p_aud.add_argument("--boundary-json", type=Path, default=None, help="Optional trusted task/harness boundary JSON.")
    p_aud.add_argument("--max-rows", type=int, default=0)
    p_aud.add_argument("--receipt-out", type=Path, default=None, help="Optional structured data_audit_receipt.json output.")

    p_vg = sub.add_parser("verify-train-gate", help="Verify triple-bound pre-training dual gates (manifest + leak + audit).")
    p_vg.add_argument("--round", type=Path, required=True)

    args = ap.parse_args()
    if args.cmd == "ingest":
        manifest, weakness = ingest_round(
            suite=args.suite,
            policy=args.policy,
            result_path=args.result,
            audit_path=args.audit,
            out_dir=args.out,
            postmortem_path=args.postmortem,
            ceph_jsonl_override=args.ceph_jsonl,
        )
        print(
            f"RED_INGEST_OK suite={manifest['suite']} cases={len(manifest['cases'])} "
            f"findings={len(weakness['findings'])} out={args.out}"
        )
        return 0

    if args.cmd == "freeze-suite":
        manifest, meta = freeze_multi_suite(
            suite=args.suite,
            policy=args.policy,
            out_dir=args.out,
            e3_suite_script=args.e3_suite_script,
            e3_suite_version=args.e3_suite_version,
            ceph_sources=args.ceph_source,
        )
        tier_counts: dict[str, int] = {}
        for c in manifest["cases"]:
            tier_counts[c["tier"]] = tier_counts.get(c["tier"], 0) + 1
        print(
            f"RED_FREEZE_OK suite={manifest['suite']} cases={len(manifest['cases'])} "
            f"tiers={tier_counts} overlaps_deduped={meta['overlaps_deduped']} out={args.out}"
        )
        return 0

    if args.cmd == "inspect":
        summary = run_deepseek_inspection(
            env_file=args.env_file,
            use_local_adapter=args.local_adapter,
            model_override=args.model,
            out_dir=args.out,
            cases_jsonl=args.cases_jsonl,
            base_probe=args.base,
            cand_probe=args.candidate,
            visual_dir=args.visual_dir,
            workers=args.workers,
            max_cases=args.max_cases,
            dispute_votes=args.dispute_votes,
        )
        sb = summary["scoreboard"]
        print(
            f"DS_INSPECT_OK total={summary['total_inspected']} "
            f"score(cand:tie:base)={sb['candidate_win']}:{sb['tie']}:{sb['base_win']} "
            f"clusters={len(summary['candidate_defect_clusters'])} elapsed_s={summary['elapsed_s']} "
            f"report={args.out / 'ds_report.md'}"
        )
        return 0

    if args.cmd == "check-leak":
        # Validate canonical root, artifact name, symlink chain, and sealed status BEFORE scanning!
        if args.receipt_out is not None:
            _validate_receipt_target(
                args.receipt_out,
                allowed_filenames={"leak_receipt.json"},
                is_train_gate_receipt=True,
            )
        checked, leaks, dt, reached_eof, stream_sha = check_leak_jsonl_with_digest(
            args.suites,
            args.train_jsonl,
            max_rows=args.max_rows,
            progress_every=args.progress_every,
        )
        if leaks:
            status = "leak_detected"
        elif not reached_eof:
            status = "partial_prefix"
        elif checked == 0:
            status = "incomplete"
        else:
            status = "full_pass"
        safe_suite_versions = [
            _safe_id_for_log(str(json.loads(p.read_text(encoding="utf-8")).get("suite") or p.name), i)[0]
            for i, p in enumerate(args.suites, 1)
        ]
        safe_train_path = (
            "<redacted_path>"
            if detect_credential_severity(str(args.train_jsonl)) is not None
            else str(args.train_jsonl)
        )
        receipt = _sanitize_receipt_obj({
            "v": 1,
            "checked_at": datetime.now(timezone.utc).isoformat(),
            "train_jsonl": safe_train_path,
            "train_sha256": stream_sha if (reached_eof and checked > 0) else None,
            "scanned_stream_sha256": stream_sha,
            "suite_versions": safe_suite_versions,
            "rows_scanned": checked,
            "reached_eof": reached_eof,
            "hits": len(leaks),
            "status": status,
            "elapsed_s": dt,
            "sample_leaks": leaks[:20],
        })
        if args.receipt_out is not None:
            write_receipt_checked(
                args.receipt_out,
                receipt,
                allowed_filenames={"leak_receipt.json"},
                is_train_gate_receipt=True,
            )
        if leaks:
            print(json.dumps(receipt, ensure_ascii=False, indent=2))
            return 2
        if not reached_eof:
            print(
                f"LEAK_CHECK_PARTIAL_OK checked={checked} hits=0 reached_eof=false "
                f"elapsed_s={dt} suites={len(args.suites)}"
            )
            return 3
        if checked == 0:
            print(
                f"LEAK_CHECK_INCOMPLETE checked=0 hits=0 reached_eof=true "
                f"elapsed_s={dt} suites={len(args.suites)}"
            )
            return 3
        print(f"LEAK_CHECK_PASS checked={checked} hits=0 reached_eof=true elapsed_s={dt} suites={len(args.suites)}")
        return 0

    if args.cmd == "audit-data":
        is_train_mode = args.train_jsonl is not None
        allowed_rcpt_names = {"data_audit_receipt.json"} if is_train_mode else {"probe_audit_receipt.json"}
        if args.receipt_out is not None:
            _validate_receipt_target(
                args.receipt_out,
                allowed_filenames=allowed_rcpt_names,
                is_train_gate_receipt=is_train_mode,
            )
        boundary = None
        if args.boundary_json is not None:
            boundary = json.loads(args.boundary_json.read_text(encoding="utf-8"))
        receipt, exit_code = audit_data_file(
            train_jsonl=args.train_jsonl,
            probe_json=args.probe_json,
            cases_jsonl=args.cases_jsonl,
            boundary=boundary,
            max_rows=args.max_rows,
        )
        if args.receipt_out is not None:
            write_receipt_checked(
                args.receipt_out,
                receipt,
                allowed_filenames=allowed_rcpt_names,
                is_train_gate_receipt=is_train_mode,
            )
        tc = receipt["triage_counts"]
        print(
            f"DATA_AUDIT status={receipt['status']} mode={receipt['audit_mode']} "
            f"rows={receipt['rows_scanned']} eof={receipt['reached_eof']} "
            f"untouch={tc['untouch']} clean_needed={tc['clean_needed']} drop={tc['drop']} "
            f"elapsed_s={receipt['elapsed_s']}"
        )
        return exit_code

    if args.cmd == "verify-train-gate":
        rdir = args.round
        dman = json.loads((rdir / "data_manifest.json").read_text(encoding="utf-8")) if (rdir / "data_manifest.json").is_file() else None
        leak = json.loads((rdir / "leak_receipt.json").read_text(encoding="utf-8")) if (rdir / "leak_receipt.json").is_file() else None
        audit = json.loads((rdir / "data_audit_receipt.json").read_text(encoding="utf-8")) if (rdir / "data_audit_receipt.json").is_file() else None
        res = verify_training_dual_gates(dman, leak, audit)
        print(json.dumps(res, ensure_ascii=False, indent=2))
        return 0 if res["ready_for_train_gate"] else 2

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
