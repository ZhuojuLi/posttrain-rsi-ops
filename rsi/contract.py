#!/usr/bin/env python3
"""Minimal Red-vs-Blue RSI post-training contracts, canonical fingerprinting, and smoke checks.

Zero third-party dependencies (Python 3.10+ stdlib only).
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import os
import re
import sys
import unicodedata
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
RSI_DIR = Path(__file__).resolve().parent


def resolve_rsi_config_path(config_path: Path | None = None) -> Path:
    """Resolve active RSI config path: explicit arg > $POSTTRAIN_OPS_CONFIG > rsi/config.json > rsi/config.example.json."""
    if config_path is not None:
        return config_path
    env_cfg = os.environ.get("POSTTRAIN_OPS_CONFIG", "").strip()
    if env_cfg:
        return Path(env_cfg).expanduser()
    local_cfg = RSI_DIR / "config.json"
    if local_cfg.is_file():
        return local_cfg
    return RSI_DIR / "config.example.json"


def load_rsi_config(config_path: Path | None = None) -> dict[str, Any]:
    """Load RSI workspace config and resolve relative paths against $POSTTRAIN_OPS_ROOT (or repo root)."""
    cfg_p = resolve_rsi_config_path(config_path)
    cfg = json.loads(cfg_p.read_text(encoding="utf-8"))
    base_root = Path(os.environ.get("POSTTRAIN_OPS_ROOT", "").strip() or REPO_ROOT).expanduser().resolve()

    def _resolve_val(raw: Any) -> Any:
        if not isinstance(raw, str) or not raw.strip():
            return raw
        p = Path(raw).expanduser()
        if not p.is_absolute():
            return str((base_root / p).resolve())
        return raw

    for top_key in ("repo_root", "runtime_root", "lock_file"):
        if top_key in cfg:
            cfg[top_key] = _resolve_val(cfg[top_key])
    if isinstance(cfg.get("paths"), dict):
        cfg["paths"] = {k: _resolve_val(v) for k, v in cfg["paths"].items()}
    return cfg

# ---------------------------------------------------------------------------
# 1. Exact 2-Group JSON Schemas (4 handoff files per round)
# ---------------------------------------------------------------------------

S: dict[str, Any] = {"type": "string", "minLength": 1}
N: dict[str, Any] = {"type": "integer", "minimum": 0}
H: dict[str, Any] = {"type": "string", "pattern": "^[0-9a-f]{64}$"}


def arr(items: dict[str, Any]) -> dict[str, Any]:
    return {"type": "array", "items": items}


def obj(**fields: dict[str, Any]) -> dict[str, Any]:
    return {
        "type": "object",
        "properties": fields,
        "required": list(fields),
        "additionalProperties": False,
    }


def enum(*values: str) -> dict[str, Any]:
    return {"enum": list(values)}


def nullable(schema: dict[str, Any]) -> dict[str, Any]:
    return {"anyOf": [schema, {"type": "null"}]}


SOURCE_SCHEMA = obj(name=S, sha256=H)
CASE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "id": S,
        "tier": enum("anchor", "adversarial", "blind_holdout", "retired"),
        "dim": S,
        "keys": arr(H),
        "confidential": {"type": "boolean"},
    },
    "required": ["id", "tier", "dim", "keys"],
    "additionalProperties": False,
}
FINDING_SCHEMA = obj(
    arm=S,
    cause=S,
    kind=enum("observed", "hypothesis"),
    repair_owner=enum("model_posttrain", "harness_template", "evaluator_bug"),
    onset_phase=nullable(enum("pre_tool", "tool_dispatch", "budget_exhaustion", "finalization")),
    n=N,
    eligible=N,
    ref=S,
)
METRIC_SCHEMA = obj(
    dim=S,
    paired=N,
    wins=N,
    losses=N,
    delta_pp=nullable({"type": "number"}),
)
COMPARISON_SCHEMA = obj(
    arm=nullable(S),
    verdict=enum("pass", "fail", "inconclusive"),
    metrics=arr(METRIC_SCHEMA),
    reasons=arr(S),
)

RED_TO_BLUE: dict[str, dict[str, Any]] = {
    "suite_manifest.json": obj(
        suite=S,
        policy=S,
        evaluator_sanity_passed={"type": "boolean"},
        sources=arr(SOURCE_SCHEMA),
        cases=arr(CASE_SCHEMA),
    ),
    "weakness_report.json": obj(
        suite=S,
        findings=arr(FINDING_SCHEMA),
    ),
}

POSITIVE: dict[str, Any] = {"type": "number", "exclusiveMinimum": 0}
SHARE: dict[str, Any] = {"type": "number", "minimum": 0, "maximum": 1}
ACTION_SCHEMA: dict[str, Any] = {
    "oneOf": [
        obj(kind=enum("collect"), tag=S, independent_cases={"type": "integer", "minimum": 1}),
        obj(
            kind=enum("mix"),
            supervised_token_shares={
                "type": "object",
                "minProperties": 1,
                "additionalProperties": SHARE,
            },
        ),
        obj(
            kind=enum("lr"),
            peak_lr=POSITIVE,
            start_from=S,
            resume=enum("weights_only", "full_state"),
        ),
        obj(kind=enum("template"), template_ref=S),
    ]
}

BLUE_TO_RED: dict[str, dict[str, Any]] = {
    "regression_delta.json": obj(
        suite=S,
        candidate=S,
        evidence=S,
        vs_base=COMPARISON_SCHEMA,
        vs_champion=COMPARISON_SCHEMA,
        decision=enum("promote", "reject", "inconclusive"),
    ),
    "next_round_proposal.json": obj(
        suite=S,
        parent=S,
        cause=S,
        change=nullable(ACTION_SCHEMA),
        verify=S,
    ),
}

ALL_SCHEMAS: dict[str, dict[str, Any]] = {**RED_TO_BLUE, **BLUE_TO_RED}

# ---------------------------------------------------------------------------
# 2. Pure-stdlib Schema & Cross-Field Validation
# ---------------------------------------------------------------------------


def validate_schema(data: Any, schema: dict[str, Any], path: str = "$") -> list[str]:
    errs: list[str] = []
    if "anyOf" in schema:
        if any(not validate_schema(data, sub, path) for sub in schema["anyOf"]):
            return []
        return [f"{path}: failed anyOf"]
    if "oneOf" in schema:
        matches = sum(1 for sub in schema["oneOf"] if not validate_schema(data, sub, path))
        if matches != 1:
            return [f"{path}: expected exactly 1 oneOf match, got {matches}"]
        return []
    if "enum" in schema:
        if data not in schema["enum"]:
            return [f"{path}: {data!r} not in {schema['enum']!r}"]
        return []

    t = schema.get("type")
    if t == "null":
        return [] if data is None else [f"{path}: expected null"]
    if t == "boolean":
        return [] if isinstance(data, bool) else [f"{path}: expected boolean, got {type(data).__name__}"]
    if t == "string":
        if not isinstance(data, str):
            return [f"{path}: expected string, got {type(data).__name__}"]
        if "minLength" in schema and len(data) < schema["minLength"]:
            errs.append(f"{path}: string length < {schema['minLength']}")
        if "pattern" in schema and not re.match(schema["pattern"], data):
            errs.append(f"{path}: string {data!r} fails pattern {schema['pattern']}")
        return errs
    if t == "integer":
        if isinstance(data, bool) or not isinstance(data, int):
            return [f"{path}: expected integer, got {type(data).__name__}"]
        if "minimum" in schema and data < schema["minimum"]:
            errs.append(f"{path}: {data} < minimum {schema['minimum']}")
        return errs
    if t == "number":
        if isinstance(data, bool) or not isinstance(data, (int, float)) or not math.isfinite(data):
            return [f"{path}: expected finite number, got {data!r}"]
        if "minimum" in schema and data < schema["minimum"]:
            errs.append(f"{path}: {data} < minimum {schema['minimum']}")
        if "maximum" in schema and data > schema["maximum"]:
            errs.append(f"{path}: {data} > maximum {schema['maximum']}")
        if "exclusiveMinimum" in schema and data <= schema["exclusiveMinimum"]:
            errs.append(f"{path}: {data} <= exclusiveMinimum {schema['exclusiveMinimum']}")
        return errs
    if t == "array":
        if not isinstance(data, list):
            return [f"{path}: expected array, got {type(data).__name__}"]
        item_schema = schema["items"]
        for i, item in enumerate(data):
            errs.extend(validate_schema(item, item_schema, f"{path}[{i}]"))
        return errs
    if t == "object":
        if not isinstance(data, dict):
            return [f"{path}: expected object, got {type(data).__name__}"]
        props = schema.get("properties", {})
        for req in schema.get("required", []):
            if req not in data:
                errs.append(f"{path}: missing required key {req!r}")
        if "minProperties" in schema and len(data) < schema["minProperties"]:
            errs.append(f"{path}: object has fewer than {schema['minProperties']} properties")
        addl = schema.get("additionalProperties", True)
        for k, v in data.items():
            if k in props:
                errs.extend(validate_schema(v, props[k], f"{path}.{k}"))
            elif addl is False:
                errs.append(f"{path}: unexpected key {k!r}")
            elif isinstance(addl, dict):
                errs.extend(validate_schema(v, addl, f"{path}.{k}"))
        return errs
    return errs


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def dump_canonical_json(data: Any) -> str:
    return json.dumps(data, ensure_ascii=False, indent=2, sort_keys=False) + "\n"


def write_json_idempotent(path: Path, data: Any) -> None:
    """Write JSON atomically & idempotently; refuse silent overwrite if content changed."""
    text = dump_canonical_json(data)
    if path.exists():
        old = path.read_text(encoding="utf-8")
        if old == text:
            return
        raise RuntimeError(
            f"Refusing to overwrite {path} with different content (use a new round directory)."
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f".{path.name}.{os.getpid()}.tmp"
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


# ---------------------------------------------------------------------------
# 3. Shared Zero-Leakage Canonicalizer & Fingerprinter (Red & Blue share this)
# ---------------------------------------------------------------------------

_WRAPPER_PATTERNS = [
    re.compile(r"<system-reminder>.*?</system-reminder>", re.DOTALL | re.IGNORECASE),
    re.compile(r"x-anthropic-billing-header[^\n]*", re.IGNORECASE),
]


def _normalize_text(text: str) -> str:
    s = text if text.isascii() else unicodedata.normalize("NFC", text)
    if "\r" in s:
        s = s.replace("\r\n", "\n").replace("\r", "\n")
    if "<system-reminder>" in s.lower() or "x-anthropic-billing-header" in s.lower():
        for pat in _WRAPPER_PATTERNS:
            s = pat.sub("", s)
    lines = [" ".join(ln.split()) for ln in s.split("\n")]
    return "\n".join(ln for ln in lines if ln).strip()


def _extract_content_parts(content: Any) -> tuple[str, list[str]]:
    if isinstance(content, str):
        return _normalize_text(content), []
    if isinstance(content, list):
        texts: list[str] = []
        media_hashes: list[str] = []
        for part in content:
            if isinstance(part, str):
                texts.append(_normalize_text(part))
            elif isinstance(part, dict):
                ptype = part.get("type")
                if ptype == "text" or "text" in part:
                    texts.append(_normalize_text(str(part.get("text") or "")))
                elif ptype in ("image", "image_url") or "image_url" in part or "image" in part:
                    raw_img = part.get("image_url") or part.get("image") or ""
                    if isinstance(raw_img, dict):
                        raw_img = raw_img.get("url") or json.dumps(raw_img, sort_keys=True)
                    media_hashes.append(sha256_text(f"media:{raw_img}"))
        return "\n".join(t for t in texts if t), media_hashes
    return _normalize_text(json.dumps(content, ensure_ascii=False, sort_keys=True)), []


def canonical_task_keys(
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]] | None = None,
) -> list[str]:
    """Compute canonical SHA-256 fingerprints immune to system-wrapper & budget changes.

    Returns deduplicated ordered list of 64-hex digests:
      - full non-system conversation sequence digest (preserves message order, code, tool args)
      - individual distinctive user task segment digests (>= 12 chars after normalization)
      - media content digests (if present)
    Note: top-level `system` role messages and `max_tokens`/sampling params are intentionally
    excluded from the user/task keys so wrapping the same task in a new system prompt or
    changing `max_tokens` STILL hits the forbidden-training index.
    """
    seq_records: list[dict[str, Any]] = []
    segment_keys: list[str] = []
    media_keys: list[str] = []

    for msg in messages:
        role = str(msg.get("role") or "").strip().lower()
        if role == "system":
            continue
        norm_text, m_hashes = _extract_content_parts(msg.get("content", ""))
        media_keys.extend(m_hashes)
        rec: dict[str, Any] = {"role": role, "text": norm_text}
        if msg.get("tool_calls"):
            tcs = []
            for tc in msg["tool_calls"]:
                fn = tc.get("function") or {}
                tcs.append({"name": fn.get("name", ""), "arguments": str(fn.get("arguments", ""))})
            rec["tool_calls"] = tcs
        if m_hashes:
            rec["media"] = m_hashes
        seq_records.append(rec)
        if role == "user" and len(norm_text) >= 12 and not norm_text.startswith("<tool_response>"):
            segment_keys.append(sha256_text(f"user_seg_v1:{norm_text}"))

    full_payload = json.dumps(seq_records, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    keys = [sha256_text(f"task_seq_v1:{full_payload}")]
    if tools:
        tool_names = sorted(
            str((t.get("function") or t).get("name") or "") for t in tools if isinstance(t, dict)
        )
        keys.append(
            sha256_text(f"task_seq_tools_v1:{full_payload}|{','.join(tool_names)}")
        )
    for k in segment_keys + media_keys:
        if k not in keys:
            keys.append(k)
    return keys


# ---------------------------------------------------------------------------
# 4. Exact One-Sided Sign Test, Evaluator Sanity Check & Cross-File Validation
# ---------------------------------------------------------------------------


def item_passed_dim(item: dict[str, Any], dim: str) -> bool:
    """Shared deterministic dim predicate (used by both evaluator sanity check & Blue replay)."""
    if dim == "e3_task_pass":
        if "fixed_ok" in item:
            return bool(item["fixed_ok"]) and not bool(item.get("polluted"))
        return bool(item.get("ok")) and not bool(item.get("polluted"))
    if not item.get("ok"):
        return False
    if dim == "finished_without_length_cut":
        return item.get("finish_reason") != "length"
    if dim == "nonempty_or_tool_call":
        return (int(item.get("content_chars") or 0) > 0) or (int(item.get("tool_calls_count") or 0) > 0)
    if dim == "zero_no_content_leak":
        return not bool(item.get("has_no_content_leak"))
    if dim in item and isinstance(item[dim], bool):
        return bool(item[dim])
    raise ValueError(f"unsupported metric dim {dim!r}")


def run_evaluator_sanity_check() -> bool:
    """Anti-evaluator-bug gate (2026 H2): golden good MUST pass; known bad/0-byte/leaked/polluted MUST fail."""
    golden = {
        "ok": True,
        "fixed_ok": True,
        "polluted": False,
        "finish_reason": "stop",
        "content_chars": 42,
        "tool_calls_count": 0,
        "has_no_content_leak": False,
    }
    bad_cut = {
        "ok": True,
        "fixed_ok": False,
        "polluted": False,
        "finish_reason": "length",
        "content_chars": 0,
        "tool_calls_count": 0,
        "has_no_content_leak": False,
    }
    bad_leak = {
        "ok": True,
        "fixed_ok": True,
        "polluted": True,
        "finish_reason": "stop",
        "content_chars": 12,
        "tool_calls_count": 0,
        "has_no_content_leak": True,
    }
    bad_err = {
        "ok": False,
        "fixed_ok": False,
        "polluted": False,
        "finish_reason": "stop",
        "content_chars": 42,
        "tool_calls_count": 0,
        "has_no_content_leak": False,
    }
    for dim in ("finished_without_length_cut", "nonempty_or_tool_call", "zero_no_content_leak", "e3_task_pass"):
        if not item_passed_dim(golden, dim):
            return False
        if item_passed_dim(bad_err, dim):
            return False
    if item_passed_dim(bad_cut, "finished_without_length_cut"):
        return False
    if item_passed_dim(bad_cut, "nonempty_or_tool_call"):
        return False
    if item_passed_dim(bad_cut, "e3_task_pass"):
        return False
    if item_passed_dim(bad_leak, "zero_no_content_leak"):
        return False
    if item_passed_dim(bad_leak, "e3_task_pass"):
        return False
    return True


def exact_sign_test_p(wins: int, losses: int) -> float | None:
    """One-sided exact binomial sign test P(X >= wins | n = wins + losses, p = 0.5)."""
    n = wins + losses
    if n == 0:
        return None
    tail = sum(math.comb(n, k) for k in range(wins, n + 1))
    return tail / (2**n)


def validate_round_dir(round_dir: Path) -> list[str]:
    errs: list[str] = []
    docs: dict[str, Any] = {}
    for fname, schema in ALL_SCHEMAS.items():
        p = round_dir / fname
        if not p.exists():
            errs.append(f"missing required contract file: {fname}")
            continue
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            errs.append(f"{fname}: invalid JSON: {exc}")
            continue
        docs[fname] = data
        errs.extend(validate_schema(data, schema, fname))

    if len(docs) != len(ALL_SCHEMAS) or errs:
        return errs

    manifest = docs["suite_manifest.json"]
    weakness = docs["weakness_report.json"]
    delta = docs["regression_delta.json"]
    proposal = docs["next_round_proposal.json"]

    suite = manifest["suite"]
    for fname, doc in docs.items():
        if doc["suite"] != suite:
            errs.append(f"{fname}: suite {doc['suite']!r} != manifest suite {suite!r}")

    # Unique case IDs & non-empty keys on active cases; evaluator sanity gate
    if not manifest["evaluator_sanity_passed"]:
        errs.append("suite_manifest.json: evaluator_sanity_passed must be true")
    seen_ids: set[str] = set()
    active_count = 0
    for c in manifest["cases"]:
        cid = c["id"]
        if cid in seen_ids:
            errs.append(f"suite_manifest.json: duplicate case id {cid!r}")
        seen_ids.add(cid)
        if c["tier"] != "retired":
            active_count += 1
            if not c["keys"]:
                errs.append(f"suite_manifest.json: active case {cid!r} has empty keys")

    # Findings invariants + repair_owner gating
    for i, f in enumerate(weakness["findings"]):
        if f["n"] > f["eligible"]:
            errs.append(f"weakness_report.json.findings[{i}]: n ({f['n']}) > eligible ({f['eligible']})")

    # Metrics & promotion invariants
    for side in ("vs_base", "vs_champion"):
        comp = delta[side]
        for i, m in enumerate(comp["metrics"]):
            if m["wins"] + m["losses"] > m["paired"]:
                errs.append(f"regression_delta.json.{side}.metrics[{i}]: wins+losses > paired")
            if m["paired"] == 0:
                if m["delta_pp"] is not None:
                    errs.append(f"regression_delta.json.{side}.metrics[{i}]: paired==0 requires delta_pp=null")
            else:
                expected = round(100.0 * (m["wins"] - m["losses"]) / m["paired"], 4)
                if m["delta_pp"] is None or abs(m["delta_pp"] - expected) > 1e-3:
                    errs.append(
                        f"regression_delta.json.{side}.metrics[{i}]: delta_pp {m['delta_pp']} != {expected}"
                    )
            if comp["verdict"] == "pass" and m["paired"] == 0:
                errs.append(
                    f"regression_delta.json.{side}.metrics[{i}]: pass with paired==0"
                )

    if delta["decision"] == "promote":
        if delta["vs_base"]["verdict"] != "pass" or delta["vs_champion"]["verdict"] != "pass":
            errs.append("regression_delta.json: decision='promote' requires vs_base and vs_champion == 'pass'")

    # Proposal mix sum & parent match
    if proposal["parent"] != delta["candidate"]:
        errs.append(
            f"next_round_proposal.json: parent {proposal['parent']!r} != candidate {delta['candidate']!r}"
        )
    change = proposal["change"]
    if isinstance(change, dict) and change.get("kind") == "mix":
        total_share = sum(change["supervised_token_shares"].values())
        if abs(total_share - 1.0) > 1e-6:
            errs.append(f"next_round_proposal.json: mix shares sum to {total_share}, expected 1.0")

    return errs


# ---------------------------------------------------------------------------
# 5. Offline Smoke Suite (Positive + Negative Invariant Tests)
# ---------------------------------------------------------------------------


def run_smoke_round(
    round_dir: Path,
    *,
    base_probe_path: Path | None = None,
    cand_probe_path: Path | None = None,
    result_json_path: Path | None = None,
) -> None:
    import blue  # local module in rsi/
    import red  # local module in rsi/

    errs = validate_round_dir(round_dir)
    if errs:
        raise AssertionError("Schema/contract validation failed:\n" + "\n".join(errs))

    manifest = json.loads((round_dir / "suite_manifest.json").read_text(encoding="utf-8"))
    weakness = json.loads((round_dir / "weakness_report.json").read_text(encoding="utf-8"))
    delta = json.loads((round_dir / "regression_delta.json").read_text(encoding="utf-8"))
    proposal = json.loads((round_dir / "next_round_proposal.json").read_text(encoding="utf-8"))

    assert manifest["cases"], "suite_manifest must contain at least one case"
    assert proposal["parent"] == delta["candidate"]

    # Negative test 1-3 (optional probe files if supplied)
    if base_probe_path and cand_probe_path and base_probe_path.is_file() and cand_probe_path.is_file():
        base_data = json.loads(base_probe_path.read_text(encoding="utf-8"))
        cand_data = json.loads(cand_probe_path.read_text(encoding="utf-8"))
        shuffled_cand = copy.deepcopy(cand_data)
        shuffled_cand["items"] = list(reversed(shuffled_cand["items"]))
        cmp_orig = blue.compare_paired_arms(manifest, base_data, cand_data, effective_config_verified=False)
        cmp_shuf = blue.compare_paired_arms(manifest, base_data, shuffled_cand, effective_config_verified=False)
        assert cmp_orig["metrics"] == cmp_shuf["metrics"], "shuffled items changed paired metrics!"

        if len(cand_data.get("items") or []) >= 2:
            dup_cand = copy.deepcopy(cand_data)
            dup_cand["items"][1]["id"] = dup_cand["items"][0]["id"]
            try:
                blue.compare_paired_arms(manifest, base_data, dup_cand, effective_config_verified=False)
                raise AssertionError("duplicate ID did not raise ValueError!")
            except ValueError:
                pass

            dropped_cand = copy.deepcopy(cand_data)
            dropped_cand["items"].pop()
            cmp_drop = blue.compare_paired_arms(manifest, base_data, dropped_cand, effective_config_verified=True)
            assert cmp_drop["verdict"] == "inconclusive"
            assert any("missing_cases" in r for r in cmp_drop["reasons"]), "dropped item not flagged!"

    # Negative test 4: Wrapped original prompt MUST hit Zero-Leakage scanner
    leak_note = "no external return dataset supplied; skipped live wrap test"
    if result_json_path and result_json_path.is_file():
        res_json = json.loads(result_json_path.read_text(encoding="utf-8"))
        ds_file = Path(res_json["datasets"][0]["file"])
        if ds_file.exists():
            first_row = json.loads(ds_file.read_text(encoding="utf-8").splitlines()[0])
            req = first_row["data"] if isinstance(first_row["data"], dict) else json.loads(first_row["data"])
            wrapped_messages = [
                {"role": "system", "content": "You are a brand new wrapper prompt.\nx-anthropic-billing-header: foo=bar"},
                *req["messages"],
            ]
            hits = red.scan_messages_for_leaks(
                forbidden_index=red.build_forbidden_index([manifest]),
                row_id="synthetic-train-row-001",
                messages=wrapped_messages,
                tools=req.get("tools"),
            )
            assert hits, "Zero-Leakage scanner failed to catch wrapped benchmark prompt!"
            leak_note = f"wrapped prompt hit {len(hits)} key(s)"

    # Negative test 5: Idempotent write refuses mutated content
    try:
        mutated = copy.deepcopy(manifest)
        mutated["policy"] = "tampered-policy"
        write_json_idempotent(round_dir / "suite_manifest.json", mutated)
        raise AssertionError("mutated overwrite was not refused!")
    except RuntimeError:
        pass

    # Positive check 6: Evaluator sanity & append-only rsi_ledger.jsonl memory
    assert run_evaluator_sanity_check(), "evaluator sanity check failed!"
    ledger_path = round_dir.parent.parent / "rsi_ledger.jsonl"
    assert ledger_path.exists(), f"missing experiment memory ledger: {ledger_path}"
    ledger_rows = [json.loads(ln) for ln in ledger_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert any(
        r.get("suite") == manifest["suite"] and r.get("parent") == delta["candidate"]
        for r in ledger_rows
    ), "ledger missing round entry!"

    print(
        f"SMOKE_OK round={round_dir} cases={len(manifest['cases'])} decision={delta['decision']} "
        f"leak_guard=PASS({leak_note}) no_overwrite=PASS eval_sanity=PASS ledger_entries={len(ledger_rows)}"
    )


def main() -> int:
    ap = argparse.ArgumentParser(description="Validate RSI contracts or run offline smoke tests.")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_val = sub.add_parser("validate", help="Validate all 4 contract files in a round directory.")
    p_val.add_argument("--round", type=Path, required=True)

    p_smk = sub.add_parser("smoke", help="Run positive & negative smoke assertions.")
    p_smk.add_argument("--round", type=Path, required=True)
    p_smk.add_argument("--base-probe", type=Path, default=None)
    p_smk.add_argument("--cand-probe", type=Path, default=None)
    p_smk.add_argument("--result-json", type=Path, default=None)

    p_sch = sub.add_parser("dump-schemas", help="Print the 2-group JSON schemas.")
    p_sch.set_defaults(dump=True)

    args = ap.parse_args()
    if args.cmd == "validate":
        errs = validate_round_dir(args.round)
        if errs:
            for e in errs:
                print(f"[ERROR] {e}", file=sys.stderr)
            return 1
        print(f"VALIDATE_OK round={args.round}")
        return 0
    if args.cmd == "smoke":
        run_smoke_round(
            args.round,
            base_probe_path=args.base_probe,
            cand_probe_path=args.cand_probe,
            result_json_path=args.result_json,
        )
        return 0
    if args.cmd == "dump-schemas":
        print(json.dumps({"red_to_blue": RED_TO_BLUE, "blue_to_red": BLUE_TO_RED}, indent=2))
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
