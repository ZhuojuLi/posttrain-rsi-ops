#!/usr/bin/env python3
"""Automated Post-Train Paired Scorer, Multi-Modal Blind Judge & Verdict Engine (RSI v1.1).

Ingests `eval_report.json` (from `rsi/eval_runner.py` or compatible 5-suite bundles) and
performs three-layer automated comparison across Base, Champion (optional), and Candidate(s):
  Layer 1 (0-token): Case-by-case paired deterministic scoring across Protocol, VL, Three.js,
           Blender, and MF20 + exact one-sided binomial sign-test p-value + serving-contract
           environment parity audit + base-preservation guardrail matrix.
  Layer 2 (Concurrent Blind Judge): Anonymized 50/50 position-debiased pairwise judging over
           real 3D multi-view PNGs + raw observed runtime facts + divergent MF20 tool/text
           cases, with `--dispute-votes 3` majority revote and deterministic-vs-judge conflict
           reconciliation. Default provider: `kimi` (`kimi-k3.1-pro`, 3D pool, vision + prompt
           cache, `--workers 8`); explicit `--provider deepseek` supported with zero silent swap.
  Layer 3 (Dual-Baseline Verdict & Artifacts): Computes `vs_base` and `vs_champion` verdicts
           (`promote_ready` / `reject` / `inconclusive` — NEVER auto-mutates champions.json or
           auto-submits!) and emits:
             - COMPARISON.md (structured Chinese executive report)
             - paired_metrics.json (full per-case & per-pair machine-readable metrics)
             - showcase/index.html (side-by-side visual comparison page with local assets)
             - eval_compare_receipt.json (immutable canonical RSI v1.1 receipt)

CLI Contract (matches rsi/registry.py, rsi/data_qa_harness.py, rsi/eval_runner.py):
  - Supports `--request <req.json> --output <eval_compare_receipt.json>` OR direct flags.
  - Refuses symlinks on output/work paths; refuses overwriting a differing receipt.
  - Stdout emits ONE machine-readable canonical JSON receipt.
  - Exit codes: 0=promote_ready, 2=reject/invalid, 3=incomplete, 4=inconclusive/review, 5=timeout.

Zero third-party dependencies (Python 3.10+ stdlib only).
"""
from __future__ import annotations

import argparse
import base64
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import hashlib
import html
import io
import json
import math
import os
from pathlib import Path
import re
import shutil
import sys
import tempfile
import time
from typing import Any
import urllib.request

try:
    from PIL import Image, ImageDraw
except Exception:  # pragma: no cover - optional stdlib fallback
    Image = None  # type: ignore[assignment]
    ImageDraw = None  # type: ignore[assignment]

REPO_ROOT = Path(__file__).resolve().parents[1]
RSI_DIR = Path(__file__).resolve().parent
if str(RSI_DIR) not in sys.path:
    sys.path.insert(0, str(RSI_DIR))

from contract import dump_canonical_json, sha256_file  # noqa: E402
from data_qa_tools import format_preview, reject_symlink_chain, sanitize_obj_for_receipt  # noqa: E402

JUDGE_PROVIDERS: dict[str, dict[str, Any]] = {
    "kimi": {
        "env_file": Path(os.environ.get("RSI_KIMI_ENV_FILE", str(REPO_ROOT / ".env"))),
        "key_vars": ("RSI_JUDGE_API_KEY", "LLM_API_KEY", "OPENAI_API_KEY"),
        "url_vars": ("RSI_JUDGE_BASE_URL", "LLM_BASE_URL", "OPENAI_BASE_URL"),
        "default_url": os.environ.get("LLM_BASE_URL", "http://127.0.0.1:8000/v1"),
        "default_model": os.environ.get("RSI_KIMI_MODEL", "kimi-k3.1-pro"),
        "model_prefix": "kimi",
        "reasoning_effort": "medium",
        "mf20_reasoning_effort": "low",
        "fallback_reasoning_effort": "low",
    },
    "deepseek": {
        "env_file": Path(os.environ.get("RSI_DEEPSEEK_ENV_FILE", str(REPO_ROOT / ".env"))),
        "key_vars": ("RSI_JUDGE_API_KEY", "LLM_API_KEY", "OPENAI_API_KEY"),
        "url_vars": ("RSI_JUDGE_BASE_URL", "LLM_BASE_URL", "OPENAI_BASE_URL"),
        "default_url": os.environ.get("LLM_BASE_URL", "http://127.0.0.1:8000/v1"),
        "default_model": os.environ.get("RSI_DEEPSEEK_MODEL", "deepseek-v4.1-flash-1017"),
        "model_prefix": "deepseek",
        "reasoning_effort": None,
        "mf20_reasoning_effort": None,
        "fallback_reasoning_effort": None,
    },
}
_VALID_WINNERS = {"A", "B", "tie"}
_VALID_OWNERS = {"model_posttrain", "harness_template", "evaluator_bug", "none"}
_VALID_TARGETS = {"A", "B", "both", "none"}


def _write_immutable_receipt(path: Path, receipt: dict[str, Any]) -> None:
    reject_symlink_chain(path)
    text = dump_canonical_json(sanitize_obj_for_receipt(receipt))
    if path.exists():
        if path.read_text(encoding="utf-8") == text:
            return
        raise RuntimeError(f"Refusing to overwrite a different receipt: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f".{path.name}.{os.getpid()}.tmp"
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def _atomic_write_text(path: Path, text: str) -> None:
    reject_symlink_chain(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f".{path.name}.{os.getpid()}.tmp"
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def _parse_env_file_secret_safe(path: Path) -> dict[str, str]:
    if not path.is_file():
        raise FileNotFoundError(f"Provider env file not found: {path}")
    vals: dict[str, str] = {}
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        m = re.match(r"^(?:export\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(.+)$", line)
        if not m:
            continue
        k, v = m.group(1), m.group(2).strip()
        if len(v) >= 2 and v[0] == v[-1] and v[0] in ("'", '"'):
            v = v[1:-1]
        vals[k] = v
    return vals


def _resolve_provider_creds(provider: str, model_override: str) -> tuple[str, str, str, str]:
    if provider not in JUDGE_PROVIDERS:
        raise ValueError(f"Unsupported provider {provider!r}; expected {sorted(JUDGE_PROVIDERS)}")
    pcfg = JUDGE_PROVIDERS[provider]
    file_env = _parse_env_file_secret_safe(pcfg["env_file"]) if Path(pcfg["env_file"]).is_file() else {}
    env = {**file_env, **os.environ}
    api_key = ""
    for kv in pcfg["key_vars"]:
        if env.get(kv, "").strip():
            api_key = env[kv].strip()
            break
    if not api_key or api_key == "REPLACE_AT_RUNTIME":
        raise ValueError(
            f"Missing live API key for provider {provider!r} (set env {pcfg['key_vars']} or provide {pcfg['env_file']})"
        )
    base_url = pcfg["default_url"]
    for uv in pcfg["url_vars"]:
        if env.get(uv, "").strip():
            base_url = env[uv].strip()
            break
    base_url = base_url.rstrip("/")
    if not base_url.endswith("/v1"):
        base_url += "/v1"
    model = (model_override or pcfg["default_model"]).strip()
    pfx = pcfg["model_prefix"]
    if not model.lower().startswith(pfx):
        raise ValueError(
            f"Provider/model mismatch (no silent pool swap): provider={provider!r} requires {pfx!r}*, got {model!r}"
        )
    return base_url, api_key, model, pfx


def _extract_json_object(text: str) -> dict[str, Any]:
    s = text.strip()
    if s.startswith("```"):
        s = re.sub(r"^```[A-Za-z0-9_-]*\s*", "", s)
        s = re.sub(r"\s*```$", "", s)
    try:
        obj = json.loads(s)
        if isinstance(obj, dict):
            return obj
    except json.JSONDecodeError:
        pass
    start = s.find("{")
    end = s.rfind("}")
    if start != -1 and end > start:
        obj = json.loads(s[start : end + 1])
        if isinstance(obj, dict):
            return obj
    raise ValueError("judge response did not contain a valid JSON object")


def _call_judge_chat_json(
    base_url: str,
    api_key: str,
    model: str,
    messages: list[dict[str, Any]],
    *,
    max_tokens: int = 4096,
    timeout_s: int = 120,
    reasoning_effort: str | None = None,
    fallback_reasoning_effort: str | None = None,
) -> tuple[dict[str, Any] | None, dict[str, Any], str | None]:
    """Call OpenAI-compatible /chat/completions with multimodal image_url support."""
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    t0 = time.monotonic()
    last_err: str | None = None
    last_meta: dict[str, Any] = {"response_model": None, "elapsed_s": 0.0, "usage": {}}
    for attempt in range(2):
        cur_effort = reasoning_effort if attempt == 0 else (fallback_reasoning_effort or reasoning_effort)
        payload: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "temperature": 0.0,
            "max_tokens": max_tokens,
            "stream": False,
        }
        if cur_effort:
            payload["reasoning_effort"] = cur_effort
        req = urllib.request.Request(
            f"{base_url}/chat/completions",
            data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
        )
        try:
            with opener.open(req, timeout=timeout_s) as resp:
                data = json.loads(resp.read().decode("utf-8"))
        except Exception as exc:
            last_err = f"{type(exc).__name__}: {exc}"
            if attempt == 0:
                time.sleep(1.5)
            continue

        dt = round(time.monotonic() - t0, 2)
        u = data.get("usage") if isinstance(data.get("usage"), dict) else {}
        p_det = u.get("prompt_tokens_details") if isinstance(u.get("prompt_tokens_details"), dict) else {}
        usage_norm = {
            "prompt_tokens": int(u.get("prompt_tokens") or 0),
            "completion_tokens": int(u.get("completion_tokens") or 0),
            "cached_tokens": int(p_det.get("cached_tokens") or u.get("cache_read_input_tokens") or 0),
            "image_tokens": int(p_det.get("image_tokens") or 0),
            "total_tokens": int(u.get("total_tokens") or 0),
        }
        last_meta = {
            "response_model": data.get("model"),
            "elapsed_s": dt,
            "usage": usage_norm,
        }
        ch0 = (data.get("choices") or [{}])[0]
        finish_reason = ch0.get("finish_reason")
        msg = ch0.get("message") or {}
        content = str(msg.get("content") or "")
        try:
            parsed = _extract_json_object(content)
            return parsed, last_meta, None
        except Exception as exc:
            last_err = f"json_parse_error (finish={finish_reason}): {exc}"
            if attempt == 0:
                time.sleep(1.0)
    last_meta["elapsed_s"] = round(time.monotonic() - t0, 2)
    return None, last_meta, last_err or "request_failed"


def exact_sign_test_one_sided_p(wins: int, losses: int) -> float | None:
    """Exact one-sided binomial test P(X >= wins | n=wins+losses, p=0.5)."""
    n = wins + losses
    if n <= 0:
        return None
    prob = sum(math.comb(n, k) for k in range(wins, n + 1)) / (2 ** n)
    return round(prob, 4)


def _percentile(vals: list[int], p: float) -> int:
    if not vals:
        return 0
    s = sorted(vals)
    idx = min(len(s) - 1, max(0, int(round((len(s) - 1) * p))))
    return int(s[idx])


def _load_mf20_items(arm_doc: dict[str, Any]) -> dict[str, dict[str, Any]]:
    mf = arm_doc.get("suite_e_mf20") or {}
    out_p = mf.get("out_json")
    if not out_p:
        return {}
    p = Path(out_p)
    if not p.is_file():
        return {}
    try:
        doc = json.loads(p.read_text(encoding="utf-8"))
        items = doc.get("items") or []
        return {str(it["id"]): it for it in items if isinstance(it, dict) and it.get("id")}
    except Exception:
        return {}


def _check_environment_parity(ref_arm: dict[str, Any], cand_arm: dict[str, Any]) -> dict[str, Any]:
    ref_cfg = ref_arm.get("effective_serving_config")
    cand_cfg = cand_arm.get("effective_serving_config")
    if not isinstance(ref_cfg, dict) or not isinstance(cand_cfg, dict):
        return {
            "status": "unverified_legacy",
            "parity_verified": False,
            "env_confounded": False,
            "mismatches": ["missing effective_serving_config on one or both arms"],
        }
    mismatches: list[str] = []
    for k in ("gpu_model", "vllm_image", "tp_size", "chat_template_sha256", "seed", "reasoning_parser", "tool_call_parser"):
        if ref_cfg.get(k) != cand_cfg.get(k):
            mismatches.append(f"{k}: ref={ref_cfg.get(k)!r} vs cand={cand_cfg.get(k)!r}")
    return {
        "status": "confounded" if mismatches else "parity_ok",
        "parity_verified": len(mismatches) == 0,
        "env_confounded": len(mismatches) > 0,
        "mismatches": mismatches,
        "ref_contract_sha": ref_cfg.get("serving_contract_sha256"),
        "cand_contract_sha": cand_cfg.get("serving_contract_sha256"),
    }


def _collect_3d_case_images(item: dict[str, Any], kind: str) -> list[tuple[str, Path]]:
    """Collect hero/render image plus all multi-angle, animation, and UI interaction views."""
    primary_key = "hero_png" if kind == "threejs" else "render_png"
    out: list[tuple[str, Path]] = []
    seen: set[Path] = set()

    def _add(label: str, path: Path) -> None:
        if path.is_file():
            rp = path.resolve()
            if rp not in seen:
                seen.add(rp)
                out.append((label, path))

    raw_p = item.get(primary_key)
    if raw_p:
        p = Path(str(raw_p))
        _add("hero" if kind == "threejs" else "render_hero", p)
        parent = p.parent
        # Prefer explicit extra_views recorded by eval_5suite_bundle / verify_xhs_output
        ev = item.get("extra_views")
        if isinstance(ev, dict):
            for k, v in ev.items():
                if v:
                    _add(str(k), Path(str(v)))
        if kind == "threejs":
            has_split_orbit = (parent / "orbit_left.png").is_file() or (parent / "orbit_right.png").is_file()
            candidates = (
                ("orbit_left", "orbit_left.png"),
                ("orbit_right", "orbit_right.png"),
                ("orbit_top", "orbit_top.png"),
                ("anim", "anim.png"),
                ("interact_0", "interact_0.png"),
                ("poster", "poster.jpg"),
                ("closeups", "closeups.jpg"),
                ("interaction_sheet", "interaction_sheet.jpg"),
            )
            if not has_split_orbit:
                candidates = (("orbit", "orbit.png"),) + candidates
            for lbl, fname in candidates:
                _add(lbl, parent / fname)
        else:
            for lbl, fname in (
                ("view_side", "view_side.png"),
                ("view_back", "view_back.png"),
                ("view_top", "view_top.png"),
                ("views_grid", "views_grid.png"),
                ("views", "views.png"),
                ("hero", "hero.png"),
            ):
                _add(lbl, parent / fname)
    return out


def _image_to_data_url(path: Path) -> str:
    ext = path.suffix.lower()
    mime = "image/jpeg" if ext in (".jpg", ".jpeg") else ("image/webp" if ext == ".webp" else "image/png")
    b64 = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:{mime};base64,{b64}"


def _png_to_data_url(path: Path) -> str:
    return _image_to_data_url(path)


def _build_multiview_sheet_bytes(imgs: list[tuple[str, Path]], title_prefix: str = "") -> bytes | None:
    """Build a crisp 2x2 labeled Multi-Angle + Local Close-Up contact sheet (3DCodeFactory / XHS aligned).

    Fills panels with all available extra angles (`orbit_left`, `orbit_right`, `orbit_top`, `anim`,
    `interact_0`, `view_side`, `view_back`, `view_top`), then automatically pads remaining slots
    with high-res local detail close-up crops from the hero render so the VLM reviewer inspects
    both multi-angle 3D completeness AND fine material/geometry craft in a single compact image.
    """
    if Image is None or ImageDraw is None or not imgs:
        return None
    hero_lbl, hero_p = imgs[0]
    try:
        with Image.open(hero_p) as im_hero_raw:
            im_hero = im_hero_raw.convert("RGB")
            w, h = im_hero.size
            # Skip tiny synthetic test fixtures (e.g. 1x1 PNG in offline unit tests)
            if w < 64 or h < 64:
                return None

            panels: list[tuple[str, Any]] = []
            # Priority-ordered extra views (max 4 panels)
            for lbl, ep in imgs[1:]:
                if len(panels) >= 4:
                    break
                try:
                    with Image.open(ep) as eim:
                        panels.append((lbl, eim.convert("RGB").copy()))
                except Exception:
                    continue

            # Pad remaining slots with complementary high-res close-up crops of Hero
            closeup_specs = [
                ("Center Close-Up", (int(w * 0.22), int(h * 0.16), int(w * 0.78), int(h * 0.84))),
                ("Upper Detail Crop", (int(w * 0.15), int(h * 0.06), int(w * 0.85), int(h * 0.62))),
                ("Lower / Ground Contact", (int(w * 0.18), int(h * 0.38), int(w * 0.82), int(h * 0.96))),
                ("Hero Overview", (0, 0, w, h)),
            ]
            for clbl, box in closeup_specs:
                if len(panels) >= 4:
                    break
                if box[2] > box[0] + 16 and box[3] > box[1] + 16:
                    panels.append((clbl, im_hero.crop(box)))

            if not panels:
                return None

            tw, th, bar = 600, 400, 26
            cols, rows = 2, 2
            sheet = Image.new("RGB", (cols * tw, rows * (th + bar)), (16, 20, 28))
            draw = ImageDraw.Draw(sheet)
            for idx, (plbl, pim) in enumerate(panels[:4]):
                cx = (idx % cols) * tw
                cy = (idx // cols) * (th + bar)
                draw.rectangle([cx, cy, cx + tw - 1, cy + bar - 1], fill=(20, 28, 42))
                hdr = f"{title_prefix}{plbl}" if title_prefix else plbl
                draw.text((cx + 10, cy + 6), hdr[:64], fill=(226, 232, 240))
                fitted = pim.copy()
                fitted.thumbnail((tw, th), Image.Resampling.LANCZOS)
                ox = cx + (tw - fitted.width) // 2
                oy = cy + bar + (th - fitted.height) // 2
                sheet.paste(fitted, (ox, oy))
                draw.rectangle([cx, cy, cx + tw - 1, cy + th + bar - 1], outline=(62, 76, 98), width=1)

            buf = io.BytesIO()
            sheet.save(buf, format="JPEG", quality=88)
            return buf.getvalue()
    except Exception:
        return None


def _build_arm_visual_packet(imgs: list[tuple[str, Path]]) -> tuple[list[tuple[str, str]], list[str]]:
    """Return ([(label, data_url), ...], captured_view_names) for one arm.

    Always sends full-res Hero plus a 2x2 Multi-Angle & Close-Up Contact Sheet when real renders
    are present, keeping visual review comprehensive yet token-efficient (at most 2 images/arm).
    """
    if not imgs:
        return [], []
    view_names = [lbl for lbl, _ in imgs]
    hero_lbl, hero_p = imgs[0]
    packet: list[tuple[str, str]] = [(f"{hero_lbl} (full-res)", _image_to_data_url(hero_p))]
    sheet_bytes = _build_multiview_sheet_bytes(imgs)
    if sheet_bytes:
        b64 = base64.b64encode(sheet_bytes).decode("ascii")
        packet.append(("multi-angle & close-up sheet (2x2)", f"data:image/jpeg;base64,{b64}"))
    else:
        for lbl, ep in imgs[1:3]:
            packet.append((lbl, _image_to_data_url(ep)))
    return packet, view_names


def _deanonymize_side(side: str, flipped: bool) -> str:
    if side == "tie":
        return "tie"
    if side == "both":
        return "both"
    if side == "none":
        return "none"
    if not flipped:
        return "ref" if side == "A" else "candidate"
    return "candidate" if side == "A" else "ref"


def _deterministic_pair_compare(
    ref_name: str,
    ref_arm: dict[str, Any],
    cand_name: str,
    cand_arm: dict[str, Any],
) -> dict[str, Any]:
    """Layer 1: 0-token strict case-by-case paired scoring across all 5 suites."""
    def _pair_bool_suite(key: str) -> dict[str, Any]:
        rmap = {str(x["id"]): x for x in (ref_arm.get(key) or []) if isinstance(x, dict) and x.get("id")}
        cmap = {str(x["id"]): x for x in (cand_arm.get(key) or []) if isinstance(x, dict) and x.get("id")}
        common = sorted(set(rmap) & set(cmap))
        wins = losses = ties_pass = ties_fail = 0
        cases: list[dict[str, Any]] = []
        for cid in common:
            ro, co = bool(rmap[cid].get("ok")), bool(cmap[cid].get("ok"))
            if co and not ro:
                outcome = "candidate_win"
                wins += 1
            elif ro and not co:
                outcome = "ref_win"
                losses += 1
            elif ro and co:
                outcome = "tie_pass"
                ties_pass += 1
            else:
                outcome = "tie_fail"
                ties_fail += 1
            cases.append({
                "id": cid,
                "ref_ok": ro,
                "cand_ok": co,
                "outcome": outcome,
                "ref_item": rmap[cid],
                "cand_item": cmap[cid],
            })
        return {
            "paired": len(common),
            "ref_pass": sum(1 for c in cases if c["ref_ok"]),
            "cand_pass": sum(1 for c in cases if c["cand_ok"]),
            "cand_wins": wins,
            "ref_wins": losses,
            "ties_pass": ties_pass,
            "ties_fail": ties_fail,
            "net_delta": wins - losses,
            "sign_test_p": exact_sign_test_one_sided_p(wins, losses),
            "cases": cases,
        }

    proto = _pair_bool_suite("suite_a_protocol")
    vl = _pair_bool_suite("suite_b_vl")
    tjs = _pair_bool_suite("suite_c_threejs")
    bld = _pair_bool_suite("suite_d_blender")

    tot_3d_wins = tjs["cand_wins"] + bld["cand_wins"]
    tot_3d_losses = tjs["ref_wins"] + bld["ref_wins"]
    tot_3d_paired = tjs["paired"] + bld["paired"]
    tot_3d = {
        "paired": tot_3d_paired,
        "ref_pass": tjs["ref_pass"] + bld["ref_pass"],
        "cand_pass": tjs["cand_pass"] + bld["cand_pass"],
        "cand_wins": tot_3d_wins,
        "ref_wins": tot_3d_losses,
        "ties_pass": tjs["ties_pass"] + bld["ties_pass"],
        "ties_fail": tjs["ties_fail"] + bld["ties_fail"],
        "net_delta": tot_3d_wins - tot_3d_losses,
        "sign_test_p": exact_sign_test_one_sided_p(tot_3d_wins, tot_3d_losses),
    }

    # MF20 detailed pairing
    ref_mf_items = _load_mf20_items(ref_arm)
    cand_mf_items = _load_mf20_items(cand_arm)
    mf_common = sorted(set(ref_mf_items) & set(cand_mf_items))
    mf_divergent: list[dict[str, Any]] = []
    mf_stats: dict[str, Any] = {"paired": len(mf_common)}

    if mf_common:
        ref_r_chars = [int(ref_mf_items[c].get("reasoning_chars") or 0) for c in mf_common]
        cand_r_chars = [int(cand_mf_items[c].get("reasoning_chars") or 0) for c in mf_common]
        ref_len_cuts = sum(1 for c in mf_common if ref_mf_items[c].get("finish_reason") == "length")
        cand_len_cuts = sum(1 for c in mf_common if cand_mf_items[c].get("finish_reason") == "length")
        ref_nc = sum(1 for c in mf_common if ref_mf_items[c].get("has_no_content_leak"))
        cand_nc = sum(1 for c in mf_common if cand_mf_items[c].get("has_no_content_leak"))
        ref_empty_r = sum(1 for c in mf_common if int(ref_mf_items[c].get("reasoning_chars") or 0) == 0)
        cand_empty_r = sum(1 for c in mf_common if int(cand_mf_items[c].get("reasoning_chars") or 0) == 0)
        ref_nonempty_c = sum(1 for c in mf_common if int(ref_mf_items[c].get("content_chars") or 0) > 0)
        cand_nonempty_c = sum(1 for c in mf_common if int(cand_mf_items[c].get("content_chars") or 0) > 0)
        trig_match = sum(
            1 for c in mf_common
            if bool(ref_mf_items[c].get("tool_calls_count")) == bool(cand_mf_items[c].get("tool_calls_count"))
        )
        seq_match = sum(
            1 for c in mf_common
            if list(ref_mf_items[c].get("tool_call_names") or []) == list(cand_mf_items[c].get("tool_call_names") or [])
        )
        for cid in mf_common:
            ri, ci = ref_mf_items[cid], cand_mf_items[cid]
            reasons: list[str] = []
            if bool(ri.get("ok")) != bool(ci.get("ok")):
                reasons.append("ok_diff")
            if ri.get("finish_reason") != ci.get("finish_reason"):
                reasons.append(f"finish:{ri.get('finish_reason')}->{ci.get('finish_reason')}")
            if bool(ri.get("tool_calls_count")) != bool(ci.get("tool_calls_count")):
                reasons.append(f"tool_trigger:{ri.get('tool_calls_count')}->{ci.get('tool_calls_count')}")
            elif list(ri.get("tool_call_names") or []) != list(ci.get("tool_call_names") or []):
                reasons.append(f"tool_seq:{ri.get('tool_call_names')}->{ci.get('tool_call_names')}")
            if bool(int(ri.get("content_chars") or 0) > 0) != bool(int(ci.get("content_chars") or 0) > 0):
                reasons.append("content_presence_diff")
            if ci.get("has_no_content_leak") or ri.get("has_no_content_leak"):
                reasons.append("no_content_leak")
            if reasons:
                mf_divergent.append({
                    "id": cid,
                    "channel": ci.get("channel") or ri.get("channel") or "",
                    "diff_reasons": reasons,
                    "ref_item": ri,
                    "cand_item": ci,
                })
        mf_stats.update({
            "ref_length_cuts": ref_len_cuts,
            "cand_length_cuts": cand_len_cuts,
            "ref_no_content_leaks": ref_nc,
            "cand_no_content_leaks": cand_nc,
            "ref_empty_reasoning": ref_empty_r,
            "cand_empty_reasoning": cand_empty_r,
            "ref_nonempty_content": ref_nonempty_c,
            "cand_nonempty_content": cand_nonempty_c,
            "tool_trigger_match": trig_match,
            "tool_seq_exact_match": seq_match,
            "ref_reasoning_p50": _percentile(ref_r_chars, 0.50),
            "ref_reasoning_p90": _percentile(ref_r_chars, 0.90),
            "cand_reasoning_p50": _percentile(cand_r_chars, 0.50),
            "cand_reasoning_p90": _percentile(cand_r_chars, 0.90),
            "divergent_count": len(mf_divergent),
        })
    else:
        rmf = ref_arm.get("suite_e_mf20") or {}
        cmf = cand_arm.get("suite_e_mf20") or {}
        mf_stats.update({
            "ref_length_cuts": int(rmf.get("length_cuts") or 0),
            "cand_length_cuts": int(cmf.get("length_cuts") or 0),
            "ref_no_content_leaks": int(rmf.get("no_content_leaks") or 0),
            "cand_no_content_leaks": int(cmf.get("no_content_leaks") or 0),
            "ref_empty_reasoning": 0,
            "cand_empty_reasoning": 0,
            "divergent_count": 0,
        })

    # Guardrail redline checks (post-sft-ab-probe)
    guardrail_failures: list[str] = []
    if proto["paired"] > 0 and proto["cand_pass"] < proto["ref_pass"]:
        guardrail_failures.append(f"protocol_regression:{proto['ref_pass']}/{proto['paired']}->{proto['cand_pass']}/{proto['paired']}")
    if vl["paired"] > 0 and vl["cand_pass"] < vl["ref_pass"]:
        guardrail_failures.append(f"vl_regression:{vl['ref_pass']}/{vl['paired']}->{vl['cand_pass']}/{vl['paired']}")
    if mf_stats["cand_length_cuts"] > mf_stats["ref_length_cuts"]:
        guardrail_failures.append(f"mf20_length_cut_regression:{mf_stats['ref_length_cuts']}->{mf_stats['cand_length_cuts']}")
    if mf_stats["cand_no_content_leaks"] > 0:
        guardrail_failures.append(f"mf20_no_content_leak:{mf_stats['cand_no_content_leaks']}")
    if mf_stats["cand_empty_reasoning"] > mf_stats["ref_empty_reasoning"] + 1:
        guardrail_failures.append(f"mf20_empty_reasoning_spike:{mf_stats['ref_empty_reasoning']}->{mf_stats['cand_empty_reasoning']}")

    env_parity = _check_environment_parity(ref_arm, cand_arm)
    return {
        "ref_arm": ref_name,
        "cand_arm": cand_name,
        "env_parity": env_parity,
        "protocol": proto,
        "vl": vl,
        "threejs": tjs,
        "blender": bld,
        "total_3d": tot_3d,
        "mf20": mf_stats,
        "mf20_divergent_cases": mf_divergent,
        "guardrail_failures": guardrail_failures,
    }


def _summarize_3d_runtime(item: dict[str, Any], kind: str) -> dict[str, Any]:
    if kind == "threejs":
        return {
            "det_pass": bool(item.get("ok")),
            "render_ok": item.get("render_ok"),
            "non_blank": item.get("non_blank"),
            "rgb_std": item.get("rgb_std"),
            "non_bg_frac": item.get("non_bg_frac"),
            "orbit_diff_rms": item.get("orbit_diff_rms"),
            "anim_diff_rms": item.get("anim_diff_rms"),
            "console_errors": (item.get("console_errors") or [])[:5],
            "page_errors": (item.get("page_errors") or [])[:5],
            "failed_requests": (item.get("failed_requests") or [])[:5],
            "html_lines": item.get("html_lines"),
            "finish_reason": item.get("finish_reason"),
            "reasoning_chars": item.get("r_chars"),
        }
    return {
        "det_pass": bool(item.get("ok")),
        "exec_rc": item.get("exec_rc"),
        "non_blank": item.get("non_blank"),
        "rgb_std": item.get("rgb_std"),
        "non_bg_frac": item.get("non_bg_frac"),
        "scene_stats": item.get("scene_stats"),
        "py_lines": item.get("py_lines"),
        "finish_reason": item.get("finish_reason"),
        "reasoning_chars": item.get("r_chars"),
        "err_tail": format_preview(str(item.get("err_tail") or ""), 300),
    }


def _judge_one_3d_case(
    *,
    case_id: str,
    kind: str,
    ref_item: dict[str, Any],
    cand_item: dict[str, Any],
    base_url: str,
    api_key: str,
    model: str,
    expected_prefix: str,
    dispute_votes: int,
    judge_fn: Any,
    reasoning_effort: str | None = None,
    fallback_reasoning_effort: str | None = None,
) -> dict[str, Any]:
    ref_imgs = _collect_3d_case_images(ref_item, kind)
    cand_imgs = _collect_3d_case_images(cand_item, kind)
    ref_packet, ref_views = _build_arm_visual_packet(ref_imgs)
    cand_packet, cand_views = _build_arm_visual_packet(cand_imgs)
    ref_rt = _summarize_3d_runtime(ref_item, kind)
    cand_rt = _summarize_3d_runtime(cand_item, kind)

    seed_flip = (int(hashlib.sha256(f"{case_id}:{kind}".encode()).hexdigest()[:8], 16) % 2) == 1
    votes_plan = [seed_flip]
    attempts: list[dict[str, Any]] = []
    usage_agg = {"prompt_tokens": 0, "completion_tokens": 0, "cached_tokens": 0, "image_tokens": 0, "total_tokens": 0}

    def _run_vote(vote_idx: int, flipped: bool) -> dict[str, Any]:
        a_rt, b_rt = (cand_rt, ref_rt) if flipped else (ref_rt, cand_rt)
        a_pkt, b_pkt = (cand_packet, ref_packet) if flipped else (ref_packet, cand_packet)
        a_views, b_views = (cand_views, ref_views) if flipped else (ref_views, cand_views)
        sys_prompt = (
            "你是严谨的 3D 产物多角度视觉评审专家（仅作客观评审，不做代码生成）。"
            "你将对照两个匿名候选（Arm A 与 Arm B）在同一 3D 任务上的主视角高清渲染图、2×2 多角度/局部特写检查拼图（含侧/背/顶视角、动效帧、HUD交互帧或细节裁剪）与运行态事实。"
            "评审维度与硬纪律："
            "1) 构图与完整度：主体是否清晰居中、无黑屏/截断/大面积遮挡；"
            "2) 多角度三维几何工艺：通过多视角与特写检查是否真正三维立体、结构比例准确、接地自然、无悬浮/穿模/破面/简陋几何占位符；"
            "3) 材质光照与氛围：PBR 材质、光影层次、水面/玻璃/发光体与环境氛围表现；"
            "4) 运行态与交互真实性：结合 console/page/request 报错、orbit 视角变化、anim 动效与 HUD 交互事实（不得仅因 det_pass=false 就臆断全黑，严禁编造未提供数字）；"
            "5) 若一方无渲染图或全黑/严重报错而另一方有完整精细 3D 场景，明确判优；若双方视觉质量接近则判 tie；"
            "6) 仅返回合法 JSON 对象，字段：winner ('A'|'B'|'tie'), quality_gap ('none'|'minor'|'clear'|'decisive'), "
            "is_real_defect (bool), defect_target ('A'|'B'|'both'|'none'), "
            "repair_owner ('model_posttrain'|'harness_template'|'evaluator_bug'|'none'), "
            "cause_tag (snake_case), visual_a_zh (1句简述A主视角+多角度/细节观察), visual_b_zh (1句简述B主视角+多角度/细节观察), reason_zh (1-2句中文裁决理由)。"
        )
        content_parts: list[dict[str, Any]] = [
            {
                "type": "text",
                "text": (
                    f"任务 ID: `{case_id}` (引擎: `{kind}`)\n"
                    f"Arm A 运行态事实: {json.dumps(a_rt, ensure_ascii=False)} | 采集视角: {a_views}\n"
                    f"Arm B 运行态事实: {json.dumps(b_rt, ensure_ascii=False)} | 采集视角: {b_views}\n"
                    f"以下依次展示 Arm A 视觉检查图（{len(a_pkt)} 张）与 Arm B 视觉检查图（{len(b_pkt)} 张），请严格输出 JSON。"
                ),
            }
        ]
        for lbl, data_url in a_pkt:
            content_parts.append({"type": "text", "text": f"[Arm A - {lbl}]"})
            content_parts.append({"type": "image_url", "image_url": {"url": data_url}})
        for lbl, data_url in b_pkt:
            content_parts.append({"type": "text", "text": f"[Arm B - {lbl}]"})
            content_parts.append({"type": "image_url", "image_url": {"url": data_url}})

        parsed, meta, err = judge_fn(
            base_url,
            api_key,
            model,
            [{"role": "system", "content": sys_prompt}, {"role": "user", "content": content_parts}],
            max_tokens=4096,
            reasoning_effort=reasoning_effort,
            fallback_reasoning_effort=fallback_reasoning_effort,
        )
        u = meta.get("usage") or {}
        for k in usage_agg:
            usage_agg[k] += int(u.get(k) or 0)
        resp_model = str(meta.get("response_model") or "")
        if err or not isinstance(parsed, dict):
            return {"vote": vote_idx, "flipped": flipped, "ok": False, "error": err or "invalid_payload", "response_model": resp_model}
        if resp_model and expected_prefix and expected_prefix not in resp_model.lower():
            return {"vote": vote_idx, "flipped": flipped, "ok": False, "error": f"model_drift:{resp_model}", "response_model": resp_model}

        w_raw = str(parsed.get("winner") or "").strip()
        if w_raw not in _VALID_WINNERS:
            return {"vote": vote_idx, "flipped": flipped, "ok": False, "error": f"bad_winner:{w_raw!r}", "response_model": resp_model}
        is_def = parsed.get("is_real_defect")
        if not isinstance(is_def, bool):
            return {"vote": vote_idx, "flipped": flipped, "ok": False, "error": "bad_is_real_defect", "response_model": resp_model}
        tgt_raw = str(parsed.get("defect_target") or "none").strip()
        if tgt_raw not in _VALID_TARGETS:
            tgt_raw = "none"
        owner = str(parsed.get("repair_owner") or "none").strip()
        if owner not in _VALID_OWNERS:
            owner = "none"
        va = str(parsed.get("visual_a_zh") or "")
        vb = str(parsed.get("visual_b_zh") or "")
        return {
            "vote": vote_idx,
            "flipped": flipped,
            "ok": True,
            "response_model": resp_model,
            "winner": _deanonymize_side(w_raw, flipped),
            "quality_gap": str(parsed.get("quality_gap") or "minor"),
            "is_real_defect": is_def,
            "defect_target": _deanonymize_side(tgt_raw, flipped),
            "repair_owner": owner,
            "cause_tag": str(parsed.get("cause_tag") or "none"),
            "visual_ref_zh": vb if flipped else va,
            "visual_cand_zh": va if flipped else vb,
            "reason_zh": str(parsed.get("reason_zh") or ""),
        }

    v1 = _run_vote(1, votes_plan[0])
    attempts.append(v1)
    if dispute_votes >= 3 and (not v1["ok"] or v1["winner"] != "tie" or v1["is_real_defect"]):
        attempts.append(_run_vote(2, not votes_plan[0]))
        attempts.append(_run_vote(3, votes_plan[0]))

    valid = [a for a in attempts if a["ok"]]
    if not valid:
        return {
            "id": case_id,
            "modality": f"3d_{kind}",
            "ok": False,
            "winner": "error",
            "disputed_vote": False,
            "det_judge_conflict": False,
            "votes_valid": 0,
            "votes_requested": len(attempts),
            "errors": [a.get("error") for a in attempts],
            "usage": usage_agg,
            "ref_images": [str(p) for _, p in ref_imgs],
            "cand_images": [str(p) for _, p in cand_imgs],
        }

    win_counts = Counter(a["winner"] for a in valid)
    top_w, top_n = win_counts.most_common(1)[0]
    if len(valid) >= 2 and top_n * 2 <= len(valid):
        final_winner = "tie"
        disputed_vote = True
    else:
        final_winner = top_w
        disputed_vote = len(win_counts) > 1 and top_n < len(valid)

    rep_vote = next((a for a in valid if a["winner"] == final_winner), valid[0])
    det_ref_ok, det_cand_ok = bool(ref_item.get("ok")), bool(cand_item.get("ok"))
    det_judge_conflict = (
        (det_cand_ok and not det_ref_ok and final_winner == "ref")
        or (det_ref_ok and not det_cand_ok and final_winner == "candidate")
    )

    return sanitize_obj_for_receipt({
        "id": case_id,
        "modality": f"3d_{kind}",
        "ok": True,
        "winner": final_winner,
        "quality_gap": rep_vote["quality_gap"],
        "is_real_defect": any(a["is_real_defect"] for a in valid) if sum(1 for a in valid if a["is_real_defect"]) * 2 > len(valid) else False,
        "defect_target": rep_vote["defect_target"],
        "repair_owner": rep_vote["repair_owner"],
        "cause_tag": rep_vote["cause_tag"],
        "visual_ref_zh": rep_vote["visual_ref_zh"],
        "visual_cand_zh": rep_vote["visual_cand_zh"],
        "reason_zh": rep_vote["reason_zh"],
        "disputed_vote": disputed_vote,
        "det_judge_conflict": det_judge_conflict,
        "votes_valid": len(valid),
        "votes_requested": len(attempts),
        "ref_images": [str(p) for _, p in ref_imgs],
        "cand_images": [str(p) for _, p in cand_imgs],
        "usage": usage_agg,
    })


def _judge_one_mf20_case(
    *,
    div_case: dict[str, Any],
    base_url: str,
    api_key: str,
    model: str,
    expected_prefix: str,
    judge_fn: Any,
    reasoning_effort: str | None = None,
    fallback_reasoning_effort: str | None = None,
) -> dict[str, Any]:
    cid = div_case["id"]
    ri, ci = div_case["ref_item"], div_case["cand_item"]
    flipped = (int(hashlib.sha256(f"mf20:{cid}".encode()).hexdigest()[:8], 16) % 2) == 1

    def _fmt(it: dict[str, Any]) -> dict[str, Any]:
        return {
            "ok": it.get("ok"),
            "finish_reason": it.get("finish_reason"),
            "has_no_content_leak": it.get("has_no_content_leak"),
            "reasoning_chars": it.get("reasoning_chars"),
            "reasoning_head_preview": format_preview(str(it.get("reasoning_head") or ""), 450),
            "content_chars": it.get("content_chars"),
            "content_preview": format_preview(str(it.get("content") or ""), 900),
            "tool_calls_count": it.get("tool_calls_count"),
            "tool_calls": it.get("tool_calls") or [],
        }

    a_doc, b_doc = (_fmt(ci), _fmt(ri)) if flipped else (_fmt(ri), _fmt(ci))
    sys_prompt = (
        "你是严谨的 Agent/工具协议盲审裁判。比较匿名候选 Arm A 与 Arm B 在同一生产回放题上的输出差异。"
        "硬纪律：完整工具参数已给出，正文/思考如带 explicit_preview_truncation 仅代表预览截断而非原样本截断；"
        "严禁编造未提供数字。仅返回合法 JSON：winner ('A'|'B'|'tie'), is_real_defect (bool), "
        "defect_target ('A'|'B'|'both'|'none'), repair_owner ('model_posttrain'|'harness_template'|'evaluator_bug'|'none'), "
        "cause_tag (snake_case), reason_zh (1-2句中文理由)。"
    )
    user_txt = (
        f"Case ID: `{cid}` (channel={div_case.get('channel')}, diff={div_case.get('diff_reasons')})\n"
        f"Arm A:\n{json.dumps(a_doc, ensure_ascii=False)}\n\n"
        f"Arm B:\n{json.dumps(b_doc, ensure_ascii=False)}"
    )
    parsed, meta, err = judge_fn(
        base_url,
        api_key,
        model,
        [{"role": "system", "content": sys_prompt}, {"role": "user", "content": user_txt}],
        max_tokens=4096,
        reasoning_effort=reasoning_effort,
        fallback_reasoning_effort=fallback_reasoning_effort,
    )
    u = meta.get("usage") or {}
    resp_model = str(meta.get("response_model") or "")
    if err or not isinstance(parsed, dict) or (resp_model and expected_prefix and expected_prefix not in resp_model.lower()):
        return {
            "id": cid,
            "modality": "mf20_text_tool",
            "ok": False,
            "winner": "error",
            "error": err or f"model_drift:{resp_model}",
            "usage": u,
        }
    w_raw = str(parsed.get("winner") or "").strip()
    if w_raw not in _VALID_WINNERS:
        return {"id": cid, "modality": "mf20_text_tool", "ok": False, "winner": "error", "error": f"bad_winner:{w_raw!r}", "usage": u}
    tgt = str(parsed.get("defect_target") or "none").strip()
    owner = str(parsed.get("repair_owner") or "none").strip()
    return sanitize_obj_for_receipt({
        "id": cid,
        "modality": "mf20_text_tool",
        "ok": True,
        "winner": _deanonymize_side(w_raw, flipped),
        "is_real_defect": bool(parsed.get("is_real_defect")),
        "defect_target": _deanonymize_side(tgt if tgt in _VALID_TARGETS else "none", flipped),
        "repair_owner": owner if owner in _VALID_OWNERS else "none",
        "cause_tag": str(parsed.get("cause_tag") or "none"),
        "reason_zh": str(parsed.get("reason_zh") or ""),
        "usage": u,
    })


def _compute_pair_verdict(det: dict[str, Any], judge_summary: dict[str, Any] | None) -> tuple[str, list[str]]:
    """Compute formal pair verdict (`pass` / `reject` / `inconclusive`) with strict anti-Goodhart gates."""
    reasons: list[str] = []
    if det["guardrail_failures"]:
        reasons.extend(det["guardrail_failures"])
        return "reject", reasons

    t3 = det["total_3d"]
    if t3["paired"] > 0 and t3["net_delta"] < 0:
        reasons.append(f"3d_deterministic_regression:net={t3['net_delta']} ({t3['cand_wins']}W-{t3['ref_wins']}L)")
        return "reject", reasons

    if judge_summary and judge_summary.get("enabled"):
        v3 = judge_summary["visual_3d_scoreboard"]
        if v3["cand_win"] < v3["ref_win"]:
            reasons.append(f"3d_visual_blind_judge_loss:{v3['cand_win']}W-{v3['ref_win']}L")
            return "reject", reasons
        eval_bugs = [c for c in (judge_summary.get("defect_clusters") or []) if c.get("repair_owner") == "evaluator_bug"]
        if eval_bugs:
            reasons.append(f"blocking_evaluator_bug:{eval_bugs[0]['cause_tag']}")
            return "inconclusive", reasons

    if det["env_parity"]["env_confounded"]:
        reasons.append("env_confounded:" + ";".join(det["env_parity"]["mismatches"]))
        return "inconclusive", reasons

    has_positive_3d = (t3["net_delta"] > 0) or (
        bool(judge_summary and judge_summary.get("enabled"))
        and judge_summary["visual_3d_scoreboard"]["cand_win"] > judge_summary["visual_3d_scoreboard"]["ref_win"]
    )
    if not det["env_parity"]["parity_verified"]:
        reasons.append("env_parity_unverified_legacy_report")
        return "inconclusive", reasons
    if not has_positive_3d:
        reasons.append("no_positive_3d_gain_over_reference")
        return "inconclusive", reasons
    if t3["paired"] > 0 and t3["cand_wins"] + t3["ref_wins"] > 0 and (t3["sign_test_p"] or 1.0) > 0.25:
        reasons.append(f"small_sample_low_power:sign_test_p={t3['sign_test_p']}")
    return "pass", reasons


def _render_showcase_html(
    *,
    out_dir: Path,
    cand_name: str,
    base_name: str,
    champ_name: str | None,
    vs_base: dict[str, Any],
    vs_champ: dict[str, Any] | None,
    overall_verdict: str,
    model_used: str,
) -> Path:
    """Build self-contained side-by-side visual HTML comparison page under <out_dir>/showcase/."""
    sc_dir = out_dir / "showcase"
    assets_dir = sc_dir / "assets"
    assets_dir.mkdir(parents=True, exist_ok=True)

    def _copy_img(src_str: str | None, tag: str) -> str | None:
        if not src_str:
            return None
        sp = Path(src_str)
        if not sp.is_file():
            return None
        dst_name = f"{re.sub(r'[^A-Za-z0-9._-]+', '_', tag)}{sp.suffix or '.png'}"
        dst = assets_dir / dst_name
        shutil.copy2(sp, dst)
        return f"assets/{dst_name}"

    def _save_multiview_sheet(item: dict[str, Any], kind: str, tag: str) -> str | None:
        imgs = _collect_3d_case_images(item, kind)
        sheet_bytes = _build_multiview_sheet_bytes(imgs)
        if not sheet_bytes:
            return None
        dst_name = f"{re.sub(r'[^A-Za-z0-9._-]+', '_', tag)}_multiview.jpg"
        dst = assets_dir / dst_name
        dst.write_bytes(sheet_bytes)
        return f"assets/{dst_name}"

    def _build_pair_cards(pair_doc: dict[str, Any], ref_lbl: str, cand_lbl: str) -> list[str]:
        j_map: dict[str, dict[str, Any]] = {}
        js = pair_doc.get("judge") or {}
        for it in (js.get("visual_3d_items") or []):
            j_map[str(it["id"])] = it
        out_cards: list[str] = []
        p_det = pair_doc["deterministic"]
        for kind, key, img_key in (("threejs", "threejs", "hero_png"), ("blender", "blender", "render_png")):
            for c in p_det[key]["cases"]:
                cid = c["id"]
                ri, ci = c["ref_item"], c["cand_item"]
                r_rel = _copy_img(ri.get(img_key), f"{ref_lbl}_{cid}")
                c_rel = _copy_img(ci.get(img_key), f"{cand_lbl}_{cid}")
                r_mv = _save_multiview_sheet(ri, kind, f"{ref_lbl}_{cid}")
                c_mv = _save_multiview_sheet(ci, kind, f"{cand_lbl}_{cid}")
                ji = j_map.get(cid)
                win_badge = f"Blind Judge: {ji['winner'].upper()}" if ji and ji.get("ok") else f"Det: {c['outcome']}"
                badge_cls = (
                    "win" if (ji and ji.get("winner") == "candidate") or (not ji and c["outcome"] == "candidate_win")
                    else ("loss" if (ji and ji.get("winner") == "ref") or (not ji and c["outcome"] == "ref_win") else "tie")
                )
                r_img_tag = f'<img src="{html.escape(r_rel)}" alt="ref" loading="lazy">' if r_rel else '<div class="empty">NO RENDER</div>'
                c_img_tag = f'<img src="{html.escape(c_rel)}" alt="cand" loading="lazy">' if c_rel else '<div class="empty">NO RENDER</div>'
                mv_row = ""
                if r_mv or c_mv:
                    r_mv_tag = f'<img src="{html.escape(r_mv)}" alt="ref multiview" loading="lazy">' if r_mv else '<div class="empty">NO MULTIVIEW</div>'
                    c_mv_tag = f'<img src="{html.escape(c_mv)}" alt="cand multiview" loading="lazy">' if c_mv else '<div class="empty">NO MULTIVIEW</div>'
                    mv_row = f"""
              <details class="mv-wrap" open>
                <summary>多角度 &amp; 局部特写检查拼图（2×2 Contact Sheet）</summary>
                <div class="pair">
                  <div class="pane">{r_mv_tag}</div>
                  <div class="pane">{c_mv_tag}</div>
                </div>
              </details>"""
                j_note = (
                    f"<p class='jnote'><b>{html.escape(model_used)} 多角度盲审：</b>{html.escape(ji.get('reason_zh') or '')}"
                    f"<br><span class='muted'>{html.escape(ref_lbl)}: {html.escape(ji.get('visual_ref_zh') or '-')} | "
                    f"{html.escape(cand_lbl)}: {html.escape(ji.get('visual_cand_zh') or '-')}</span></p>"
                    if ji and ji.get("ok") else ""
                )
                out_cards.append(f"""
            <section class="card">
              <div class="card-hdr">
                <span class="cid">{html.escape(cid)} <small>({kind})</small></span>
                <span class="badge {badge_cls}">{html.escape(win_badge)}</span>
              </div>
              <div class="pair">
                <div class="pane">
                  <div class="lbl">{html.escape(ref_lbl)} · {'PASS' if c['ref_ok'] else 'FAIL'}</div>
                  {r_img_tag}
                </div>
                <div class="pane">
                  <div class="lbl">{html.escape(cand_lbl)} · {'PASS' if c['cand_ok'] else 'FAIL'}</div>
                  {c_img_tag}
                </div>
              </div>{mv_row}
              {j_note}
            </section>""")
        return out_cards

    jsum = vs_base.get("judge") or {}
    det = vs_base["deterministic"]
    cards_html = _build_pair_cards(vs_base, base_name, cand_name)
    champ_section = ""
    if champ_name and vs_champ:
        champ_cards = _build_pair_cards(vs_champ, champ_name, cand_name)
        champ_section = f"<h2 class='sec-title'>二、vs Champion（{html.escape(cand_name)} vs {html.escape(champ_name)}）</h2>" + "".join(champ_cards)

    t3 = det["total_3d"]
    pr = det["protocol"]
    vl = det["vl"]
    mf = det["mf20"]
    v3_sb = (jsum.get("visual_3d_scoreboard") or {}) if jsum.get("enabled") else {}
    champ_line = (
        f" · vs Champion ({html.escape(champ_name)}): <b>{html.escape(vs_champ['verdict'].upper())}</b>"
        if champ_name and vs_champ else ""
    )
    page = f"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<link rel="icon" href="data:,">
<title>{html.escape(cand_name)} vs {html.escape(base_name)} — RSI Post-Train Comparison</title>
<style>
  body {{ margin:0; font-family: system-ui,-apple-system,sans-serif; background:#0d1117; color:#e6edf3; padding:24px; }}
  h1 {{ margin:0 0 8px; font-size:22px; }}
  .meta {{ color:#8b949e; font-size:13px; margin-bottom:18px; }}
  .kpis {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(170px,1fr)); gap:12px; margin-bottom:22px; }}
  .kpi {{ background:#161b22; border:1px solid #30363d; border-radius:10px; padding:12px 14px; }}
  .kpi .k {{ font-size:12px; color:#8b949e; }}
  .kpi .v {{ font-size:20px; font-weight:700; margin-top:4px; }}
  .card {{ background:#161b22; border:1px solid #30363d; border-radius:12px; padding:14px; margin-bottom:18px; }}
  .card-hdr {{ display:flex; justify-content:space-between; align-items:center; margin-bottom:10px; }}
  .cid {{ font-weight:700; font-size:15px; }}
  .badge {{ padding:3px 10px; border-radius:999px; font-size:12px; font-weight:700; }}
  .badge.win {{ background:#1a472a; color:#7ee787; }}
  .badge.loss {{ background:#4c1d1d; color:#ffa198; }}
  .badge.tie {{ background:#2b313a; color:#c9d1d9; }}
  .pair {{ display:grid; grid-template-columns:1fr 1fr; gap:12px; }}
  .pane {{ background:#0d1117; border:1px solid #21262d; border-radius:8px; overflow:hidden; }}
  .pane .lbl {{ padding:6px 10px; font-size:12px; color:#8b949e; border-bottom:1px solid #21262d; }}
  .pane img {{ width:100%; display:block; max-height:360px; object-fit:contain; background:#000; }}
  .empty {{ height:200px; display:flex; align-items:center; justify-content:center; color:#f85149; font-weight:700; }}
  .jnote {{ margin:10px 0 0; font-size:13px; line-height:1.5; }}
  .muted {{ color:#8b949e; font-size:12px; }}
  .mv-wrap {{ margin-top:10px; }}
  .mv-wrap summary {{ cursor:pointer; font-size:12px; color:#58a6ff; margin-bottom:8px; user-select:none; }}
  .sec-title {{ margin:28px 0 12px; font-size:18px; border-top:1px solid #30363d; padding-top:16px; }}
</style>
</head>
<body>
  <h1>{html.escape(cand_name)} vs {html.escape(base_name)} · 综合裁决：<code>{html.escape(overall_verdict.upper())}</code></h1>
  <div class="meta">多角度盲审评审：{html.escape(model_used)} · vs Base: <b>{html.escape(vs_base['verdict'].upper())}</b>{champ_line}</div>
  <div class="kpis">
    <div class="kpi"><div class="k">3D 确定性通过</div><div class="v">{t3['ref_pass']}/{t3['paired']} → {t3['cand_pass']}/{t3['paired']}</div></div>
    <div class="kpi"><div class="k">3D 盲审 (Cand:Tie:Ref)</div><div class="v">{v3_sb.get('cand_win', '-')}:{v3_sb.get('tie', '-')}:{v3_sb.get('ref_win', '-')}</div></div>
    <div class="kpi"><div class="k">协议 / 防误触</div><div class="v">{pr['ref_pass']}/{pr['paired']} → {pr['cand_pass']}/{pr['paired']}</div></div>
    <div class="kpi"><div class="k">VL 多模态</div><div class="v">{vl['ref_pass']}/{vl['paired']} → {vl['cand_pass']}/{vl['paired']}</div></div>
    <div class="kpi"><div class="k">MF20 截断 / 泄漏</div><div class="v">{mf['cand_length_cuts']} / {mf['cand_no_content_leaks']}</div></div>
  </div>
  <h2 class="sec-title">一、vs Base（{html.escape(cand_name)} vs {html.escape(base_name)}）</h2>
  {''.join(cards_html)}
  {champ_section}
</body>
</html>
"""
    html_path = sc_dir / "index.html"
    _atomic_write_text(html_path, page)
    return html_path


def _run_pair_evaluation(
    *,
    ref_name: str,
    ref_arm: dict[str, Any],
    cand_name: str,
    cand_arm: dict[str, Any],
    enable_judge: bool,
    base_url: str,
    api_key: str,
    model: str,
    expected_prefix: str,
    workers: int,
    dispute_votes: int,
    judge_fn: Any,
    reasoning_effort: str | None = None,
    mf20_reasoning_effort: str | None = None,
    fallback_reasoning_effort: str | None = None,
) -> dict[str, Any]:
    det = _deterministic_pair_compare(ref_name, ref_arm, cand_name, cand_arm)
    judge_summary: dict[str, Any] = {
        "enabled": enable_judge,
        "model": model if enable_judge else None,
        "visual_3d_items": [],
        "mf20_items": [],
        "visual_3d_scoreboard": {"cand_win": 0, "tie": 0, "ref_win": 0, "error": 0},
        "mf20_scoreboard": {"cand_win": 0, "tie": 0, "ref_win": 0, "error": 0},
        "defect_clusters": [],
        "usage": {"prompt_tokens": 0, "completion_tokens": 0, "cached_tokens": 0, "image_tokens": 0, "total_tokens": 0, "calls": 0},
    }

    if enable_judge:
        vis_tasks: list[tuple[str, str, dict[str, Any], dict[str, Any]]] = []
        for kind, key in (("threejs", "threejs"), ("blender", "blender")):
            for c in det[key]["cases"]:
                vis_tasks.append((c["id"], kind, c["ref_item"], c["cand_item"]))

        mf_tasks = det["mf20_divergent_cases"]

        with ThreadPoolExecutor(max_workers=max(1, min(workers, len(vis_tasks) + len(mf_tasks) or 1))) as pool:
            vis_futs = {
                pool.submit(
                    _judge_one_3d_case,
                    case_id=cid,
                    kind=kind,
                    ref_item=ri,
                    cand_item=ci,
                    base_url=base_url,
                    api_key=api_key,
                    model=model,
                    expected_prefix=expected_prefix,
                    dispute_votes=dispute_votes,
                    judge_fn=judge_fn,
                    reasoning_effort=reasoning_effort,
                    fallback_reasoning_effort=fallback_reasoning_effort,
                ): cid
                for cid, kind, ri, ci in vis_tasks
            }
            mf_futs = {
                pool.submit(
                    _judge_one_mf20_case,
                    div_case=dc,
                    base_url=base_url,
                    api_key=api_key,
                    model=model,
                    expected_prefix=expected_prefix,
                    judge_fn=judge_fn,
                    reasoning_effort=mf20_reasoning_effort,
                    fallback_reasoning_effort=fallback_reasoning_effort,
                ): dc["id"]
                for dc in mf_tasks
            }
            for f in as_completed(vis_futs):
                judge_summary["visual_3d_items"].append(f.result())
            for f in as_completed(mf_futs):
                judge_summary["mf20_items"].append(f.result())

        judge_summary["visual_3d_items"].sort(key=lambda x: x["id"])
        judge_summary["mf20_items"].sort(key=lambda x: x["id"])

        for it in judge_summary["visual_3d_items"]:
            w = it.get("winner")
            if w == "candidate":
                judge_summary["visual_3d_scoreboard"]["cand_win"] += 1
            elif w == "ref":
                judge_summary["visual_3d_scoreboard"]["ref_win"] += 1
            elif w == "tie":
                judge_summary["visual_3d_scoreboard"]["tie"] += 1
            else:
                judge_summary["visual_3d_scoreboard"]["error"] += 1
            for k in ("prompt_tokens", "completion_tokens", "cached_tokens", "image_tokens", "total_tokens"):
                judge_summary["usage"][k] += int((it.get("usage") or {}).get(k) or 0)
            judge_summary["usage"]["calls"] += int(it.get("votes_requested") or 1)

        for it in judge_summary["mf20_items"]:
            w = it.get("winner")
            if w == "candidate":
                judge_summary["mf20_scoreboard"]["cand_win"] += 1
            elif w == "ref":
                judge_summary["mf20_scoreboard"]["ref_win"] += 1
            elif w == "tie":
                judge_summary["mf20_scoreboard"]["tie"] += 1
            else:
                judge_summary["mf20_scoreboard"]["error"] += 1
            for k in ("prompt_tokens", "completion_tokens", "cached_tokens", "image_tokens", "total_tokens"):
                judge_summary["usage"][k] += int((it.get("usage") or {}).get(k) or 0)
            judge_summary["usage"]["calls"] += 1

        # Cluster candidate defects by (repair_owner, cause_tag)
        clusters: dict[tuple[str, str], list[dict[str, Any]]] = {}
        for it in judge_summary["visual_3d_items"] + judge_summary["mf20_items"]:
            if it.get("ok") and it.get("is_real_defect") and it.get("defect_target") in ("candidate", "both"):
                key = (str(it.get("repair_owner") or "model_posttrain"), str(it.get("cause_tag") or "unknown"))
                clusters.setdefault(key, []).append(it)
        judge_summary["defect_clusters"] = [
            {
                "repair_owner": k[0],
                "cause_tag": k[1],
                "count": len(v),
                "cases": [x["id"] for x in v],
                "sample_reason_zh": v[0].get("reason_zh") or "",
            }
            for k, v in sorted(clusters.items(), key=lambda kv: (-len(kv[1]), kv[0]))
        ]

    verdict, verdict_reasons = _compute_pair_verdict(det, judge_summary)
    # Strip verbose raw item dicts from compact serialized view while preserving essential stats
    det_compact = {
        **det,
        "protocol": {k: v for k, v in det["protocol"].items() if k != "cases"},
        "vl": {k: v for k, v in det["vl"].items() if k != "cases"},
        "threejs": {
            **{k: v for k, v in det["threejs"].items() if k != "cases"},
            "cases": [{k: v for k, v in c.items() if k not in ("ref_item", "cand_item")} for c in det["threejs"]["cases"]],
        },
        "blender": {
            **{k: v for k, v in det["blender"].items() if k != "cases"},
            "cases": [{k: v for k, v in c.items() if k not in ("ref_item", "cand_item")} for c in det["blender"]["cases"]],
        },
        "mf20_divergent_ids": [{"id": d["id"], "diff_reasons": d["diff_reasons"]} for d in det["mf20_divergent_cases"]],
    }
    det_compact.pop("mf20_divergent_cases", None)
    return {
        "ref_arm": ref_name,
        "cand_arm": cand_name,
        "verdict": verdict,
        "verdict_reasons": verdict_reasons,
        "deterministic": det,
        "deterministic_compact": det_compact,
        "judge": judge_summary,
    }


def _render_comparison_md(
    *,
    eval_report_path: Path,
    cand_name: str,
    base_name: str,
    champ_name: str | None,
    vs_base: dict[str, Any],
    vs_champ: dict[str, Any] | None,
    overall_verdict: str,
    provider: str,
    model_used: str,
    total_usage: dict[str, int],
    elapsed_s: float,
) -> str:
    def _pair_section(title: str, pair: dict[str, Any]) -> list[str]:
        det = pair["deterministic"]
        js = pair["judge"]
        pr, vl, tj, bl, t3, mf = det["protocol"], det["vl"], det["threejs"], det["blender"], det["total_3d"], det["mf20"]
        lines = [
            f"## {title}（裁决：`{pair['verdict'].upper()}`）",
            "",
            f"- **环境一致性**：`{det['env_parity']['status']}`" + (f"（`{'; '.join(det['env_parity']['mismatches'])}`）" if det["env_parity"]["mismatches"] else ""),
            f"- **裁决依据**：`{', '.join(pair['verdict_reasons']) or 'all_gates_passed'}`",
            "",
            "| 维度 | 对照臂 (`" + pair["ref_arm"] + "`) | 候选臂 (`" + pair["cand_arm"] + "`) | 配对净变化 |",
            "|---|---:|---:|---|",
            f"| 协议 / 防误触 | {pr['ref_pass']}/{pr['paired']} | {pr['cand_pass']}/{pr['paired']} | 净 `{pr['net_delta']:+d}`（{pr['cand_wins']}W-{pr['ref_wins']}L） |",
            f"| VL 多模态 | {vl['ref_pass']}/{vl['paired']} | {vl['cand_pass']}/{vl['paired']} | 净 `{vl['net_delta']:+d}`（{vl['cand_wins']}W-{vl['ref_wins']}L） |",
            f"| Three.js (确定性) | {tj['ref_pass']}/{tj['paired']} | {tj['cand_pass']}/{tj['paired']} | 净 `{tj['net_delta']:+d}`（{tj['cand_wins']}W-{tj['ref_wins']}L） |",
            f"| Blender (确定性) | {bl['ref_pass']}/{bl['paired']} | {bl['cand_pass']}/{bl['paired']} | 净 `{bl['net_delta']:+d}`（{bl['cand_wins']}W-{bl['ref_wins']}L） |",
            f"| **3D 总计 (确定性)** | **{t3['ref_pass']}/{t3['paired']}** | **{t3['cand_pass']}/{t3['paired']}** | **净 `{t3['net_delta']:+d}`**（{t3['cand_wins']}W-{t3['ref_wins']}L，sign-test `p={t3['sign_test_p']}`） |",
            f"| MF20 长度截断 / `(no content)` | {mf['ref_length_cuts']} / {mf['ref_no_content_leaks']} | {mf['cand_length_cuts']} / {mf['cand_no_content_leaks']} | 工具触发一致 `{mf.get('tool_trigger_match', '-')}/{mf['paired']}`，空思考 `{mf.get('cand_empty_reasoning', 0)}` |",
        ]
        if js.get("enabled"):
            v3 = js["visual_3d_scoreboard"]
            mfs = js["mf20_scoreboard"]
            lines.extend([
                f"| **3D 视觉盲审 (`{js['model']}`)** | 胜 {v3['ref_win']} | **胜 {v3['cand_win']}**（平 {v3['tie']} / 错 {v3['error']}） | 盲审净胜 **`{v3['cand_win'] - v3['ref_win']:+d}`** |",
                f"| MF20 分歧题盲审 | 胜 {mfs['ref_win']} | 胜 {mfs['cand_win']}（平 {mfs['tie']} / 错 {mfs['error']}） | 分歧题 `{len(js['mf20_items'])}` 道 |",
                "",
                "### 3D 逐题盲审明细",
                "",
                "| Case ID | 确定性 | 盲审胜方 | 票数 | 缺陷归属 / 标签 | 盲审理由 |",
                "|---|---|---|---:|---|---|",
            ])
            det_map = {c["id"]: c for c in tj["cases"] + bl["cases"]}
            for it in js["visual_3d_items"]:
                dc = det_map.get(it["id"], {})
                det_str = f"{'P' if dc.get('ref_ok') else 'F'}→{'P' if dc.get('cand_ok') else 'F'}"
                conf = " ⚠️冲突" if it.get("det_judge_conflict") else ""
                lines.append(
                    f"| `{it['id']}` | `{det_str}` | **{it['winner']}**{conf} | {it.get('votes_valid',0)}/{it.get('votes_requested',0)} | "
                    f"`{it.get('repair_owner','-')}` / `{it.get('cause_tag','-')}` | {(it.get('reason_zh') or '')[:140]} |"
                )
            if js["defect_clusters"]:
                lines.extend(["", "### 候选缺陷聚类", ""])
                for cl in js["defect_clusters"]:
                    lines.append(f"- **`{cl['repair_owner']}` / `{cl['cause_tag']}`**（{cl['count']} 题：`{', '.join(cl['cases'])}`）：{cl['sample_reason_zh']}")
        lines.append("")
        return lines

    out = [
        f"# 训后自动配对评分与多模态盲审报告（`{overall_verdict.upper()}`）",
        "",
        f"- **候选臂**：`{cand_name}` · **Base 对照**：`{base_name}`" + (f" · **Champion 对照**：`{champ_name}`" if champ_name else ""),
        f"- **评测数据源**：`{eval_report_path}`",
        f"- **盲审引擎**：`{provider} / {model_used}` · 总耗时 **`{elapsed_s}s`** · Token 总账：`total={total_usage['total_tokens']:,}`（prompt `{total_usage['prompt_tokens']:,}`，cached `{total_usage['cached_tokens']:,}`，image `{total_usage['image_tokens']:,}`，completion `{total_usage['completion_tokens']:,}`）",
        "- **治理声明**：本报告仅生成机器可审计裁决与提案，**不自动修改 `champions.json` 或自动提交外部榜单平台**。",
        "",
    ]
    out.extend(_pair_section(f"一、vs Base（`{cand_name}` vs `{base_name}`）", vs_base))
    if vs_champ is not None and champ_name:
        out.extend(_pair_section(f"二、vs Champion（`{cand_name}` vs `{champ_name}`）", vs_champ))
    return "\n".join(out) + "\n"


def run_eval_compare(
    *,
    eval_report: Path,
    base_arm: str,
    candidate_arm: str,
    out_dir: Path,
    champion_arm: str | None = None,
    receipt_output: Path | None = None,
    provider: str = "kimi",
    model: str = "",
    workers: int = 8,
    dispute_votes: int = 3,
    enable_judge: bool = True,
    judge_fn_override: Any = None,
) -> tuple[dict[str, Any], int]:
    t0 = time.monotonic()
    reject_symlink_chain(out_dir)
    if receipt_output is not None:
        reject_symlink_chain(receipt_output)
    if not eval_report.is_file():
        raise FileNotFoundError(f"eval_report.json not found: {eval_report}")

    raw_doc = json.loads(eval_report.read_text(encoding="utf-8"))
    arms_map = raw_doc.get("arms") if isinstance(raw_doc, dict) else None
    if not isinstance(arms_map, dict):
        raise ValueError("eval_report.json must contain an 'arms' object")
    for req_arm in (base_arm, candidate_arm) + ((champion_arm,) if champion_arm else ()):
        if req_arm not in arms_map:
            raise ValueError(f"Requested arm {req_arm!r} not found in eval_report.json (available: {sorted(arms_map.keys())})")

    base_url, api_key, eff_model, exp_pfx = ("", "", "disabled", "")
    r_eff = mf_eff = fb_eff = None
    if enable_judge:
        pcfg = JUDGE_PROVIDERS[provider]
        r_eff = pcfg.get("reasoning_effort")
        mf_eff = pcfg.get("mf20_reasoning_effort")
        fb_eff = pcfg.get("fallback_reasoning_effort")
        if judge_fn_override is not None:
            eff_model = (model or pcfg["default_model"]).strip()
            exp_pfx = pcfg["model_prefix"]
            if not eff_model.lower().startswith(exp_pfx):
                raise ValueError(f"Provider/model mismatch: provider={provider!r}, model={eff_model!r}")
        else:
            base_url, api_key, eff_model, exp_pfx = _resolve_provider_creds(provider, model)

    jfn = judge_fn_override or _call_judge_chat_json
    vs_base = _run_pair_evaluation(
        ref_name=base_arm,
        ref_arm=arms_map[base_arm],
        cand_name=candidate_arm,
        cand_arm=arms_map[candidate_arm],
        enable_judge=enable_judge,
        base_url=base_url,
        api_key=api_key,
        model=eff_model,
        expected_prefix=exp_pfx,
        workers=workers,
        dispute_votes=dispute_votes,
        judge_fn=jfn,
        reasoning_effort=r_eff,
        mf20_reasoning_effort=mf_eff,
        fallback_reasoning_effort=fb_eff,
    )
    vs_champ = (
        _run_pair_evaluation(
            ref_name=champion_arm,
            ref_arm=arms_map[champion_arm],
            cand_name=candidate_arm,
            cand_arm=arms_map[candidate_arm],
            enable_judge=enable_judge,
            base_url=base_url,
            api_key=api_key,
            model=eff_model,
            expected_prefix=exp_pfx,
            workers=workers,
            dispute_votes=dispute_votes,
            judge_fn=jfn,
            reasoning_effort=r_eff,
            mf20_reasoning_effort=mf_eff,
            fallback_reasoning_effort=fb_eff,
        )
        if champion_arm and champion_arm != base_arm
        else None
    )

    # Dual-baseline overall verdict
    judge_errors = int((vs_base["judge"].get("visual_3d_scoreboard") or {}).get("error") or 0) + int(
        (vs_base["judge"].get("mf20_scoreboard") or {}).get("error") or 0
    )
    if vs_champ:
        judge_errors += int((vs_champ["judge"].get("visual_3d_scoreboard") or {}).get("error") or 0) + int(
            (vs_champ["judge"].get("mf20_scoreboard") or {}).get("error") or 0
        )

    verdicts = [vs_base["verdict"]] + ([vs_champ["verdict"]] if vs_champ else [])
    if enable_judge and judge_errors > 0:
        overall_verdict, status, exit_code = "incomplete", "incomplete", 3
    elif "reject" in verdicts:
        overall_verdict, status, exit_code = "reject", "rejected", 2
    elif all(v == "pass" for v in verdicts):
        overall_verdict, status, exit_code = "promote_ready", "promote_ready", 0
    else:
        overall_verdict, status, exit_code = "inconclusive", "inconclusive", 4

    total_usage = {k: 0 for k in ("prompt_tokens", "completion_tokens", "cached_tokens", "image_tokens", "total_tokens", "calls")}
    for pair in (vs_base, vs_champ):
        if pair is None:
            continue
        for k in total_usage:
            total_usage[k] += int((pair["judge"].get("usage") or {}).get(k) or 0)

    elapsed_s = round(time.monotonic() - t0, 2)
    out_dir.mkdir(parents=True, exist_ok=True)
    showcase_path = _render_showcase_html(
        out_dir=out_dir,
        cand_name=candidate_arm,
        base_name=base_arm,
        champ_name=champion_arm,
        vs_base=vs_base,
        vs_champ=vs_champ,
        overall_verdict=overall_verdict,
        model_used=eff_model,
    )
    comp_md = _render_comparison_md(
        eval_report_path=eval_report.resolve(),
        cand_name=candidate_arm,
        base_name=base_arm,
        champ_name=champion_arm,
        vs_base=vs_base,
        vs_champ=vs_champ,
        overall_verdict=overall_verdict,
        provider=provider,
        model_used=eff_model,
        total_usage=total_usage,
        elapsed_s=elapsed_s,
    )
    md_path = out_dir / "COMPARISON.md"
    _atomic_write_text(md_path, comp_md)

    paired_doc = sanitize_obj_for_receipt({
        "v": 1,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "eval_report_path": str(eval_report.resolve()),
        "eval_report_sha256": sha256_file(eval_report),
        "base_arm": base_arm,
        "champion_arm": champion_arm,
        "candidate_arm": candidate_arm,
        "provider": provider if enable_judge else None,
        "judge_model": eff_model if enable_judge else None,
        "overall_verdict": overall_verdict,
        "vs_base": {
            "verdict": vs_base["verdict"],
            "verdict_reasons": vs_base["verdict_reasons"],
            "deterministic": vs_base["deterministic_compact"],
            "judge": vs_base["judge"],
        },
        "vs_champion": (
            {
                "verdict": vs_champ["verdict"],
                "verdict_reasons": vs_champ["verdict_reasons"],
                "deterministic": vs_champ["deterministic_compact"],
                "judge": vs_champ["judge"],
            }
            if vs_champ
            else None
        ),
        "token_usage_total": total_usage,
        "elapsed_s": elapsed_s,
    })
    pm_path = out_dir / "paired_metrics.json"
    _atomic_write_text(pm_path, dump_canonical_json(paired_doc))

    receipt = sanitize_obj_for_receipt({
        "v": 1,
        "schema": "eval-compare-receipt-v1",
        "checked_at": datetime.now(timezone.utc).isoformat(),
        "status": status,
        "overall_verdict": overall_verdict,
        "exit_code": exit_code,
        "eval_report_path": str(eval_report.resolve()),
        "eval_report_sha256": sha256_file(eval_report),
        "base_arm": base_arm,
        "champion_arm": champion_arm,
        "candidate_arm": candidate_arm,
        "vs_base_verdict": vs_base["verdict"],
        "vs_champion_verdict": vs_champ["verdict"] if vs_champ else None,
        "provider": provider if enable_judge else None,
        "judge_model": eff_model if enable_judge else None,
        "judge_errors": judge_errors,
        "token_usage_total": total_usage,
        "elapsed_s": elapsed_s,
        "artifacts": {
            "out_dir": str(out_dir.resolve()),
            "comparison_md": str(md_path.resolve()),
            "paired_metrics_json": str(pm_path.resolve()),
            "showcase_html": str(showcase_path.resolve()),
        },
    })
    final_rcpt = receipt_output or (out_dir / "eval_compare_receipt.json")
    _write_immutable_receipt(final_rcpt, receipt)
    return receipt, exit_code


def run_self_test() -> dict[str, Any]:
    """0-network offline self-test covering paired scoring, mock K3.1 vision judge, parity guard, and verdicts."""
    checks: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory(prefix="eval-compare-selftest-") as raw_tmp:
        tmp = Path(raw_tmp)
        # Tiny valid 1x1 PNG
        png_bytes = base64.b64decode(
            "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII="
        )
        b_png = tmp / "base_hero.png"
        c_png = tmp / "cand_hero.png"
        b_png.write_bytes(png_bytes)
        c_png.write_bytes(png_bytes)

        same_cfg = {
            "gpu_model": "H100",
            "vllm_image": "vllm:0.25.1",
            "tp_size": 2,
            "chat_template_sha256": "a" * 64,
            "seed": 42,
            "reasoning_parser": "qwen3",
            "tool_call_parser": "qwen3_coder",
            "serving_contract_sha256": "b" * 64,
        }
        rep = {
            "arms": {
                "base": {
                    "arm": "base",
                    "effective_serving_config": same_cfg,
                    "suite_a_protocol": [{"id": "p1", "ok": True}],
                    "suite_b_vl": [{"id": "v1", "ok": True}],
                    "suite_c_threejs": [{"id": "t1", "ok": False, "hero_png": str(b_png), "non_blank": False}],
                    "suite_d_blender": [{"id": "b1", "ok": True, "render_png": str(b_png), "non_blank": True}],
                    "suite_e_mf20": {"length_cuts": 0, "no_content_leaks": 0},
                },
                "cand_good": {
                    "arm": "cand_good",
                    "effective_serving_config": same_cfg,
                    "suite_a_protocol": [{"id": "p1", "ok": True}],
                    "suite_b_vl": [{"id": "v1", "ok": True}],
                    "suite_c_threejs": [{"id": "t1", "ok": True, "hero_png": str(c_png), "non_blank": True}],
                    "suite_d_blender": [{"id": "b1", "ok": True, "render_png": str(c_png), "non_blank": True}],
                    "suite_e_mf20": {"length_cuts": 0, "no_content_leaks": 0},
                },
                "cand_bad": {
                    "arm": "cand_bad",
                    "effective_serving_config": same_cfg,
                    "suite_a_protocol": [{"id": "p1", "ok": False}],
                    "suite_b_vl": [{"id": "v1", "ok": True}],
                    "suite_c_threejs": [{"id": "t1", "ok": True, "hero_png": str(c_png), "non_blank": True}],
                    "suite_d_blender": [{"id": "b1", "ok": True, "render_png": str(c_png), "non_blank": True}],
                    "suite_e_mf20": {"length_cuts": 0, "no_content_leaks": 0},
                },
                "cand_confounded": {
                    "arm": "cand_confounded",
                    "effective_serving_config": {**same_cfg, "gpu_model": "H800"},
                    "suite_a_protocol": [{"id": "p1", "ok": True}],
                    "suite_b_vl": [{"id": "v1", "ok": True}],
                    "suite_c_threejs": [{"id": "t1", "ok": True, "hero_png": str(c_png), "non_blank": True}],
                    "suite_d_blender": [{"id": "b1", "ok": True, "render_png": str(c_png), "non_blank": True}],
                    "suite_e_mf20": {"length_cuts": 0, "no_content_leaks": 0},
                },
            }
        }
        rep_p = tmp / "eval_report.json"
        rep_p.write_text(json.dumps(rep), encoding="utf-8")

        def fake_judge(_url, _key, _model, messages, **_kw):
            txt = messages[1]["content"][0]["text"]
            # Look at which arm has non_blank=true when the other has non_blank=false
            a_nb = '"non_blank": true' in txt.split("Arm B 运行态事实:")[0]
            b_nb = '"non_blank": true' in txt.split("Arm B 运行态事实:")[1]
            winner = "A" if (a_nb and not b_nb) else ("B" if (b_nb and not a_nb) else "tie")
            return (
                {
                    "winner": winner,
                    "quality_gap": "decisive" if winner != "tie" else "none",
                    "is_real_defect": False,
                    "defect_target": "none",
                    "repair_owner": "none",
                    "cause_tag": "none",
                    "visual_a_zh": "ok" if a_nb else "blank",
                    "visual_b_zh": "ok" if b_nb else "blank",
                    "reason_zh": "clear render beats blank",
                },
                {"response_model": "kimi-k3.1-pro", "usage": {"prompt_tokens": 200, "cached_tokens": 120, "image_tokens": 100, "completion_tokens": 60, "total_tokens": 260}},
                None,
            )

        r_ok, rc_ok = run_eval_compare(
            eval_report=rep_p,
            base_arm="base",
            candidate_arm="cand_good",
            out_dir=tmp / "cmp_good",
            provider="kimi",
            dispute_votes=3,
            judge_fn_override=fake_judge,
        )
        checks.append({
            "name": "promote_ready_with_k31_3vote_and_showcase",
            "passed": rc_ok == 0 and r_ok["overall_verdict"] == "promote_ready" and Path(r_ok["artifacts"]["showcase_html"]).is_file(),
        })

        r_bad, rc_bad = run_eval_compare(
            eval_report=rep_p,
            base_arm="base",
            candidate_arm="cand_bad",
            out_dir=tmp / "cmp_bad",
            enable_judge=False,
        )
        checks.append({"name": "protocol_guardrail_rejects", "passed": rc_bad == 2 and r_bad["overall_verdict"] == "reject"})

        r_cnf, rc_cnf = run_eval_compare(
            eval_report=rep_p,
            base_arm="base",
            candidate_arm="cand_confounded",
            out_dir=tmp / "cmp_cnf",
            enable_judge=False,
        )
        checks.append({"name": "env_confounded_forces_inconclusive", "passed": rc_cnf == 4 and r_cnf["overall_verdict"] == "inconclusive"})

    return {"v": 1, "status": "pass" if all(c["passed"] for c in checks) else "fail", "checks": checks}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--request", type=Path, default=None, help="JSON request object (posttrain-rsi-ops RSI spec).")
    ap.add_argument("--output", type=Path, default=None, help="Immutable canonical eval_compare_receipt.json path.")
    ap.add_argument("--eval-report", type=Path, default=None, help="Path to eval_report.json.")
    ap.add_argument("--base-arm", default="base")
    ap.add_argument("--candidate-arm", default="")
    ap.add_argument("--champion-arm", default="")
    ap.add_argument("--out-dir", type=Path, default=None)
    ap.add_argument("--provider", choices=sorted(JUDGE_PROVIDERS.keys()), default="kimi", help="Judge API pool (default kimi).")
    ap.add_argument("--model", default="", help="Optional model override (defaults by --provider).")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--dispute-votes", type=int, choices=[1, 3], default=3)
    ap.add_argument("--no-judge", action="store_true", help="0-token deterministic paired scoring only.")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args(argv)

    try:
        if args.self_test:
            res = run_self_test()
            print(json.dumps(res, ensure_ascii=False, separators=(",", ":")))
            return 0 if res["status"] == "pass" else 1

        req: dict[str, Any] = {}
        if args.request is not None:
            parsed = json.loads(args.request.read_text(encoding="utf-8"))
            if not isinstance(parsed, dict):
                raise ValueError("request must be a JSON object")
            req = parsed

        er_val = args.eval_report or (Path(req["eval_report"]) if req.get("eval_report") else None)
        out_val = args.out_dir or (Path(req["out_dir"]) if req.get("out_dir") else None)
        cand_val = str(args.candidate_arm or req.get("candidate_arm") or "").strip()
        if er_val is None or out_val is None or not cand_val:
            raise ValueError("eval_report, candidate_arm, and out_dir are required")

        champ_val = str(args.champion_arm or req.get("champion_arm") or "").strip() or None
        receipt, rc = run_eval_compare(
            eval_report=er_val,
            base_arm=str(req.get("base_arm") or args.base_arm),
            candidate_arm=cand_val,
            champion_arm=champ_val,
            out_dir=out_val,
            receipt_output=args.output,
            provider=str(req.get("provider") or args.provider),
            model=str(req.get("model") or args.model),
            workers=int(req.get("workers") or args.workers),
            dispute_votes=int(req.get("dispute_votes") or args.dispute_votes),
            enable_judge=not bool(req.get("no_judge") or args.no_judge),
        )
        print(json.dumps(receipt, ensure_ascii=False, separators=(",", ":")))
        return rc
    except (OSError, ValueError, RuntimeError, json.JSONDecodeError) as exc:
        print(json.dumps({"status": "EVAL_COMPARE_ERROR", "error": f"{type(exc).__name__}: {exc}"}, ensure_ascii=False), file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
