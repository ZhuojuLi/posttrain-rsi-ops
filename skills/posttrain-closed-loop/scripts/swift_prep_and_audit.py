#!/usr/bin/env python3
"""Safe Thinking-SFT Normalizer & Pre-Flight Loss-Mask / Lineage Auditor (`ms-swift` & OpenAI).

Zero required external dependencies (pure Python 3.10+ stdlib; optional HuggingFace
`--tokenizer-dir` enables exact BPE token counting, `tool_calls` chat-template rendering,
and terminal `<|im_end|>` template verification).

Explicitly fixes ALL 3 empirical landmines from legacy SFT preprocessing pipelines:
  1. Never silently wipes `<think>` at 2,048 tokens!
     - Uses a safe high ceiling (`--max-thinking-tokens`, default `65536`, e.g. `49152`–`65536`).
     - Overlong thinking traces trigger an explicit policy (`--overlong-policy {error,drop,flag}`,
       default `error`) instead of silently overwriting `<think>\\n\\n</think>` with `loss=False`.
     - Empty `<think></think>` inputs in Thinking-SFT mode raise/drop explicitly instead of leaking in.
  2. Safe `tools` & `tool_calls` normalization:
     - Uses `item.get("tools") or []` (never crashes with `KeyError: 'tools'`).
     - Normalizes stringified `tool_calls[*].function.arguments` into dicts (repairing bare LaTeX
       backslashes if needed) and serializes `tools` cleanly as `"[]"` or JSON string.
  3. Explicit Guard AGAINST Bare-Short-Answer PPL Downweighting:
     - `--reduce-high-ppl-weight` is OFF by default (`False`).
     - Even if enabled, blocks PPL loss-downweighting on short/boxed STEM answers (`<= 32` est tokens
       or containing `\\boxed{}`) unless `ppl_includes_thinking=True` or
       `--allow-bare-short-ppl-downweight` is forced—preventing the empirical catastrophe where
       `max_ppl=2.0` on bare answers penalized 50.6% of `5/5/5/5/5` STEM items and 95.2% of short answers.
     - Never applies answer-only PPL downweighting to `reasoning_content`.

Additional Pre-Flight Guarantees:
  - Unicode `NFC` normalization across all text fields (`E\\u0303` -> `\\u1ebc`), logging normalized count.
  - End-to-end deterministic `uuid` lineage preservation (`0` duplicate UUIDs).
  - Injects `chat_template_kwargs: {"reasoning_effort": "xhigh"}` (`xhigh|medium|low|no`).
  - Asserts `0` exact prompt SHA256 overlap and `0` exact answer SHA256 overlap between `train` and `val`.

CLI:
  python3 swift_prep_and_audit.py prep \\
    --input raw_openai.jsonl --output train.ready.jsonl \\
    --val-input raw_val.jsonl --val-output val.ready.jsonl \\
    --reasoning-effort xhigh --max-thinking-tokens 65536 --report prep_audit.json

  python3 swift_prep_and_audit.py audit \\
    --train train.ready.jsonl --val val.ready.jsonl
"""

from __future__ import annotations

import argparse
import base64
import binascii
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import re
import sys
import unicodedata
from typing import Any
import uuid

DEFAULT_SYSTEM_PROMPT = "You are a helpful assistant."
USER_MESSAGE_SEPARATOR = "<|im_end|>\n<|im_start|>user\n"
IMAGE_DATA_URI_RE = re.compile(r"^data:image/[a-zA-Z0-9][a-zA-Z0-9.+-]*;base64,")
EMPTY_THINK_RE = re.compile(r"^<think>\s*</think>\s*$", re.I | re.S)
THINK_TAG_RE = re.compile(r"</?think>", re.I)
PREP_UUID_NS = uuid.UUID("3c8f1a54-7b2e-5d91-8a1c-4e6b92f0d3a1")


class SFTPrepValidationError(ValueError):
    """Raised when an SFT record violates Thinking-SFT structural or safety invariants."""


def _is_finite_num(val: Any) -> bool:
    return (type(val) is int) or (type(val) is float and math.isfinite(val))


def nfc_normalize_obj(obj: Any) -> tuple[Any, bool]:
    """Recursively apply Unicode NFC normalization to all strings, returning `(normalized, changed)`."""
    if isinstance(obj, str):
        norm = unicodedata.normalize("NFC", obj)
        return norm, (norm != obj)
    if isinstance(obj, list):
        changed = False
        out_list = []
        for el in obj:
            nel, c = nfc_normalize_obj(el)
            changed = changed or c
            out_list.append(nel)
        return out_list, changed
    if isinstance(obj, dict):
        changed = False
        out_dict = {}
        for k, v in obj.items():
            nk, ck = nfc_normalize_obj(k)
            nv, cv = nfc_normalize_obj(v)
            changed = changed or ck or cv
            out_dict[nk] = nv
        return out_dict, changed
    return obj, False


def estimate_tokens(text: str, tokenizer: Any = None) -> int:
    """Return exact BPE token length if `tokenizer` is loaded, else conservative char/word estimate."""
    if not text:
        return 0
    if tokenizer is not None:
        return len(tokenizer.encode(text, add_special_tokens=False))
    # Conservative stdlib heuristic (~3.2 ASCII chars/tok + 1 tok per CJK/math symbol)
    cjk = sum(1 for ch in text if "\u4e00" <= ch <= "\u9fff")
    non_cjk_len = len(text) - cjk
    ws_words = len(text.split())
    return max(ws_words, cjk + int(math.ceil(non_cjk_len / 3.2)))


def ensure_record_uuid(record: dict[str, Any], line_no: int = 0) -> str:
    uid = record.get("uuid")
    if isinstance(uid, str) and uid.strip():
        return uid.strip()
    raw_id = str(record.get("id") or f"line_{line_no}")
    msgs_str = json.dumps(record.get("messages") or [], sort_keys=True, ensure_ascii=False)
    h16 = hashlib.sha256(msgs_str.encode("utf-8")).hexdigest()[:16]
    generated = str(uuid.uuid5(PREP_UUID_NS, f"{raw_id}:{h16}"))
    record["uuid"] = generated
    return generated


def safe_parse_tools(record: dict[str, Any]) -> tuple[list[Any], str]:
    """Safely extract `tools` without ever raising `KeyError: 'tools'`."""
    raw = record.get("tools")
    if raw is None or raw == "":
        return [], "[]"
    if isinstance(raw, str):
        stripped = raw.strip()
        if not stripped:
            return [], "[]"
        parsed = json.loads(stripped)
        if not isinstance(parsed, list):
            raise SFTPrepValidationError("`tools` JSON string must decode to a list")
        return parsed, json.dumps(parsed, ensure_ascii=False)
    if isinstance(raw, list):
        return raw, json.dumps(raw, ensure_ascii=False)
    raise SFTPrepValidationError(f"Unsupported `tools` field type: {type(raw).__name__}")


def normalize_tool_calls_in_msg(message: dict[str, Any]) -> dict[str, Any]:
    if not message.get("tool_calls"):
        return message
    msg = dict(message)
    norm_calls = []
    for tc in msg["tool_calls"]:
        tc_copy = dict(tc)
        if isinstance(tc_copy.get("function"), dict):
            fn = dict(tc_copy["function"])
            args = fn.get("arguments")
            if isinstance(args, str):
                try:
                    fn["arguments"] = json.loads(args)
                except json.JSONDecodeError:
                    fixed = re.sub(r'\\(?!["\\/bfnrtu])', r"\\\\", args)
                    try:
                        fn["arguments"] = json.loads(fixed)
                    except json.JSONDecodeError as exc:
                        raise SFTPrepValidationError(f"Malformed tool_call arguments JSON: {args[:120]}") from exc
            elif args is None:
                fn["arguments"] = {}
            elif not isinstance(args, dict):
                raise SFTPrepValidationError(f"Unexpected tool_call arguments type: {type(args).__name__}")
            tc_copy["function"] = fn
        norm_calls.append(tc_copy)
    msg["tool_calls"] = norm_calls
    return msg


def render_tool_calls_text(tool_calls: list[dict[str, Any]], tokenizer: Any = None) -> str:
    """Render normalized `tool_calls` using tokenizer template if available, else canonical `<tool_call>` XML."""
    if tokenizer is not None and hasattr(tokenizer, "apply_chat_template"):
        placeholder = {"role": "user", "content": "Tool call rendering"}
        msg = {"role": "assistant", "content": "", "tool_calls": tool_calls}
        rendered = tokenizer.apply_chat_template([placeholder, msg], tokenize=False, add_generation_prompt=False)
        prefix = "<|im_start|>assistant\n"
        suffix = "<|im_end|>\n"
        _, marker, assistant = rendered.partition(prefix)
        if marker and assistant.endswith(suffix):
            cleaned = re.sub(r"^<think>\s*</think>\s*", "", assistant[: -len(suffix)])
            return cleaned.strip("\n")

    blocks: list[str] = []
    for tc in tool_calls:
        fn = tc.get("function") or {}
        payload = {"name": fn.get("name", ""), "arguments": fn.get("arguments", {})}
        blocks.append(f"<tool_call>\n{json.dumps(payload, ensure_ascii=False)}\n</tool_call>")
    return "\n".join(blocks)


def validate_message_content(messages: list[dict[str, Any]], *, check_image_base64: bool = True) -> None:
    if not isinstance(messages, list) or not messages:
        raise SFTPrepValidationError("`messages` must be a non-empty list")
    for idx, msg in enumerate(messages):
        if not isinstance(msg, dict):
            raise SFTPrepValidationError(f"messages[{idx}] must be a dict")
        role = msg.get("role")
        if role not in {"system", "user", "assistant", "tool"}:
            raise SFTPrepValidationError(f"messages[{idx}].role invalid: {role!r}")
        content = msg.get("content")
        if isinstance(content, str) or (role == "assistant" and (content is None or msg.get("tool_calls"))):
            continue
        if role == "user" and isinstance(content, list) and content:
            for p_idx, part in enumerate(content):
                if not isinstance(part, dict):
                    raise SFTPrepValidationError(f"messages[{idx}].content[{p_idx}] must be a dict")
                ptype = part.get("type")
                if ptype in ("text", "input_text") and isinstance(part.get("text"), str):
                    continue
                if ptype == "image_url":
                    iurl = part.get("image_url")
                    url = iurl.get("url") if isinstance(iurl, dict) else None
                    if not isinstance(url, str) or not url.strip():
                        raise SFTPrepValidationError(f"messages[{idx}].content[{p_idx}] missing image_url.url")
                    if check_image_base64 and url.startswith("data:"):
                        m = IMAGE_DATA_URI_RE.match(url)
                        if m is None or m.end() == len(url):
                            raise SFTPrepValidationError(f"messages[{idx}].content[{p_idx}] invalid image data URI")
                        try:
                            base64.b64decode(url[m.end() :], validate=True)
                        except (binascii.Error, ValueError) as exc:
                            raise SFTPrepValidationError(
                                f"messages[{idx}].content[{p_idx}] corrupted Base64 payload"
                            ) from exc
                    continue
                raise SFTPrepValidationError(f"messages[{idx}].content[{p_idx}] unsupported part type: {ptype!r}")
            continue
        raise SFTPrepValidationError(f"messages[{idx}].content has invalid type for role={role!r}")


def _merge_user_tool_group(group: list[dict[str, Any]]) -> dict[str, Any]:
    if len(group) == 1:
        msg = group[0]
        if msg["role"] == "tool":
            return {"role": "user", "content": f"<tool_response>\n{msg['content']}\n</tool_response>"}
        return {"role": "user", "content": msg["content"]}

    parts: list[Any] = []
    for msg in group:
        c = msg["content"]
        if msg["role"] == "tool":
            parts.append(f"<tool_response>\n{c}\n</tool_response>")
        else:
            parts.append(c)

    if not any(isinstance(p, list) for p in parts):
        return {"role": "user", "content": USER_MESSAGE_SEPARATOR.join(str(p) for p in parts)}

    merged_blocks: list[dict[str, Any]] = []
    for idx, p in enumerate(parts):
        if idx > 0:
            merged_blocks.append({"type": "text", "text": USER_MESSAGE_SEPARATOR})
        if isinstance(p, list):
            merged_blocks.extend(p)
        else:
            merged_blocks.append({"type": "text", "text": str(p)})
    return {"role": "user", "content": merged_blocks}


def _split_assistant_turn(
    msg: dict[str, Any],
    *,
    tokenizer: Any = None,
) -> tuple[str, str, str]:
    """Return `(thought_inner_text, visible_content, tool_calls_text)`."""
    raw_content = str(msg.get("content") or "")
    has_rc_key = "reasoning_content" in msg and msg["reasoning_content"] is not None
    rc_val = str(msg.get("reasoning_content") or "").strip() if has_rc_key else ""

    thought = ""
    visible = raw_content
    inline_tool_calls = ""

    if raw_content.lstrip().startswith("<think>"):
        s = raw_content.lstrip()
        end_tag = "</think>"
        end_pos = s.find(end_tag)
        if end_pos == -1:
            raise SFTPrepValidationError("Unclosed `<think>` tag in assistant content")
        thought = s[len("<think>") : end_pos].strip()
        rest = s[end_pos + len(end_tag) :]
        tc_pos = rest.find("<tool_call>")
        if tc_pos != -1:
            visible = rest[:tc_pos].strip("\n")
            inline_tool_calls = rest[tc_pos:].strip("\n")
        else:
            visible = rest.strip("\n")
    elif has_rc_key:
        thought = rc_val
        visible = raw_content.strip("\n")

    if THINK_TAG_RE.search(thought):
        raise SFTPrepValidationError("Nested or stray `<think>`/`</think>` tag inside reasoning_content")
    if THINK_TAG_RE.search(visible):
        raise SFTPrepValidationError("Stray `<think>`/`</think>` tag leaked into visible assistant content")

    rendered_tc = inline_tool_calls
    if msg.get("tool_calls"):
        norm_msg = normalize_tool_calls_in_msg(msg)
        tc_txt = render_tool_calls_text(norm_msg["tool_calls"], tokenizer=tokenizer)
        rendered_tc = f"{rendered_tc}\n{tc_txt}".strip() if rendered_tc else tc_txt

    return thought, visible, rendered_tc


def prepare_single_record(
    raw_record: dict[str, Any],
    *,
    line_no: int = 0,
    default_system: str = DEFAULT_SYSTEM_PROMPT,
    disable_think: bool = False,
    max_thinking_tokens: int = 65536,
    overlong_policy: str = "error",
    empty_thinking_policy: str = "error",
    reasoning_effort: str = "xhigh",
    thinking_loss_scale: float = 0.5,
    content_loss_scale: float = 1.0,
    tool_loss_scale: float = 2.0,
    assistant_format: str = "swift_segments",
    reduce_high_ppl_weight: bool = False,
    max_ppl: float = 2.0,
    reduction_factor: float = 0.3,
    min_tokens_for_ppl_downweight: int = 32,
    allow_bare_short_ppl_downweight: bool = False,
    tokenizer: Any = None,
) -> tuple[dict[str, Any] | None, dict[str, Any]]:
    """Normalize & validate one OpenAI/Thinking-SFT record into safe `ms-swift` training format."""
    if max_thinking_tokens < 4096 and not disable_think:
        raise ValueError(
            f"Unsafe max_thinking_tokens={max_thinking_tokens} (<4096) in Thinking-SFT mode! "
            "Empirically proven to destroy STEM/SciCode/HLE chains (use >=49152 or --disable-think)."
        )
    if reasoning_effort not in ("no", "low", "medium", "xhigh"):
        raise ValueError(f"Invalid reasoning_effort={reasoning_effort!r}; expected xhigh|medium|low|no")
    if overlong_policy not in ("error", "drop", "flag"):
        raise ValueError(f"Invalid overlong_policy={overlong_policy!r}; expected error|drop|flag")
    if empty_thinking_policy not in ("error", "drop"):
        raise ValueError(f"Invalid empty_thinking_policy={empty_thinking_policy!r}; expected error|drop")

    rec, nfc_changed = nfc_normalize_obj(dict(raw_record))
    uid = ensure_record_uuid(rec, line_no=line_no)
    parsed_tools, tools_json = safe_parse_tools(rec)

    raw_msgs = rec.get("messages")
    validate_message_content(raw_msgs)

    # 1. Ensure system message at index 0
    msgs = [dict(m) for m in raw_msgs]
    out_msgs: list[dict[str, Any]] = []
    if msgs[0]["role"] == "system":
        out_msgs.append({"role": "system", "content": msgs[0]["content"]})
        rem = msgs[1:]
    else:
        out_msgs.append({"role": "system", "content": default_system})
        rem = msgs

    # Trim trailing non-assistant messages
    while rem and rem[-1]["role"] != "assistant":
        rem.pop()
    if not rem:
        raise SFTPrepValidationError(f"{uid}: No assistant turn found in messages")

    diag: dict[str, Any] = {
        "uuid": uid,
        "nfc_changed": nfc_changed,
        "thinking_tokens": 0,
        "answer_tokens": 0,
        "overlong_thinking": False,
        "ppl_short_answer_guard_blocked": 0,
        "ppl_downweighted_segments": 0,
    }

    i = 0
    while i < len(rem):
        role = rem[i]["role"]
        if role == "system":
            raise SFTPrepValidationError(f"{uid}: Unexpected mid-conversation system message at turn {i + 1}")
        if role in ("user", "tool"):
            grp = [rem[i]]
            j = i + 1
            while j < len(rem) and rem[j]["role"] in ("user", "tool"):
                grp.append(rem[j])
                j += 1
            out_msgs.append(_merge_user_tool_group(grp))
            i = j
            continue

        # Assistant turn
        asst = rem[i]
        thought, visible, tc_text = _split_assistant_turn(asst, tokenizer=tokenizer)
        if not visible.strip() and not tc_text.strip():
            raise SFTPrepValidationError(f"{uid}: Empty visible content and no tool_calls in assistant turn")

        if disable_think:
            think_block = "<think>\n\n</think>"
            think_loss = False
            think_scale = 0.0
            t_toks = 0
        else:
            if not thought.strip():
                if empty_thinking_policy == "drop":
                    return None, {**diag, "dropped_reason": "empty_thinking"}
                raise SFTPrepValidationError(
                    f"{uid}: Empty `<think>` / `reasoning_content` in Thinking-SFT mode (refusing silent empty think)"
                )
            think_block = f"<think>\n{thought}\n</think>"
            t_toks = estimate_tokens(think_block, tokenizer=tokenizer)
            diag["thinking_tokens"] += t_toks
            if t_toks > max_thinking_tokens:
                diag["overlong_thinking"] = True
                if overlong_policy == "drop":
                    return None, {**diag, "dropped_reason": f"overlong_thinking:{t_toks}>{max_thinking_tokens}"}
                if overlong_policy == "error":
                    raise SFTPrepValidationError(
                        f"{uid}: thinking tokens ({t_toks}) > max_thinking_tokens ({max_thinking_tokens}); "
                        "refusing to silently wipe `<think>`!"
                    )
            think_loss = True
            think_scale = thinking_loss_scale

        a_toks = estimate_tokens(visible, tokenizer=tokenizer)
        diag["answer_tokens"] += a_toks

        # Explicit guard AGAINST bare-short-answer PPL downweighting
        eff_content_scale = content_loss_scale
        ppl_val = asst.get("ppl", rec.get("ppl"))
        ppl_with_think = bool(asst.get("ppl_includes_thinking") or rec.get("ppl_includes_thinking"))
        if reduce_high_ppl_weight and _is_finite_num(ppl_val) and float(ppl_val) > max_ppl:
            is_short_or_boxed = (a_toks <= min_tokens_for_ppl_downweight) or ("\\boxed{" in visible)
            if is_short_or_boxed and not ppl_with_think and not allow_bare_short_ppl_downweight:
                diag["ppl_short_answer_guard_blocked"] += 1
                raise SFTPrepValidationError(
                    f"{uid}: Blocked bare-short-answer PPL downweighting (ppl={ppl_val}, answer_tokens={a_toks}). "
                    "Bare-answer PPL strongly anti-correlates with length (Spearman=-0.707) and penalizes 95% of short STEM answers!"
                )
            eff_content_scale = round(content_loss_scale * reduction_factor, 6)
            diag["ppl_downweighted_segments"] += 1

        if assistant_format == "unified":
            joined_body = visible if not tc_text else (f"{visible}\n{tc_text}".strip() if visible else tc_text)
            out_msgs.append({
                "role": "assistant",
                "content": f"{think_block}\n\n{joined_body}",
                "loss": True,
                "loss_scale": eff_content_scale,
            })
        else:
            out_msgs.append({
                "role": "assistant",
                "content": think_block,
                "loss": think_loss,
                "loss_scale": think_scale,
            })
            if visible:
                out_msgs.append({
                    "role": "assistant",
                    "content": visible,
                    "loss": True,
                    "loss_scale": eff_content_scale,
                })
            if tc_text:
                out_msgs.append({
                    "role": "assistant",
                    "content": tc_text,
                    "loss": True,
                    "loss_scale": tool_loss_scale,
                })

        # If consecutive assistant turns appear in raw data, insert empty user-wrapped tool separator
        if i + 1 < len(rem) and rem[i + 1]["role"] == "assistant":
            out_msgs.append({"role": "user", "content": "<tool_response>\n\n</tool_response>"})
        i += 1

    ready_row: dict[str, Any] = {
        "uuid": uid,
        "tools": tools_json,
        "messages": out_msgs,
    }
    if reasoning_effort != "no":
        ready_row["chat_template_kwargs"] = {"reasoning_effort": reasoning_effort}
    if rec.get("images"):
        ready_row["images"] = rec["images"]
    if parsed_tools:
        ready_row["scene"] = "agentic_tool_call"
    return ready_row, diag


# ---------------------------------------------------------------------------
# Pre-Flight Split & Token/Loss-Mask Auditor
# ---------------------------------------------------------------------------
def _extract_user_and_answer_hashes(ready_row: dict[str, Any]) -> tuple[str, str]:
    msgs = ready_row.get("messages") or []
    user_parts: list[str] = []
    ans_parts: list[str] = []
    for m in msgs:
        if m.get("role") == "user":
            c = m.get("content")
            if isinstance(c, str):
                user_parts.append(c.strip())
            elif isinstance(c, list):
                user_parts.extend(
                    b.get("text", "").strip() for b in c if isinstance(b, dict) and isinstance(b.get("text"), str)
                )
        elif m.get("role") == "assistant":
            c = str(m.get("content") or "").strip()
            if c.startswith("<think>") and "</think>" in c:
                after = c.split("</think>", 1)[1].strip()
                if after:
                    ans_parts.append(after)
            else:
                ans_parts.append(c)
    p_sha = hashlib.sha256("\n".join(user_parts).encode("utf-8")).hexdigest()
    a_sha = hashlib.sha256("\n".join(ans_parts).encode("utf-8")).hexdigest()
    return p_sha, a_sha


def audit_ready_records(
    records: list[dict[str, Any]],
    *,
    split_name: str = "train",
    disable_think: bool = False,
    max_total_tokens: int = 65536,
    tokenizer: Any = None,
) -> dict[str, Any]:
    """Audit normalized ready-to-train records for UUID uniqueness, NFC, non-empty think, and loss-scale contiguity."""
    uuids: set[str] = set()
    prompt_hashes: set[str] = set()
    answer_hashes: set[str] = set()
    total_lengths: list[int] = []
    think_lengths: list[int] = []
    nfc_violations = 0
    template_checks = 0

    for idx, row in enumerate(records):
        uid = row.get("uuid")
        if not isinstance(uid, str) or not uid.strip():
            raise SFTPrepValidationError(f"{split_name}[{idx}]: missing `uuid`")
        if uid in uuids:
            raise SFTPrepValidationError(f"{split_name}[{idx}]: duplicate UUID {uid}")
        uuids.add(uid)

        _, had_non_nfc = nfc_normalize_obj(row)
        if had_non_nfc:
            nfc_violations += 1
            raise SFTPrepValidationError(f"{split_name}[{idx}] ({uid}): contains unnormalized non-NFC Unicode")

        msgs = row.get("messages")
        if not isinstance(msgs, list) or len(msgs) < 3 or msgs[0].get("role") != "system":
            raise SFTPrepValidationError(f"{split_name}[{idx}] ({uid}): invalid message skeleton")

        # Validate turn pairing & contiguous assistant segments (`think` followed by `content`/`tool_calls`)
        pos = 1
        row_think_toks = 0
        row_total_toks = estimate_tokens(str(msgs[0].get("content") or ""), tokenizer=tokenizer)
        while pos < len(msgs):
            if msgs[pos].get("role") != "user":
                raise SFTPrepValidationError(f"{split_name}[{idx}] ({uid}): expected `user` at messages[{pos}]")
            u_c = msgs[pos].get("content")
            u_txt = u_c if isinstance(u_c, str) else json.dumps(u_c, ensure_ascii=False)
            row_total_toks += estimate_tokens(u_txt, tokenizer=tokenizer)
            pos += 1

            asst_group: list[dict[str, Any]] = []
            while pos < len(msgs) and msgs[pos].get("role") == "assistant":
                asst_group.append(msgs[pos])
                pos += 1
            if not asst_group:
                raise SFTPrepValidationError(f"{split_name}[{idx}] ({uid}): user turn not followed by assistant")

            first_c = str(asst_group[0].get("content") or "")
            if not first_c.startswith("<think>") or "</think>" not in first_c:
                raise SFTPrepValidationError(f"{split_name}[{idx}] ({uid}): assistant group missing leading `<think>`")

            if not disable_think:
                if EMPTY_THINK_RE.match(first_c):
                    raise SFTPrepValidationError(
                        f"{split_name}[{idx}] ({uid}): empty `<think></think>` detected in Thinking-SFT dataset!"
                    )
                if asst_group[0].get("loss") is False or float(asst_group[0].get("loss_scale", 0.0)) <= 0.0:
                    raise SFTPrepValidationError(
                        f"{split_name}[{idx}] ({uid}): thinking block has loss disabled (`loss=False` / `loss_scale=0`)"
                    )

            row_think_toks += estimate_tokens(first_c, tokenizer=tokenizer)
            for seg_idx, seg in enumerate(asst_group):
                sc_txt = str(seg.get("content") or "")
                row_total_toks += estimate_tokens(sc_txt, tokenizer=tokenizer)
                if seg_idx > 0 and THINK_TAG_RE.search(sc_txt):
                    raise SFTPrepValidationError(
                        f"{split_name}[{idx}] ({uid}): leaked `<think>` tag in visible segment {seg_idx}"
                    )

            if len(asst_group) == 1:
                after_think = first_c.split("</think>", 1)[1].strip()
                if not after_think:
                    raise SFTPrepValidationError(f"{split_name}[{idx}] ({uid}): missing visible answer after `</think>`")
            else:
                if not any(str(s.get("content") or "").strip() for s in asst_group[1:]):
                    raise SFTPrepValidationError(f"{split_name}[{idx}] ({uid}): empty visible assistant segments")

        if row_total_toks > max_total_tokens:
            raise SFTPrepValidationError(
                f"{split_name}[{idx}] ({uid}): total tokens ({row_total_toks}) > max_total_tokens ({max_total_tokens})"
            )

        # Optional real HF chat-template verification on unified view
        if tokenizer is not None and hasattr(tokenizer, "apply_chat_template") and idx < 64:
            # Build standard OpenAI view to confirm template renders `<think>` and terminal `<|im_end|>`
            rendered_check_msgs: list[dict[str, Any]] = []
            k_pos = 0
            while k_pos < len(msgs):
                if msgs[k_pos]["role"] != "assistant":
                    rendered_check_msgs.append({"role": msgs[k_pos]["role"], "content": msgs[k_pos]["content"]})
                    k_pos += 1
                else:
                    merged_asst = "\n\n".join(
                        str(msgs[m_i]["content"])
                        for m_i in range(k_pos, len(msgs))
                        if msgs[m_i]["role"] == "assistant"
                    )
                    # Collect only contiguous assistant group
                    grp_end = k_pos
                    parts_a = []
                    while grp_end < len(msgs) and msgs[grp_end]["role"] == "assistant":
                        parts_a.append(str(msgs[grp_end]["content"]))
                        grp_end += 1
                    merged_asst = "\n\n".join(parts_a)
                    rendered_check_msgs.append({"role": "assistant", "content": merged_asst})
                    k_pos = grp_end
            ct_kwargs = row.get("chat_template_kwargs") or {}
            rendered_str = tokenizer.apply_chat_template(
                rendered_check_msgs,
                tokenize=False,
                add_generation_prompt=False,
                **ct_kwargs,
            )
            if "<think>" not in rendered_str or "</think>" not in rendered_str:
                raise SFTPrepValidationError(f"{split_name}[{idx}] ({uid}): tokenizer template stripped `<think>`")
            template_checks += 1

        p_sha, a_sha = _extract_user_and_answer_hashes(row)
        prompt_hashes.add(p_sha)
        answer_hashes.add(a_sha)
        total_lengths.append(row_total_toks)
        think_lengths.append(row_think_toks)

    total_lengths.sort()
    think_lengths.sort()
    n = len(records)
    return {
        "split": split_name,
        "rows": n,
        "unique_uuids": len(uuids),
        "unique_prompts": len(prompt_hashes),
        "unique_answers": len(answer_hashes),
        "nfc_violations": nfc_violations,
        "template_verified_rows": template_checks,
        "token_stats": {
            "min_total": total_lengths[0] if n else 0,
            "p50_total": total_lengths[n // 2] if n else 0,
            "p95_total": total_lengths[min(n - 1, int(n * 0.95))] if n else 0,
            "max_total": total_lengths[-1] if n else 0,
            "p50_thinking": think_lengths[n // 2] if n else 0,
            "max_thinking": think_lengths[-1] if n else 0,
        },
        "_uuids": uuids,
        "_prompt_hashes": prompt_hashes,
        "_answer_hashes": answer_hashes,
    }


def audit_train_val_splits(
    train_records: list[dict[str, Any]],
    val_records: list[dict[str, Any]] | None = None,
    *,
    disable_think: bool = False,
    max_total_tokens: int = 65536,
    tokenizer: Any = None,
) -> dict[str, Any]:
    """Run full pre-flight audit on `train` (and optional `val`), enforcing 0 UUID/prompt/answer overlap."""
    tr_rep = audit_ready_records(
        train_records,
        split_name="train",
        disable_think=disable_think,
        max_total_tokens=max_total_tokens,
        tokenizer=tokenizer,
    )
    overlap = {"uuid": 0, "prompt_sha256": 0, "answer_sha256": 0}
    val_clean_rep = None

    if val_records is not None:
        va_rep = audit_ready_records(
            val_records,
            split_name="validation",
            disable_think=disable_think,
            max_total_tokens=max_total_tokens,
            tokenizer=tokenizer,
        )
        overlap = {
            "uuid": len(tr_rep["_uuids"] & va_rep["_uuids"]),
            "prompt_sha256": len(tr_rep["_prompt_hashes"] & va_rep["_prompt_hashes"]),
            "answer_sha256": len(tr_rep["_answer_hashes"] & va_rep["_answer_hashes"]),
        }
        if any(overlap.values()):
            raise SFTPrepValidationError(f"Exact train/validation leakage detected: {overlap}")
        val_clean_rep = {k: v for k, v in va_rep.items() if not k.startswith("_")}

    train_clean_rep = {k: v for k, v in tr_rep.items() if not k.startswith("_")}
    return {
        "status": "PASS",
        "max_total_tokens": max_total_tokens,
        "train_validation_overlap": overlap,
        "train": train_clean_rep,
        "validation": val_clean_rep,
    }


def _load_optional_tokenizer(tokenizer_dir: str | None) -> Any:
    if not tokenizer_dir:
        return None
    from transformers import AutoTokenizer  # type: ignore

    return AutoTokenizer.from_pretrained(tokenizer_dir, trust_remote_code=True)


def _process_jsonl_file(
    input_path: Path,
    *,
    args: argparse.Namespace,
    tokenizer: Any,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    raw_lines = [ln for ln in input_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    ready: list[dict[str, Any]] = []
    dropped: list[dict[str, Any]] = []
    nfc_fixed = 0
    overlong_flagged: list[str] = []

    for line_no, ln in enumerate(raw_lines, start=1):
        rec = json.loads(ln)
        out_row, diag = prepare_single_record(
            rec,
            line_no=line_no,
            default_system=args.default_system,
            disable_think=args.disable_think,
            max_thinking_tokens=args.max_thinking_tokens,
            overlong_policy=args.overlong_policy,
            empty_thinking_policy=args.empty_thinking_policy,
            reasoning_effort=args.reasoning_effort,
            thinking_loss_scale=args.thinking_loss_scale,
            content_loss_scale=args.content_loss_scale,
            tool_loss_scale=args.tool_loss_scale,
            assistant_format=args.assistant_format,
            reduce_high_ppl_weight=args.reduce_high_ppl_weight,
            max_ppl=args.max_ppl,
            reduction_factor=args.reduction_factor,
            min_tokens_for_ppl_downweight=args.min_tokens_for_ppl_downweight,
            allow_bare_short_ppl_downweight=args.allow_bare_short_ppl_downweight,
            tokenizer=tokenizer,
        )
        if diag.get("nfc_changed"):
            nfc_fixed += 1
        if diag.get("overlong_thinking") and out_row is not None:
            overlong_flagged.append(diag["uuid"])
        if out_row is None:
            dropped.append({"uuid": diag["uuid"], "reason": diag.get("dropped_reason", "dropped")})
        else:
            ready.append(out_row)

    stats = {
        "input_rows": len(raw_lines),
        "kept_rows": len(ready),
        "dropped_rows": len(dropped),
        "dropped_details": dropped,
        "nfc_normalized_rows": nfc_fixed,
        "overlong_flagged_uuids": overlong_flagged,
    }
    return ready, stats


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="Safe Thinking-SFT normalizer & pre-flight auditor (`ms-swift` & OpenAI format)."
    )
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_prep = sub.add_parser("prep", help="Normalize OpenAI JSONL into Thinking-SFT ready JSONL + run pre-flight audit")
    p_prep.add_argument("--input", type=Path, required=True, help="Input train OpenAI JSONL")
    p_prep.add_argument("--output", type=Path, required=True, help="Output ready train JSONL")
    p_prep.add_argument("--val-input", type=Path, default=None, help="Optional input validation OpenAI JSONL")
    p_prep.add_argument("--val-output", type=Path, default=None, help="Optional output ready validation JSONL")
    p_prep.add_argument("--tokenizer-dir", default="", help="Optional local HF tokenizer path for exact BPE checks")
    p_prep.add_argument("--default-system", default=DEFAULT_SYSTEM_PROMPT)
    p_prep.add_argument("--disable-think", action="store_true", help="Explicit non-thinking SFT mode")
    p_prep.add_argument(
        "--max-thinking-tokens",
        type=int,
        default=65536,
        help="Safe thinking token ceiling (default: 65536; >=49152 recommended for STEM/SciCode/HLE)",
    )
    p_prep.add_argument("--max-total-tokens", type=int, default=65536)
    p_prep.add_argument(
        "--overlong-policy",
        choices=["error", "drop", "flag"],
        default="error",
        help="Action when `<think>` exceeds --max-thinking-tokens (NEVER silently wipes `<think>`!)",
    )
    p_prep.add_argument("--empty-thinking-policy", choices=["error", "drop"], default="error")
    p_prep.add_argument("--reasoning-effort", choices=["xhigh", "medium", "low", "no"], default="xhigh")
    p_prep.add_argument("--thinking-loss-scale", type=float, default=0.5)
    p_prep.add_argument("--content-loss-scale", type=float, default=1.0)
    p_prep.add_argument("--tool-loss-scale", type=float, default=2.0)
    p_prep.add_argument("--assistant-format", choices=["swift_segments", "unified"], default="swift_segments")
    p_prep.add_argument("--reduce-high-ppl-weight", action="store_true", default=False)
    p_prep.add_argument("--max-ppl", type=float, default=2.0)
    p_prep.add_argument("--reduction-factor", type=float, default=0.3)
    p_prep.add_argument("--min-tokens-for-ppl-downweight", type=int, default=32)
    p_prep.add_argument("--allow-bare-short-ppl-downweight", action="store_true", default=False)
    p_prep.add_argument("--report", type=Path, default=None, help="Optional JSON audit report output path")

    p_aud = sub.add_parser("audit", help="Run read-only pre-flight audit on already-prepared train (+ val) JSONL")
    p_aud.add_argument("--train", type=Path, required=True)
    p_aud.add_argument("--val", type=Path, default=None)
    p_aud.add_argument("--tokenizer-dir", default="")
    p_aud.add_argument("--disable-think", action="store_true")
    p_aud.add_argument("--max-total-tokens", type=int, default=65536)
    p_aud.add_argument("--report", type=Path, default=None)

    args = ap.parse_args(argv)
    tok = _load_optional_tokenizer(args.tokenizer_dir or None)

    if args.cmd == "prep":
        if args.input.resolve() == args.output.resolve():
            ap.error("--input and --output must be distinct paths")
        train_ready, train_prep_stats = _process_jsonl_file(args.input, args=args, tokenizer=tok)
        val_ready = None
        val_prep_stats = None
        if args.val_input:
            if not args.val_output:
                ap.error("--val-input requires --val-output")
            val_ready, val_prep_stats = _process_jsonl_file(args.val_input, args=args, tokenizer=tok)

        audit_rep = audit_train_val_splits(
            train_ready,
            val_ready,
            disable_think=args.disable_think,
            max_total_tokens=args.max_total_tokens,
            tokenizer=tok,
        )
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("w", encoding="utf-8") as f:
            for row in train_ready:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        if val_ready is not None and args.val_output is not None:
            args.val_output.parent.mkdir(parents=True, exist_ok=True)
            with args.val_output.open("w", encoding="utf-8") as f:
                for row in val_ready:
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")

        full_report = {
            "prep_train": train_prep_stats,
            "prep_validation": val_prep_stats,
            "preflight_audit": audit_rep,
        }
        print(json.dumps(full_report, indent=2, ensure_ascii=False))
        if args.report:
            args.report.parent.mkdir(parents=True, exist_ok=True)
            args.report.write_text(json.dumps(full_report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        return 0

    if args.cmd == "audit":
        tr_rows = [json.loads(ln) for ln in args.train.read_text(encoding="utf-8").splitlines() if ln.strip()]
        va_rows = (
            [json.loads(ln) for ln in args.val.read_text(encoding="utf-8").splitlines() if ln.strip()]
            if args.val
            else None
        )
        rep = audit_train_val_splits(
            tr_rows,
            va_rows,
            disable_think=args.disable_think,
            max_total_tokens=args.max_total_tokens,
            tokenizer=tok,
        )
        print(json.dumps(rep, indent=2, ensure_ascii=False))
        if args.report:
            args.report.parent.mkdir(parents=True, exist_ok=True)
            args.report.write_text(json.dumps(rep, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        return 0

    return 0


if __name__ == "__main__":
    sys.exit(main())
