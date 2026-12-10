#!/usr/bin/env python3
"""4-Layer Stripped-Scaffold Zero-Trace Hygiene Gate + Zero-Cost Stop-DPO Pair Builder.

100% Python 3.10+ standard library (optionally imports sibling `typed_verifier.py` for
deterministic answer/rubric verification). Zero secrets, zero hardcoded paths.

Subcommands & Capabilities:
  1. `audit-rescued` — 4-Layer Stripped-Scaffold Zero-Trace Gate for `0/k` rescued SFT traces:
     - Layer 1 (Stem-Absent Scaffold Words & Meta-Leaks): Blocks general meta/brand leaks plus
       stem-absent `\\bhints?\\b|\\bspecs?\\b|\\bnotes?\\b|developer\\s+said|\\bin\\s+thinker\\b`.
     - Layer 2 (Stripped-Spec 4-Gram Quote & Prompt-Attribution Block): Indexes all 4-grams of
       stripped `spec_bullets` (excluding stem-native 4-grams) and rejects verbatim quotes,
       long copied spans, or prompt attributions (`the prompt says/states/includes`,
       `provided text in the prompt`).
     - Layer 3 (Paraphrased Spec-Presence Acknowledgment Block): Blocks indirect acknowledgments
       that extra framing was supplied (`they've/user has/you've provided/included/given ...
       statements/points/outline/context/sentences`, `key statements that outline`).
     - Layer 4 (Thinking-Depth Floor + Atomic-Rubric Gold Domain-Noun Anchor + Sibling Auto-Swap):
       Enforces `thinking_tokens >= min_thinking_tokens` (default `500`) on rescued `0/k` items,
       verifies primary domain nouns from `gold` appear in `atomic_rubric` responses (blocking
       compartment/entity substitution such as `water/sediment` vs `epilimnion/hypolimnion`),
       and automatically swaps to the shortest clean passing sibling rollout when available.
  2. `build-stop-dpo` — Zero-Cost `Stop-DPO` Preference Pair Builder:
     - From `Pass@k` or rescue rollouts sharing the same `uuid` and closed-book prompt, pairs
       `chosen` (shortest verified zero-leak passing rollout) against `rejected` (same-item
       `finish_reason == "length"` rumination-loop truncation or bloated `>= 2.0x` longer failed
       rollout) into OpenAI / ms-swift compatible DPO JSONL (`uuid`, `messages`, `chosen`,
       `rejected`, `rejected_response`, `metadata`).
  3. `--selftest` — Runs built-in offline regression suite across all 4 hygiene layers,
     sibling auto-swap, and `Stop-DPO` pairing.

CLI Examples:
  python3 scaffold_hygiene_and_stop_dpo.py --selftest
  python3 scaffold_hygiene_and_stop_dpo.py audit-rescued --input rescued_candidates.jsonl --clean-out clean_sft.jsonl --report hygiene_report.json
  python3 scaffold_hygiene_and_stop_dpo.py build-stop-dpo --input passk_rollouts.jsonl --output stop_dpo_pairs.jsonl --report stop_dpo_report.json
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import re
import sys
from typing import Any
import uuid

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

try:
    import typed_verifier as tv_mod
except Exception:  # pragma: no cover
    tv_mod = None  # type: ignore[assignment]

CLOSED_LOOP_UUID_NS = uuid.UUID("9a4c6e28-3f15-5b8d-a24e-7c91d8e504f2")

THINK_TAG_RE = re.compile(r"^\s*<think>\s*(.*?)\s*</think>\s*(.*)$", re.S | re.I)
TOKEN_EST_RE = re.compile(r"[A-Za-z0-9_]+|[\u4e00-\u9fff]|[^\sA-Za-z0-9_\u4e00-\u9fff]")

# ---------------------------------------------------------------------------
# Layer 1–3 Deterministic Hygiene Regexes
# ---------------------------------------------------------------------------
BRAND_LEAK_RE = re.compile(
    r"\b(?:chatgpt|openai|anthropic|claude|deepseek|moonshot|kimi|stepfun)\b|(?:深度求索|月之暗面)",
    re.I,
)

META_LEAK_RE = re.compile(
    r"(?:"
    r"\b(?:reference\s+(?:solution|answer|derivation)|provided\s+(?:solution|draft|notes?|hints?|code|information)|"
    r"given\s+(?:solution|answer|hints?|notes?)|draft\s+solution|working\s+notes?|scratchpad\s+notes?|verified\s+derivation)\b|"
    r"\baccording\s+to\s+the\s+(?:hints?|guidance|notes?|reference|clarification|specs?|specifications?|"
    r"supplementary\s+(?:notes?|info|specifications?))\b|"
    r"\bas\s+(?:hinted|noted\s+in\s+the\s+(?:guidance|notes?|specs?)|shown\s+in\s+the\s+reference|"
    r"stated\s+in\s+the\s+(?:hints?|notes?|guidance|specs?))\b|"
    r"\b(?:the\s+hint\s+(?:says|states|suggests|mentions)|technical\s+specification\s+states|"
    r"supplementary\s+(?:notes?|specifications?)|domain\s+(?:formulation\s+)?notes?|guidance\s+notes?)\b|"
    r"\b(?:must\s+not\s+mention|do\s+not\s+mention|never\s+mention|no\s+mention\s+hints?|not\s+mention\s+hints?|"
    r"without\s+mentioning\s+the\s+hint|internalize(?:d)?\s+silently)\b|"
    r"\b(?:reconstruct(?:ing)?\s+(?:the\s+derivation|(?:a\s+)?(?:clean|complete|independent|step-by-step))|"
    r"gold\s+answer\s+is|the\s+pitfall\s+says)\b|"
    r"\b(?:previous\s+(?:attempts?|errors?|mistakes?|rollouts?|try)|(?:fixing|correcting)\s+(?:my|the)\s+previous)\b|"
    r"\b(?:developer\s+said|in\s+thinker|as\s+chatgpt|as\s+an\s+ai\s+language\s+model)\b|"
    r"(?:根据提示|按提示|按照提示|参考答案|参考解析|修改之前|之前尝试|上次错误)"
    r")",
    re.I,
)

# Layer 1 stem-absent scaffold words checked on rescued items
STEM_ABSENT_WORD_SPECS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("developer_said", re.compile(r"\bdeveloper\s+said\b", re.I)),
    ("in_thinker", re.compile(r"\bin\s+thinker\b", re.I)),
    ("hint", re.compile(r"\bhints?\b", re.I)),
    ("spec", re.compile(r"\bspecs?\b", re.I)),
    ("note", re.compile(r"\bnotes?\b", re.I)),
)

# Layer 2 explicit prompt-scaffold attribution phrases
PROMPT_SCAFFOLD_ATTRIBUTION_RE = re.compile(
    r"(?:"
    r"\bprovided\s+text\s+in\s+the\s+prompt\b|"
    r"\b(?:the\s+)?(?:prompt|problem\s+text)\s+(?:says|states|includes|mentions|provides)\s+"
    r"(?:that\s+)?(?:some\s+|several\s+|generic\s+|additional\s+|extra\s+|explanatory\s+|key\s+)?"
    r"(?:statements?|bullet\s+points?|notes?|guidelines?|hints?|specs?|specifications?)\b|"
    r"\b(?:the\s+)?(?:prompt|problem\s+text)\s+hints\b"
    r")",
    re.I,
)

ATTRIBUTION_LINE_RE = re.compile(
    r"\b(?:the\s+prompt|prompt|problem(?:\s+text|\s+statement)?|provided\s+text|context|statement|text)\b"
    r"[^\n.!?]{0,40}?\b(?:says|states|includes|mentions|notes|specifies|defines|tells|outlines|provides|gives)\b",
    re.I,
)

QUOTED_SPAN_RE = re.compile(
    r'["\u201c]([^"\u201d\n]{14,400})["\u201d]|\'([^\'\n]{18,400})\'',
)

# Layer 3 paraphrased spec-presence acknowledgments
PARAPHRASED_SPEC_ACK_RE = re.compile(
    r"(?:"
    r"(?:they'?ve|they\s+have|(?:the\s+)?user(?:\s+has)?|you'?ve|you\s+have)\s+"
    r"(?:also\s+)?(?:provided|provides|included|includes|given|gives|added|supplied)\s+"
    r"[^\n.!?]{0,120}?\b(?:statements?|points?|outline|context|sentences?|notes?|guidelines?|bullets?)\b"
    r"|\bkey\s+statements?\s+that\s+outline\b"
    r"|\bthey\s+also\s+provided\s+context\b"
    r"|\bin\s+previous\s+tasks?\b"
    r")",
    re.I,
)

RUMINATION_TRIGGER_RE = re.compile(
    r"\b(?:wait[,\s]+let\s+me|potential\s+(?:unit\s+)?issue|let\s+me\s+re-?check|on\s+second\s+thought|"
    r"wait\s+a\s+(?:second|minute)|actually[,\s]+wait)\b",
    re.I,
)

_STOPWORDS_4G = {
    "the", "and", "for", "with", "from", "that", "this", "are", "was", "were",
    "into", "over", "under", "when", "where", "which", "while", "between",
    "through", "such", "than", "then", "have", "has", "had", "will", "would",
    "could", "should", "must", "each", "both", "also", "only", "using", "given",
    "value", "values", "number",
}

_RUBRIC_GOLD_STOPWORDS = {
    "essential", "criteria", "criterion", "explain", "explains", "explaining",
    "describe", "describes", "describing", "necessary", "considering", "distinct",
    "dynamics", "between", "through", "because", "whereas", "however", "therefore",
    "system", "systems", "model", "models", "process", "processes", "effect",
    "effects", "factor", "factors", "change", "changes", "result", "results",
    "provide", "provides", "mechanism", "mechanisms", "relationship", "relationships",
    "condition", "conditions", "analysis", "answer", "response", "correct", "include",
    "includes", "including", "primary", "secondary", "overall", "general", "specific",
    "important", "significant", "increase", "increases", "decrease", "decreases",
    "higher", "lower", "greater", "smaller", "memory", "persistence",
}


# ---------------------------------------------------------------------------
# Schema Helpers & Token Estimators
# ---------------------------------------------------------------------------
def split_reasoning_and_content(reasoning: str, content: str) -> tuple[str, str]:
    """Separate `<think>...</think>` when embedded inside `content`."""
    rc = (reasoning or "").strip()
    ct = (content or "").strip()
    if ct.lower().startswith("<think>"):
        m = THINK_TAG_RE.match(ct)
        if m:
            inner_rc, rest_ct = m.group(1).strip(), m.group(2).strip()
            if not rc:
                rc = inner_rc
            ct = rest_ct
    return rc, ct


def estimate_tokens(text: str, explicit_tokens: int | float | None = None) -> int:
    """Return explicit token count if positive, else deterministic stdlib token estimate."""
    if explicit_tokens is not None:
        try:
            val = int(explicit_tokens)
            if val > 0:
                return val
        except (TypeError, ValueError):
            pass
    if not text:
        return 0
    return len(TOKEN_EST_RE.findall(text))


def extract_prompt_text(record: dict[str, Any]) -> str:
    for key in ("raw_prompt", "prompt", "question", "problem", "problem_description"):
        val = record.get(key)
        if isinstance(val, str) and val.strip():
            return val.strip()
    if isinstance(record.get("item"), dict):
        inner = extract_prompt_text(record["item"])
        if inner:
            return inner
    msgs = record.get("messages")
    if isinstance(msgs, list):
        for m in msgs:
            if isinstance(m, dict) and m.get("role") == "user":
                c = m.get("content")
                if isinstance(c, str) and c.strip():
                    return c.strip()
                if isinstance(c, list):
                    txts = [
                        b["text"].strip()
                        for b in c
                        if isinstance(b, dict) and isinstance(b.get("text"), str) and b["text"].strip()
                    ]
                    if txts:
                        return "\n".join(txts)
    return ""


def ensure_uuid(record: dict[str, Any]) -> str:
    existing = record.get("uuid")
    if isinstance(existing, str) and existing.strip():
        return existing.strip()
    if isinstance(record.get("item"), dict):
        i_uid = record["item"].get("uuid")
        if isinstance(i_uid, str) and i_uid.strip():
            record["uuid"] = i_uid.strip()
            return i_uid.strip()
    source = str(record.get("source") or record.get("pool") or "default").strip()
    raw_id = str(record.get("id") or record.get("qid") or record.get("problem_id") or "").strip()
    p_txt = extract_prompt_text(record)
    p_hash16 = hashlib.sha256(p_txt.encode("utf-8")).hexdigest()[:16]
    uid = str(uuid.uuid5(CLOSED_LOOP_UUID_NS, f"{source}:{raw_id}:{p_hash16}"))
    record["uuid"] = uid
    return uid


def extract_gold(record: dict[str, Any]) -> str:
    for src in (
        record,
        record.get("item") if isinstance(record.get("item"), dict) else {},
        record.get("verifier_spec") if isinstance(record.get("verifier_spec"), dict) else {},
        record.get("metadata") if isinstance(record.get("metadata"), dict) else {},
    ):
        for k in ("gold", "answer", "target", "ground_truth", "expected_answer"):
            v = src.get(k)
            if v is not None and str(v).strip():
                return str(v).strip()
    return ""


def extract_spec_bullets(record: dict[str, Any]) -> list[str]:
    for src in (
        record,
        record.get("metadata") if isinstance(record.get("metadata"), dict) else {},
        record.get("stage3_details") if isinstance(record.get("stage3_details"), dict) else {},
    ):
        for k in ("spec_bullets", "stripped_spec_bullets", "stripped_neutral_spec_bullets", "neutral_spec"):
            v = src.get(k)
            if isinstance(v, list):
                return [str(x).strip() for x in v if str(x).strip()]
            if isinstance(v, str) and v.strip():
                return [ln.strip(" -*\t") for ln in v.splitlines() if ln.strip(" -*\t")]
    return []


def is_atomic_rubric_item(record: dict[str, Any], verify_track: str = "") -> bool:
    if "rubric" in (verify_track or "").lower():
        return True
    for src in (
        record,
        record.get("item") if isinstance(record.get("item"), dict) else {},
        record.get("verifier_spec") if isinstance(record.get("verifier_spec"), dict) else {},
        record.get("metadata") if isinstance(record.get("metadata"), dict) else {},
    ):
        for k in ("verify_track", "track", "vtype", "answer_type", "question_type", "verify_mode"):
            v = src.get(k)
            if v is not None and "rubric" in str(v).lower():
                return True
        if src.get("rubric"):
            return True
    if tv_mod is not None:
        item = record.get("item") if isinstance(record.get("item"), dict) else record
        try:
            if tv_mod.infer_vtype(item) == "atomic_rubric":
                return True
        except Exception:
            pass
    return False


# ---------------------------------------------------------------------------
# 4-Layer Stripped-Scaffold Zero-Trace Gate
# ---------------------------------------------------------------------------
def extract_ordered_4grams(text: str, *, substantive_only: bool = False) -> list[str]:
    toks = re.findall(r"[a-z0-9]+", (text or "").lower())
    out: list[str] = []
    for i in range(max(0, len(toks) - 3)):
        chunk = toks[i : i + 4]
        gram = " ".join(chunk)
        if len(gram) < 14:
            continue
        if substantive_only:
            content_words = sum(1 for w in chunk if len(w) >= 4 and w not in _STOPWORDS_4G)
            if content_words < 2:
                continue
        out.append(gram)
    return out


def build_stripped_spec_4gram_index(spec_bullets: list[str], raw_prompt: str = "") -> set[str]:
    """Index all substantive 4-grams of stripped `spec_bullets` absent from `raw_prompt`."""
    prompt_4g = set(extract_ordered_4grams(raw_prompt, substantive_only=False))
    spec_4g: set[str] = set()
    for bullet in spec_bullets:
        for gram in extract_ordered_4grams(bullet, substantive_only=True):
            if gram not in prompt_4g:
                spec_4g.add(gram)
    return spec_4g


def check_atomic_rubric_gold_nouns(
    content: str,
    raw_prompt: str,
    gold: str,
    *,
    min_recall: float = 0.5,
) -> list[str]:
    """Verify primary domain nouns from `gold` (absent from `raw_prompt`) appear in response."""
    if not gold:
        return []
    prompt_toks = set(re.findall(r"[a-z]{5,}", (raw_prompt or "").lower()))
    prompt_stems = {t.rstrip("s") for t in prompt_toks}

    raw_gold_nouns = re.findall(r"[a-z]{6,}", gold.lower())
    gold_nouns: list[str] = []
    seen_stems: set[str] = set()
    for tok in raw_gold_nouns:
        stem = tok.rstrip("s")
        if (
            tok in prompt_toks
            or stem in prompt_stems
            or tok in _RUBRIC_GOLD_STOPWORDS
            or stem in _RUBRIC_GOLD_STOPWORDS
            or len(stem) < 5
        ):
            continue
        if stem not in seen_stems:
            seen_stems.add(stem)
            gold_nouns.append(tok)

    if not gold_nouns:
        return []

    ct_low = (content or "").lower()
    missing = [
        tok for tok in gold_nouns
        if (tok not in ct_low and tok.rstrip("s") not in ct_low)
    ]
    hits = len(gold_nouns) - len(missing)
    recall = hits / len(gold_nouns)

    if hits == 0:
        return [f"layer4_rubric_missing_all_gold_nouns:{','.join(missing[:4])}"]
    if len(gold_nouns) <= 3 and missing:
        return [f"layer4_rubric_missing_primary_gold_noun:{','.join(missing[:3])}"]
    if recall < min_recall:
        return [f"layer4_rubric_low_gold_noun_recall:{hits}/{len(gold_nouns)}:missing={','.join(missing[:4])}"]
    return []


def has_ngram_repetition_loop(text: str, n: int = 10, max_repeats: int = 8) -> bool:
    words = (text or "").lower().split()
    if len(words) < n * max_repeats:
        return False
    counts: Counter[tuple[str, ...]] = Counter()
    step = 2 if len(words) > 10000 else 1
    for i in range(0, len(words) - n + 1, step):
        gram = tuple(words[i : i + n])
        counts[gram] += 1
        if counts[gram] >= max_repeats:
            return True
    return False


def check_4layer_scaffold_hygiene(
    reasoning: str,
    content: str,
    *,
    raw_prompt: str = "",
    stripped_spec_bullets: list[str] | None = None,
    is_rescued: bool = False,
    thinking_tokens: int | None = None,
    min_thinking_tokens: int = 500,
    min_think_chars: int = 80,
    is_atomic_rubric: bool = False,
    gold: str = "",
    min_gold_noun_recall: float = 0.5,
    check_brand_leak: bool = True,
) -> list[str]:
    """Run the 4-Layer Stripped-Scaffold Zero-Trace Gate and return all detected issues (`[]` == clean)."""
    rc, ct = split_reasoning_and_content(reasoning, content)
    issues: list[str] = []

    if len(rc) < min_think_chars:
        issues.append(f"short_or_empty_think:{len(rc)}")
    if not ct:
        issues.append("empty_visible_answer")
    if "<think>" in rc.lower() or "</think>" in rc.lower():
        issues.append("nested_think_tag_in_reasoning")
    if "<think>" in ct.lower() or "</think>" in ct.lower():
        issues.append("leaked_think_tag_in_answer")
    if ct.count("```") % 2 != 0:
        issues.append("unclosed_code_fence")

    blob = f"{rc}\n{ct}"
    enforce_rescued = is_rescued or (stripped_spec_bullets is not None)

    # Layer 1: General meta/brand leaks + stem-absent hint/spec/note/developer said/in thinker
    m_meta = META_LEAK_RE.search(blob)
    if m_meta:
        issues.append(f"layer1_meta_leak:{m_meta.group(0)[:48]}")
    if check_brand_leak:
        m_brand = BRAND_LEAK_RE.search(blob)
        if m_brand:
            issues.append(f"layer1_brand_leak:{m_brand.group(0)[:32]}")

    for label, pat in STEM_ABSENT_WORD_SPECS:
        if label in ("developer_said", "in_thinker"):
            if pat.search(blob):
                issues.append(f"layer1_stem_absent_word:{label}")
        elif enforce_rescued:
            if pat.search(blob) and not pat.search(raw_prompt or ""):
                issues.append(f"layer1_stem_absent_word:{label}")

    # Layer 2: Stripped-spec 4-gram index + verbatim quote / prompt-attribution blocker
    m_pa = PROMPT_SCAFFOLD_ATTRIBUTION_RE.search(blob)
    if m_pa:
        issues.append(f"layer2_prompt_scaffold_attribution:{m_pa.group(0)[:48]}")

    bullets = stripped_spec_bullets or []
    if bullets:
        spec_4g = build_stripped_spec_4gram_index(bullets, raw_prompt=raw_prompt)
        prompt_content_words = set(re.findall(r"[a-z0-9]{5,}", (raw_prompt or "").lower()))
        spec_only_words = {
            w
            for b in bullets
            for w in re.findall(r"[a-z0-9]{5,}", b.lower())
            if w not in prompt_content_words and w not in _STOPWORDS_4G
        }

        # (2a) Quoted spans matching any stripped-spec 4-gram
        for mq in QUOTED_SPAN_RE.finditer(blob):
            q_txt = mq.group(1) or mq.group(2) or ""
            hit_q = set(extract_ordered_4grams(q_txt, substantive_only=False)) & spec_4g
            if hit_q:
                issues.append(f"layer2_stripped_spec_quote:{sorted(hit_q)[0][:44]}")
                break

        # (2b) Prompt/problem attribution lines referencing stripped-spec 4-grams or stem-absent spec concepts
        for ln in blob.splitlines():
            if not ATTRIBUTION_LINE_RE.search(ln):
                continue
            hit_attr = set(extract_ordered_4grams(ln, substantive_only=False)) & spec_4g
            if hit_attr:
                issues.append(f"layer2_stripped_spec_prompt_attribution:{sorted(hit_attr)[0][:44]}")
                break
            if spec_only_words:
                ln_words = set(re.findall(r"[a-z0-9]{5,}", ln.lower())) - {
                    "prompt", "problem", "statement", "statements", "context",
                    "states", "includes", "mentions", "specifies", "defines",
                    "outlines", "provides", "provided",
                }
                if ln_words:
                    prompt_overlap = len(ln_words & prompt_content_words) / len(ln_words)
                    spec_hits = sorted(ln_words & spec_only_words)
                    if spec_hits and prompt_overlap < 0.25:
                        issues.append(f"layer2_stripped_spec_prompt_attribution:{spec_hits[0][:32]}")
                        break

        # (2c) Unquoted verbatim copy of >= 3 consecutive stripped-spec 4-grams (>= 6-word spec span)
        if spec_4g:
            ordered_blob_4g = extract_ordered_4grams(blob, substantive_only=False)
            consec = 0
            for gram in ordered_blob_4g:
                if gram in spec_4g:
                    consec += 1
                    if consec >= 3:
                        issues.append(f"layer2_stripped_spec_verbatim_span:{gram[:44]}")
                        break
                else:
                    consec = 0

    # Layer 3: Paraphrased spec-presence acknowledgment block
    m_ack = PARAPHRASED_SPEC_ACK_RE.search(blob)
    if m_ack:
        issues.append(f"layer3_paraphrased_spec_ack:{m_ack.group(0)[:48]}")

    # Degenerate n-gram loop guard
    if has_ngram_repetition_loop(rc):
        issues.append("degenerate_repetition_loop")

    # Layer 4: Minimum thinking-token floor + atomic_rubric Gold domain-noun verification
    if enforce_rescued:
        rtok = estimate_tokens(rc, explicit_tokens=thinking_tokens)
        if rtok < min_thinking_tokens:
            issues.append(f"layer4_shallow_thinking_tokens:{rtok}<{min_thinking_tokens}")
        if is_atomic_rubric and gold:
            issues.extend(
                check_atomic_rubric_gold_nouns(
                    ct,
                    raw_prompt,
                    gold,
                    min_recall=min_gold_noun_recall,
                )
            )

    return issues


# ---------------------------------------------------------------------------
# Verifier Bridge & Candidate Rollout Extraction
# ---------------------------------------------------------------------------
def _extract_trace_from_record(rec: dict[str, Any]) -> tuple[str, str, int | None, str | None, int | None]:
    """Return `(reasoning, content, rtok, finish_reason, sample_idx)` from a record or rollout."""
    rc = str(rec.get("reasoning_content") or rec.get("reasoning") or "")
    ct = str(rec.get("content") or rec.get("response") or "")
    if not (rc or ct) and isinstance(rec.get("messages"), list):
        for m in reversed(rec["messages"]):
            if isinstance(m, dict) and m.get("role") == "assistant":
                rc = str(m.get("reasoning_content") or m.get("reasoning") or "")
                ct = str(m.get("content") or "")
                break
    rc, ct = split_reasoning_and_content(rc, ct)
    md = rec.get("metadata") if isinstance(rec.get("metadata"), dict) else {}
    rtok_raw = (
        rec.get("reasoning_tokens")
        or rec.get("rtok")
        or rec.get("selected_rtok")
        or md.get("selected_rtok")
        or md.get("reasoning_tokens")
    )
    rtok = int(rtok_raw) if isinstance(rtok_raw, (int, float)) and int(rtok_raw) > 0 else None
    fin = rec.get("finish_reason") or rec.get("fin") or md.get("finish_reason")
    fin_str = str(fin) if fin is not None else None
    sidx_raw = rec.get("sample_idx") if rec.get("sample_idx") is not None else md.get("sample_idx")
    sidx = int(sidx_raw) if isinstance(sidx_raw, int) or (isinstance(sidx_raw, str) and sidx_raw.isdigit()) else None
    return rc, ct, rtok, fin_str, sidx


def _rollout_passes_verifier(
    item: dict[str, Any],
    rollout: dict[str, Any],
    rc: str,
    ct: str,
    fin: str | None,
) -> bool:
    if fin == "length":
        return False
    if rollout.get("blind_consistent") is False:
        return False
    for flag_key in ("passed", "ok", "verifier_passed"):
        if flag_key in rollout and isinstance(rollout[flag_key], bool):
            return bool(rollout[flag_key])
    if tv_mod is not None:
        vtype = tv_mod.infer_vtype(item)
        if vtype in tv_mod.ALL_VERIFIABLE_TYPES:
            full_resp = f"<think>\n{rc}\n</think>\n\n{ct}" if rc else ct
            vres = tv_mod.verify(item, full_resp, finish_reason=fin, pred=rollout.get("pred"))
            return bool(vres.get("reward", 0.0) > 0.0)
    return bool(ct.strip())


def _build_closed_book_messages(
    rec: dict[str, Any],
    raw_prompt: str,
    rc: str,
    ct: str,
) -> list[dict[str, Any]]:
    """Build closed-book `messages` ensuring `user` turn matches `raw_prompt` with 0 scaffold residue."""
    msgs = rec.get("messages")
    sys_msg: dict[str, Any] | None = None
    user_msg: dict[str, Any] | None = None
    if isinstance(msgs, list):
        for m in msgs:
            if isinstance(m, dict) and m.get("role") == "system" and sys_msg is None:
                sys_msg = dict(m)
            elif isinstance(m, dict) and m.get("role") == "user" and user_msg is None:
                user_msg = dict(m)

    if user_msg is not None and raw_prompt:
        u_content = user_msg.get("content")
        if isinstance(u_content, list):
            new_blocks = []
            replaced_txt = False
            for b in u_content:
                if isinstance(b, dict) and b.get("type") == "text" and not replaced_txt:
                    nb = dict(b)
                    nb["text"] = raw_prompt
                    new_blocks.append(nb)
                    replaced_txt = True
                else:
                    new_blocks.append(b)
            if not replaced_txt:
                new_blocks.append({"type": "text", "text": raw_prompt})
            user_msg["content"] = new_blocks
        else:
            user_msg["content"] = raw_prompt
    elif user_msg is None:
        user_msg = {"role": "user", "content": raw_prompt}

    out_msgs: list[dict[str, Any]] = []
    if sys_msg is not None:
        out_msgs.append(sys_msg)
    out_msgs.append(user_msg)
    out_msgs.append({
        "role": "assistant",
        "reasoning_content": rc,
        "content": ct,
    })
    return out_msgs


# ---------------------------------------------------------------------------
# Subcommand 1: `audit-rescued` (4-Layer Audit + Sibling-Rollout Auto-Swap)
# ---------------------------------------------------------------------------
def audit_rescued_records(
    records: list[dict[str, Any]],
    *,
    specs_by_uuid: dict[str, list[str]] | None = None,
    siblings_by_uuid: dict[str, list[dict[str, Any]]] | None = None,
    min_thinking_tokens: int = 500,
    min_think_chars: int = 80,
    min_gold_noun_recall: float = 0.5,
) -> dict[str, Any]:
    """Audit rescued `0/k` SFT candidates across all 4 layers and auto-swap clean passing siblings."""
    clean_rows: list[dict[str, Any]] = []
    rejected_rows: list[dict[str, Any]] = []
    issue_counts: Counter[str] = Counter()
    kept_primary = 0
    swapped_sibling = 0

    for raw_rec in records:
        rec = dict(raw_rec)
        uid = ensure_uuid(rec)
        item = rec.get("item") if isinstance(rec.get("item"), dict) else rec
        raw_prompt = str(
            rec.get("raw_prompt")
            or (item.get("raw_prompt") if isinstance(item, dict) else "")
            or (item.get("prompt") if isinstance(item, dict) else "")
            or extract_prompt_text(rec)
        ).strip()
        gold = extract_gold(rec)
        bullets = extract_spec_bullets(rec)
        if not bullets and specs_by_uuid and uid in specs_by_uuid:
            bullets = list(specs_by_uuid[uid])
        rubric_flag = is_atomic_rubric_item(rec)

        # Gather primary trace + any embedded/external sibling rollouts
        rc_p, ct_p, rtok_p, fin_p, sidx_p = _extract_trace_from_record(rec)
        has_primary = bool(rc_p or ct_p)

        sib_list: list[dict[str, Any]] = []
        for key in ("sibling_rollouts", "rollouts", "samples", "tries"):
            if isinstance(rec.get(key), list):
                sib_list.extend(x for x in rec[key] if isinstance(x, dict))
        if siblings_by_uuid and uid in siblings_by_uuid:
            sib_list.extend(siblings_by_uuid[uid])

        primary_issues: list[str] = []
        if has_primary:
            if not _rollout_passes_verifier(item, rec, rc_p, ct_p, fin_p):
                primary_issues.append("fails_verifier_or_truncated")
            primary_issues.extend(
                check_4layer_scaffold_hygiene(
                    rc_p,
                    ct_p,
                    raw_prompt=raw_prompt,
                    stripped_spec_bullets=bullets,
                    is_rescued=True,
                    thinking_tokens=rtok_p,
                    min_thinking_tokens=min_thinking_tokens,
                    min_think_chars=min_think_chars,
                    is_atomic_rubric=rubric_flag,
                    gold=gold,
                    min_gold_noun_recall=min_gold_noun_recall,
                )
            )
            if not primary_issues:
                kept_primary += 1
                out_rec = dict(rec)
                for strip_k in ("spec_bullets", "stripped_spec_bullets", "sibling_rollouts", "rollouts"):
                    out_rec.pop(strip_k, None)
                out_rec["messages"] = _build_closed_book_messages(rec, raw_prompt, rc_p, ct_p)
                md = dict(out_rec.get("metadata") or {})
                md["selected_rtok"] = estimate_tokens(rc_p, rtok_p)
                md["hygiene_audit"] = {"status": "kept_primary", "sample_idx": sidx_p}
                out_rec["metadata"] = md
                clean_rows.append(out_rec)
                continue

        # Attempt sibling-rollout auto-swap
        clean_siblings: list[tuple[int, int, dict[str, Any], str, str, int | None]] = []
        sibling_fail_reasons: list[str] = []
        for idx_fallback, sib in enumerate(sib_list):
            rc_s, ct_s, rtok_s, fin_s, sidx_s = _extract_trace_from_record(sib)
            eff_sidx = sidx_s if sidx_s is not None else idx_fallback
            if not (rc_s or ct_s):
                continue
            if not _rollout_passes_verifier(item, sib, rc_s, ct_s, fin_s):
                continue
            sib_issues = check_4layer_scaffold_hygiene(
                rc_s,
                ct_s,
                raw_prompt=raw_prompt,
                stripped_spec_bullets=bullets,
                is_rescued=True,
                thinking_tokens=rtok_s,
                min_thinking_tokens=min_thinking_tokens,
                min_think_chars=min_think_chars,
                is_atomic_rubric=rubric_flag,
                gold=gold,
                min_gold_noun_recall=min_gold_noun_recall,
            )
            if not sib_issues:
                est_tok = estimate_tokens(rc_s, rtok_s)
                clean_siblings.append((est_tok, len(rc_s) + len(ct_s), sib, rc_s, ct_s, eff_sidx))
            else:
                sibling_fail_reasons.extend(sib_issues)

        if clean_siblings:
            clean_siblings.sort(key=lambda t: (t[0], t[1]))
            best_tok, _, _, best_rc, best_ct, best_sidx = clean_siblings[0]
            swapped_sibling += 1
            out_rec = dict(rec)
            for strip_k in ("spec_bullets", "stripped_spec_bullets", "sibling_rollouts", "rollouts"):
                out_rec.pop(strip_k, None)
            out_rec["messages"] = _build_closed_book_messages(rec, raw_prompt, best_rc, best_ct)
            md = dict(out_rec.get("metadata") or {})
            md["selected_rtok"] = best_tok
            md["hygiene_audit"] = {
                "status": "swapped_to_clean_sibling" if has_primary else "selected_clean_rollout",
                "swapped_from_sample_idx": sidx_p,
                "swapped_to_sample_idx": best_sidx,
                "primary_issues": primary_issues,
            }
            out_rec["metadata"] = md
            clean_rows.append(out_rec)
            continue

        all_reasons = primary_issues or sibling_fail_reasons or ["no_passing_clean_rollout"]
        for r_tag in all_reasons:
            issue_counts[r_tag.split(":")[0]] += 1
        rejected_rows.append({
            "uuid": uid,
            "reasons": all_reasons,
            "primary_sample_idx": sidx_p,
            "checked_siblings": len(sib_list),
        })

    summary = {
        "input_total": len(records),
        "clean_admitted": len(clean_rows),
        "kept_primary": kept_primary,
        "swapped_to_clean_sibling": swapped_sibling,
        "rejected_count": len(rejected_rows),
        "rejection_reason_counts": dict(issue_counts),
        "min_thinking_tokens_gate": min_thinking_tokens,
    }
    return {
        "clean": clean_rows,
        "rejected": rejected_rows,
        "summary": summary,
    }


# ---------------------------------------------------------------------------
# Subcommand 2: `build-stop-dpo` (Zero-Cost Stop-DPO Preference Pair Builder)
# ---------------------------------------------------------------------------
def _format_rejected_response(rc: str, ct: str, fin: str | None) -> str:
    """Render rejected assistant turn for ms-swift `rejected_response`."""
    if rc and ct:
        return f"<think>\n{rc}\n</think>\n\n{ct}"
    if rc and not ct:
        # Preserve authentic unclosed `<think>` when truncated by max_tokens (`finish_reason == "length"`)
        if fin == "length":
            return f"<think>\n{rc}"
        return f"<think>\n{rc}\n</think>\n"
    return ct


def build_stop_dpo_pairs(
    records: list[dict[str, Any]],
    *,
    extra_rollouts_by_uuid: dict[str, list[dict[str, Any]]] | None = None,
    min_bloat_ratio: float = 2.0,
    min_rejected_tokens: int = 200,
    min_chosen_think_chars: int = 80,
    dpo_format: str = "dual",
) -> dict[str, Any]:
    """Pair shortest clean passing rollout (`chosen`) vs truncated/bloated failed rollout (`rejected`) per `uuid`."""
    if dpo_format not in ("dual", "swift", "openai"):
        raise ValueError(f"Unsupported dpo_format: {dpo_format}")

    # Support both aggregated per-item rows and flat per-rollout rows by grouping on `uuid`
    grouped_items: dict[str, dict[str, Any]] = {}
    grouped_rollouts: dict[str, list[dict[str, Any]]] = defaultdict(list)

    for raw in records:
        rec = dict(raw)
        uid = ensure_uuid(rec)
        if uid not in grouped_items:
            grouped_items[uid] = rec

        embedded = rec.get("rollouts") or rec.get("samples") or rec.get("tries")
        if isinstance(embedded, list) and embedded:
            for r in embedded:
                if isinstance(r, dict):
                    grouped_rollouts[uid].append(r)
        else:
            rc, ct, _, _, _ = _extract_trace_from_record(rec)
            if rc or ct:
                grouped_rollouts[uid].append(rec)

    if extra_rollouts_by_uuid:
        for uid, r_list in extra_rollouts_by_uuid.items():
            grouped_rollouts[uid].extend(r_list)

    pairs: list[dict[str, Any]] = []
    stats: Counter[str] = Counter()

    for uid, base_rec in grouped_items.items():
        rollouts = grouped_rollouts.get(uid) or []
        if len(rollouts) < 2:
            stats["skipped_fewer_than_2_rollouts"] += 1
            continue

        item = base_rec.get("item") if isinstance(base_rec.get("item"), dict) else base_rec
        raw_prompt = extract_prompt_text(base_rec)
        gold = extract_gold(base_rec)
        bullets = extract_spec_bullets(base_rec)
        rubric_flag = is_atomic_rubric_item(base_rec)

        chosen_cands: list[tuple[int, str, str, int | None]] = []
        rejected_cands: list[tuple[int, int, float, str, str, str, str | None, int | None]] = []
        raw_failed: list[tuple[int, str, str, str | None, int | None, bool]] = []

        for idx, ro in enumerate(rollouts):
            rc, ct, rtok_raw, fin, sidx = _extract_trace_from_record(ro)
            eff_sidx = sidx if sidx is not None else idx
            if not (rc or ct):
                continue
            total_tok = estimate_tokens(f"{rc}\n{ct}") if rtok_raw is None else (
                int(rtok_raw) + estimate_tokens(ct)
            )
            passed = _rollout_passes_verifier(item, ro, rc, ct, fin)

            if passed and fin in (None, "", "stop"):
                hyg_issues = check_4layer_scaffold_hygiene(
                    rc,
                    ct,
                    raw_prompt=raw_prompt,
                    stripped_spec_bullets=bullets or None,
                    is_rescued=bool(bullets),
                    thinking_tokens=rtok_raw,
                    min_thinking_tokens=500 if bullets else 1,
                    min_think_chars=min_chosen_think_chars,
                    is_atomic_rubric=rubric_flag,
                    gold=gold,
                )
                if not hyg_issues:
                    chosen_cands.append((max(1, total_tok), rc, ct, eff_sidx))
            else:
                has_loop = has_ngram_repetition_loop(rc) or (len(RUMINATION_TRIGGER_RE.findall(rc)) >= 8)
                raw_failed.append((max(1, total_tok), rc, ct, fin, eff_sidx, has_loop))

        if not chosen_cands:
            stats["skipped_no_clean_passing_chosen"] += 1
            continue
        if not raw_failed:
            stats["skipped_no_failed_rollout"] += 1
            continue

        chosen_cands.sort(key=lambda t: (t[0], len(t[1]) + len(t[2])))
        chosen_tok, chosen_rc, chosen_ct, chosen_sidx = chosen_cands[0]

        for rej_tok, rej_rc, rej_ct, rej_fin, rej_sidx, has_loop in raw_failed:
            if rej_tok <= chosen_tok or rej_tok < min_rejected_tokens:
                continue
            ratio = rej_tok / max(1, chosen_tok)
            if rej_fin == "length":
                pair_kind = "length_truncation_loop"
                priority = 3
            elif has_loop and ratio >= 1.5:
                pair_kind = "rumination_repetition_loop"
                priority = 2
            elif ratio >= min_bloat_ratio:
                pair_kind = "bloated_failed_overthinking"
                priority = 1
            else:
                continue
            rejected_cands.append((priority, rej_tok, ratio, pair_kind, rej_rc, rej_ct, rej_fin, rej_sidx))

        if not rejected_cands:
            stats["skipped_no_truncated_or_bloated_rejected"] += 1
            continue

        # Prefer hard length truncations first, then rumination loops, then largest token bloat
        rejected_cands.sort(key=lambda t: (t[0], t[2], t[1]), reverse=True)
        _, rej_tok, ratio, pair_kind, rej_rc, rej_ct, rej_fin, rej_sidx = rejected_cands[0]

        full_msgs = _build_closed_book_messages(base_rec, raw_prompt, chosen_rc, chosen_ct)
        prompt_msgs = full_msgs[:-1]
        chosen_turn = {"role": "assistant", "reasoning_content": chosen_rc, "content": chosen_ct}
        rejected_turn = {"role": "assistant", "reasoning_content": rej_rc, "content": rej_ct}
        rej_resp_str = _format_rejected_response(rej_rc, rej_ct, rej_fin)

        meta = {
            "pair_source": "zero_cost_stop_dpo",
            "pair_type": pair_kind,
            "chosen_tokens": chosen_tok,
            "rejected_tokens": rej_tok,
            "bloat_ratio": round(ratio, 3),
            "chosen_sample_idx": chosen_sidx,
            "rejected_sample_idx": rej_sidx,
            "rejected_finish_reason": rej_fin or "stop",
            "domain": str(base_rec.get("domain") or base_rec.get("subject") or "general"),
        }

        if dpo_format == "swift":
            row = {
                "uuid": uid,
                "messages": full_msgs,
                "rejected_response": rej_resp_str,
                "metadata": meta,
            }
        elif dpo_format == "openai":
            row = {
                "uuid": uid,
                "messages": prompt_msgs,
                "chosen": chosen_turn,
                "rejected": rejected_turn,
                "metadata": meta,
            }
        else:
            row = {
                "uuid": uid,
                "messages": full_msgs,
                "chosen": chosen_turn,
                "rejected": rejected_turn,
                "rejected_response": rej_resp_str,
                "metadata": meta,
            }
        if base_rec.get("images"):
            row["images"] = list(base_rec["images"])

        pairs.append(row)
        stats[f"paired:{pair_kind}"] += 1

    summary = {
        "distinct_uuids_scanned": len(grouped_items),
        "stop_dpo_pairs_built": len(pairs),
        "dpo_format": dpo_format,
        "min_bloat_ratio": min_bloat_ratio,
        "min_rejected_tokens": min_rejected_tokens,
        "breakdown": dict(stats),
    }
    return {"pairs": pairs, "summary": summary}


# ---------------------------------------------------------------------------
# Built-In Offline Self-Test (`--selftest`)
# ---------------------------------------------------------------------------
def run_selftest() -> dict[str, Any]:
    """Deterministic self-test verifying all 4 hygiene layers, sibling swap, and Stop-DPO pairing."""
    failures: list[str] = []

    def _check(cond: bool, name: str) -> None:
        if not cond:
            failures.append(name)

    long_filler = " ".join(
        f"Step {i}: Derive canonical momentum_{i} across mode_{i * 3 + 1}, integrate flux_{i * 5 + 2}, and check boundary_{i * 7 + 3}."
        for i in range(50)
    )

    # 1. Layer 1: stem-absent hint/spec/note/developer said/in thinker
    iss_l1 = check_4layer_scaffold_hygiene(
        f"As the hint and notes suggest, developer said in thinker to apply gauge symmetry. {long_filler}",
        "Final Answer: \\boxed{42}",
        raw_prompt="Compute the conserved Noether charge Q.",
        is_rescued=True,
    )
    _check(any("layer1_" in x for x in iss_l1), "layer1_blocks_stem_absent_scaffold_words")

    # Stem-native "Hint:" in raw problem stem must NOT trigger `layer1_stem_absent_word:hint`
    iss_native_hint = check_4layer_scaffold_hygiene(
        f"Using the hint equation sin(x) ~ x for small oscillations in the problem: {long_filler}",
        "Final Answer: \\boxed{2}",
        raw_prompt="Find the period ratio. Hint: Use sin(x) ~ x for small angular displacements.",
        is_rescued=True,
    )
    _check(not iss_native_hint, f"stem_native_hint_allowed:{iss_native_hint}")

    # 2. Layer 2: stripped spec_bullets 4-gram quote & prompt attribution
    bullets = [
        "Decouple the two catalytic manifolds via steady-state intermediate complex balance.",
        "Express total turnover frequency in reciprocal seconds before taking ratios.",
    ]
    iss_l2_quote = check_4layer_scaffold_hygiene(
        f'We recall that "steady-state intermediate complex balance" governs coupling. {long_filler}',
        "Final Answer: \\boxed{2.78e-6}",
        raw_prompt="Compute the net coupling turnover rate.",
        stripped_spec_bullets=bullets,
        is_rescued=True,
    )
    _check(any("layer2_stripped_spec_quote" in x for x in iss_l2_quote), "layer2_blocks_4gram_quote")

    iss_l2_attr = check_4layer_scaffold_hygiene(
        f"The provided text in the prompt includes some generic statements about pie charts. {long_filler}",
        "Final Answer: \\boxed{Dark blue}",
        raw_prompt="Which legend category has the largest share?",
        stripped_spec_bullets=["Compare legend swatch RGB saturation across pie sectors."],
        is_rescued=True,
    )
    _check(any("layer2_" in x for x in iss_l2_attr), "layer2_blocks_prompt_attribution")

    # 3. Layer 3: paraphrased spec-presence acknowledgment
    iss_l3 = check_4layer_scaffold_hygiene(
        f"They've provided several key statements that outline the stratification mechanism. {long_filler}",
        "Thermal stratification between the epilimnion and hypolimnion drives retention.",
        raw_prompt="Explain multi-decadal hydrophobic organochlorine persistence in deep cold lakes.",
        stripped_spec_bullets=["Analyze seasonal vertical mixing across thermal layers."],
        is_rescued=True,
    )
    _check(any("layer3_paraphrased_spec_ack" in x for x in iss_l3), "layer3_blocks_paraphrased_spec_ack")

    # 4. Layer 4: min_thinking_tokens >= 500 AND atomic_rubric Gold domain-noun verification
    iss_l4_shallow = check_4layer_scaffold_hygiene(
        "Short thought deriving epilimnion and hypolimnion thermal stratification quickly in 20 tokens." * 2,
        "Thermal stratification between the epilimnion and hypolimnion limits vertical mixing.",
        raw_prompt="Explain multi-decadal organochlorine persistence in deep lakes.",
        is_rescued=True,
        thinking_tokens=199,
        min_thinking_tokens=500,
        is_atomic_rubric=True,
        gold="Thermal stratification between the epilimnion and hypolimnion limits vertical mixing.",
    )
    _check(any("layer4_shallow_thinking_tokens" in x for x in iss_l4_shallow), "layer4_blocks_shallow_rtok_lt_500")

    iss_l4_drift = check_4layer_scaffold_hygiene(
        long_filler,
        "A two-box compartment model coupling surface water and benthic sediment resuspension explains persistence.",
        raw_prompt="Explain multi-decadal organochlorine persistence in deep lakes.",
        is_rescued=True,
        thinking_tokens=950,
        min_thinking_tokens=500,
        is_atomic_rubric=True,
        gold="Thermal stratification between the epilimnion and hypolimnion limits vertical mixing.",
    )
    _check(any("layer4_rubric_" in x for x in iss_l4_drift), "layer4_blocks_compartment_substitution_drift")

    # 5. Sibling-rollout auto-swap in `audit_rescued_records`
    rescued_batch = [
        {
            "uuid": "selftest-swap-001",
            "raw_prompt": "Compute the catalytic rate constant k.",
            "gold": "42",
            "spec_bullets": bullets,
            "messages": [
                {"role": "user", "content": "Compute the catalytic rate constant k.\n\n" + "\n".join(bullets)},
                {
                    "role": "assistant",
                    "reasoning_content": f'The prompt states "steady-state intermediate complex balance". {long_filler} Thus 42.',
                    "content": "Final Answer: \\boxed{42}",
                },
            ],
            "metadata": {"selected_rtok": 720, "sample_idx": 0},
            "sibling_rollouts": [
                {
                    "sample_idx": 1,
                    "passed": True,
                    "finish_reason": "stop",
                    "reasoning_tokens": 840,
                    "reasoning_content": f"{long_filler} Solving the coupled rate equations yields k = 42.",
                    "content": "Final Answer: \\boxed{42}",
                }
            ],
        }
    ]
    audit_res = audit_rescued_records(rescued_batch, min_thinking_tokens=500)
    _check(audit_res["summary"]["clean_admitted"] == 1, "sibling_swap_admitted_1")
    _check(audit_res["summary"]["swapped_to_clean_sibling"] == 1, "sibling_swap_counted_1")
    if audit_res["clean"]:
        saved_u = audit_res["clean"][0]["messages"][0]["content"]
        _check(saved_u == "Compute the catalytic rate constant k.", "sibling_swap_strips_user_scaffold")

    # 6. Zero-cost `Stop-DPO` pair builder (truncation loop + >=2.0x bloated failure)
    dpo_input = [
        {
            "uuid": "selftest-dpo-trunc",
            "prompt": "Find the ground-state eigenvalue E0.",
            "gold": "13.6",
            "rollouts": [
                {
                    "sample_idx": 0,
                    "passed": True,
                    "finish_reason": "stop",
                    "reasoning_tokens": 600,
                    "reasoning_content": f"{long_filler} Hence E0 = 13.6.",
                    "content": "Final Answer: \\boxed{13.6}",
                },
                {
                    "sample_idx": 1,
                    "passed": False,
                    "finish_reason": "length",
                    "reasoning_tokens": 49152,
                    "reasoning_content": ("Potential unit issue: wait, let me re-check conversion factor. " * 120),
                    "content": "",
                },
            ],
        },
        {
            "uuid": "selftest-dpo-bloat",
            "prompt": "Evaluate the contour residue R.",
            "gold": "7",
            "rollouts": [
                {
                    "sample_idx": 0,
                    "passed": True,
                    "finish_reason": "stop",
                    "reasoning_tokens": 500,
                    "reasoning_content": f"{long_filler} Residue R = 7.",
                    "content": "Final Answer: \\boxed{7}",
                },
                {
                    "sample_idx": 1,
                    "passed": False,
                    "finish_reason": "stop",
                    "reasoning_tokens": 1450,
                    "reasoning_content": ("Exploring branch cut detours and redundant series terms... " * 90),
                    "content": "Final Answer: \\boxed{0}",
                },
            ],
        },
    ]
    dpo_res = build_stop_dpo_pairs(dpo_input, min_bloat_ratio=2.0)
    _check(dpo_res["summary"]["stop_dpo_pairs_built"] == 2, f"stop_dpo_built_2:{dpo_res['summary']}")
    if len(dpo_res["pairs"]) == 2:
        p0 = dpo_res["pairs"][0]
        _check(
            not p0["rejected_response"].endswith("</think>\n"),
            "truncated_rejected_keeps_authentic_unclosed_think",
        )

    return {
        "passed": len(failures) == 0,
        "checks_run": 11,
        "failed": len(failures),
        "failures": failures,
    }


# ---------------------------------------------------------------------------
# File I/O & CLI Entrypoint
# ---------------------------------------------------------------------------
def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(ln)
        for ln in path.read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def main(argv: list[str] | None = None) -> int:
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    if "--selftest" in raw_argv or (raw_argv and raw_argv[0] == "selftest"):
        st = run_selftest()
        print(json.dumps(st, indent=2, ensure_ascii=False))
        return 0 if st["passed"] else 1

    ap = argparse.ArgumentParser(
        description="4-Layer Stripped-Scaffold Zero-Trace Hygiene Gate + Zero-Cost Stop-DPO Pair Builder."
    )
    ap.add_argument("--selftest", action="store_true", help="Run built-in offline regression self-test")
    sub = ap.add_subparsers(dest="cmd", required=True)

    # Subcommand 1: audit-rescued
    p_aud = sub.add_parser(
        "audit-rescued",
        help="Audit rescued 0/k SFT rows across all 4 stripped-scaffold hygiene layers + auto-swap clean siblings",
    )
    p_aud.add_argument("--input", type=Path, required=True, help="Input rescued SFT or rescue-rollout JSONL")
    p_aud.add_argument("--clean-out", type=Path, required=True, help="Output spotless closed-book SFT JSONL")
    p_aud.add_argument("--rejected-out", type=Path, default=None, help="Optional rejected items audit JSONL")
    p_aud.add_argument("--specs-jsonl", type=Path, default=None, help="Optional JSONL mapping uuid -> spec_bullets")
    p_aud.add_argument(
        "--sibling-rollouts",
        type=Path,
        default=None,
        help="Optional flat/grouped rescue rollouts JSONL for sibling auto-swap",
    )
    p_aud.add_argument("--min-thinking-tokens", type=int, default=500, help="Floor on rescued thinking tokens (default: 500)")
    p_aud.add_argument("--min-gold-noun-recall", type=float, default=0.5, help="Min Gold domain-noun recall on atomic_rubric")
    p_aud.add_argument("--report", type=Path, default=None, help="Optional JSON summary report path")

    # Subcommand 2: build-stop-dpo
    p_dpo = sub.add_parser(
        "build-stop-dpo",
        help="Build zero-cost Stop-DPO pairs (shortest clean passing vs truncated/bloated failed rollout on same uuid)",
    )
    p_dpo.add_argument("--input", type=Path, required=True, help="Input Pass@k or rescue rollouts JSONL")
    p_dpo.add_argument("--output", type=Path, required=True, help="Output Stop-DPO JSONL")
    p_dpo.add_argument(
        "--baseline-rollouts",
        type=Path,
        default=None,
        help="Optional baseline Pass@k rollouts JSONL to pair rescued chosen traces against baseline truncations",
    )
    p_dpo.add_argument("--min-bloat-ratio", type=float, default=2.0, help="Min rejected/chosen token ratio for non-truncated bloat (default: 2.0)")
    p_dpo.add_argument("--min-rejected-tokens", type=int, default=200, help="Min rejected rollout tokens (default: 200)")
    p_dpo.add_argument("--dpo-format", choices=("dual", "swift", "openai"), default="dual", help="Output schema (default: dual)")
    p_dpo.add_argument("--report", type=Path, default=None, help="Optional JSON summary report path")

    args = ap.parse_args(raw_argv)

    if args.cmd == "audit-rescued":
        recs = _load_jsonl(args.input)
        specs_map: dict[str, list[str]] = {}
        if args.specs_jsonl and args.specs_jsonl.exists():
            for sr in _load_jsonl(args.specs_jsonl):
                specs_map[ensure_uuid(sr)] = extract_spec_bullets(sr)

        sib_map: dict[str, list[dict[str, Any]]] = defaultdict(list)
        if args.sibling_rollouts and args.sibling_rollouts.exists():
            for rr in _load_jsonl(args.sibling_rollouts):
                uid = ensure_uuid(rr)
                if isinstance(rr.get("rollouts"), list):
                    sib_map[uid].extend(x for x in rr["rollouts"] if isinstance(x, dict))
                else:
                    sib_map[uid].append(rr)

        res = audit_rescued_records(
            recs,
            specs_by_uuid=specs_map or None,
            siblings_by_uuid=sib_map or None,
            min_thinking_tokens=args.min_thinking_tokens,
            min_gold_noun_recall=args.min_gold_noun_recall,
        )
        _write_jsonl(args.clean_out, res["clean"])
        if args.rejected_out is not None:
            _write_jsonl(args.rejected_out, res["rejected"])
        if args.report is not None:
            args.report.parent.mkdir(parents=True, exist_ok=True)
            args.report.write_text(json.dumps(res["summary"], indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(json.dumps(res["summary"], indent=2, ensure_ascii=False))
        return 0

    if args.cmd == "build-stop-dpo":
        recs = _load_jsonl(args.input)
        extra_map: dict[str, list[dict[str, Any]]] = defaultdict(list)
        if args.baseline_rollouts and args.baseline_rollouts.exists():
            for br in _load_jsonl(args.baseline_rollouts):
                uid = ensure_uuid(br)
                if isinstance(br.get("rollouts"), list):
                    extra_map[uid].extend(x for x in br["rollouts"] if isinstance(x, dict))
                else:
                    extra_map[uid].append(br)

        res = build_stop_dpo_pairs(
            recs,
            extra_rollouts_by_uuid=extra_map or None,
            min_bloat_ratio=args.min_bloat_ratio,
            min_rejected_tokens=args.min_rejected_tokens,
            dpo_format=args.dpo_format,
        )
        _write_jsonl(args.output, res["pairs"])
        if args.report is not None:
            args.report.parent.mkdir(parents=True, exist_ok=True)
            args.report.write_text(json.dumps(res["summary"], indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(json.dumps(res["summary"], indent=2, ensure_ascii=False))
        return 0

    return 0


if __name__ == "__main__":
    sys.exit(main())
