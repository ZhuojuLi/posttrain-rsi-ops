#!/usr/bin/env python3
"""Crash-Safe Competence-Band Router + D² Diversity Coreset Sampler + TV & Replay Auditor.

Zero external dependencies (pure Python 3.10+ stdlib; imports sibling `typed_verifier.py`
for multi-domain deterministic answer grading).

Core Mechanisms:
  1. Crash-Safe I/O & Deterministic Lineage:
     - Exclusive non-blocking `fcntl.flock(LOCK_EX | LOCK_NB)` guard + interrupted partial-tail
       `truncate()` recovery.
     - Deterministic UUIDv5 `uuid` assignment (`uuid5(NAMESPACE, f"{source}:{id}:{sha256(prompt)[:16]}")`),
       preserved end-to-end across all routing queues and manifests.
  2. Competence-Band Router (`Pass@k` + Exact `k=16` Binomial MCQ Chance Filter):
     - Hard-excludes frozen Holdout / Proxy-Dev items by BOTH `uuid`/`id` AND normalized prompt SHA256.
     - `0/k` (`c == 0`) -> `blind_teacher_audit_and_arm_a_v2_queue.jsonl` (never force-fit unverified
       community golds; require independent blind teacher solve before Pink-Elephant-free Arm A v2 rescue).
     - `mcq` at chance (`P(X >= c | Binom(n, 1/m)) >= alpha`, default `alpha=0.10`) ->
       `diagnose_mcq_chance.jsonl` (blocks lucky-guess MCQs from polluting SFT or RLVR).
     - `1..(k-1)/k` Boundary ZPD (above chance, `< easy_threshold`) -> deterministic **50/50 split by
       `uuid` SHA256 hash** (`SFT ∩ RLVR = ∅`):
       * SFT half: keeps shortest passing trace clearing `META_LEAK_RE`, degeneracy check,
         deterministic verifier, AND Reasoning->Answer Consistency Check.
       * RLVR half (plus SFT-half items lacking a clean trace if RL-eligible): enters `rlvr_pool.jsonl`.
     - `k/k` (`>= easy_threshold`) Easy -> drops excess, selecting `<= 10%` of SFT main count via
       stratified **D² diversity coreset sampling** as anti-pendulum anchors.
  3. Lightweight Hashed TF-IDF / Precomputed-Embedding D² Coreset Sampler:
     - Deterministic `blake2b`-hashed L2-normalized word+bigram TF-IDF vectors (or precomputed dense
       `"embedding"` vectors) + k-means++ `D²` seeding (`P(x) ∝ min_c ||v_x - v_c||^2`).
     - Reports hidden-attribute Total Variation drift (`TV(P, Q) = 0.5 * sum |P(v) - Q(v)|`) and emits
       cryptographic `candidate_digest`, `policy_digest`, and `selected_uuids_digest` for 100% replay verification.

CLI:
  python3 partition_and_d2_curate.py partition --input candidates_passk.jsonl --out-dir ./routed_pack
  python3 partition_and_d2_curate.py d2-sample --input pool.jsonl --out-dir ./coreset --sample-ratio 0.20 --tv-attrs domain,difficulty
  python3 partition_and_d2_curate.py verify-replay --input pool.jsonl --manifest ./coreset/replay_manifest.json
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import random
import re
import sys
from typing import Any, Callable
import uuid

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import scaffold_hygiene_and_stop_dpo as sh_mod  # noqa: E402
import typed_verifier as tv_mod  # noqa: E402

CLOSED_LOOP_UUID_NS = uuid.UUID("9a4c6e28-3f15-5b8d-a24e-7c91d8e504f2")

META_LEAK_RE = sh_mod.META_LEAK_RE
BRAND_LEAK_RE = sh_mod.BRAND_LEAK_RE
PARAPHRASED_SPEC_ACK_RE = sh_mod.PARAPHRASED_SPEC_ACK_RE
PROMPT_SCAFFOLD_ATTRIBUTION_RE = sh_mod.PROMPT_SCAFFOLD_ATTRIBUTION_RE

GUESS_PHRASE_RE = re.compile(
    r"\b(?:just\s+guess|guess\s+randomly|pick\s+randomly|random\s+guess|coin\s+flip|arbitrarily\s+choose|blindly\s+pick)\b",
    re.I,
)

WORD_TOK_RE = re.compile(r"[a-z0-9_]+|[\u4e00-\u9fff]")


# ---------------------------------------------------------------------------
# Lineage, Fingerprints & Crash-Safe File Locking
# ---------------------------------------------------------------------------
def extract_prompt_text(record: dict[str, Any]) -> str:
    for key in ("prompt", "question", "problem", "problem_description"):
        if isinstance(record.get(key), str) and record[key].strip():
            return record[key].strip()
    if isinstance(record.get("item"), dict):
        return extract_prompt_text(record["item"])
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


def prompt_norm_sha256(prompt: str) -> str:
    norm = re.sub(r"\s+", " ", (prompt or "").strip().lower())
    return hashlib.sha256(norm.encode("utf-8")).hexdigest()


def ensure_uuid(record: dict[str, Any], *, namespace: uuid.UUID = CLOSED_LOOP_UUID_NS) -> str:
    """Return existing non-empty `uuid` or assign a deterministic UUIDv5."""
    existing = record.get("uuid")
    if isinstance(existing, str) and existing.strip():
        return existing.strip()
    source = str(record.get("source") or record.get("pool") or "default").strip()
    raw_id = str(record.get("id") or record.get("qid") or record.get("problem_id") or "").strip()
    p_txt = extract_prompt_text(record)
    p_hash16 = hashlib.sha256(p_txt.encode("utf-8")).hexdigest()[:16]
    uid = str(uuid.uuid5(namespace, f"{source}:{raw_id}:{p_hash16}"))
    record["uuid"] = uid
    return uid


def deterministic_hash_fraction(salt: str, uid: str) -> float:
    digest = hashlib.sha256(f"{salt}:{uid}".encode("utf-8")).hexdigest()
    return int(digest[:8], 16) / 0xFFFFFFFF


class CrashSafeAppendWriter:
    """Exclusive `fcntl.flock` JSONL writer with partial-tail `truncate()` recovery and UUID resume."""

    def __init__(self, output_path: Path) -> None:
        self.output_path = Path(output_path)
        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        self.lock_path = self.output_path.with_suffix(self.output_path.suffix + ".lock")
        self._lock_fh: Any = None
        self._out_fh: Any = None
        self.completed_uuids: set[str] = set()
        self.truncated_partial_bytes: int = 0

    def __enter__(self) -> "CrashSafeAppendWriter":
        self._lock_fh = self.lock_path.open("a+", encoding="utf-8")
        try:
            fcntl.flock(self._lock_fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            self._lock_fh.close()
            raise RuntimeError(f"Output file is locked by another active process: {self.output_path}") from exc

        if not self.output_path.exists():
            self.output_path.write_bytes(b"")

        self._out_fh = self.output_path.open("r+b")
        last_good_offset = 0
        while True:
            offset = self._out_fh.tell()
            raw = self._out_fh.readline()
            if not raw:
                break
            if not raw.endswith(b"\n"):
                # Interrupted partial write at tail -> truncate back cleanly
                self.truncated_partial_bytes = len(raw)
                self._out_fh.truncate(offset)
                self._out_fh.seek(offset)
                break
            stripped = raw.strip()
            if not stripped:
                last_good_offset = self._out_fh.tell()
                continue
            try:
                obj = json.loads(stripped.decode("utf-8"))
                if isinstance(obj, dict) and isinstance(obj.get("uuid"), str):
                    self.completed_uuids.add(obj["uuid"])
                last_good_offset = self._out_fh.tell()
            except (UnicodeDecodeError, json.JSONDecodeError):
                # Corrupted trailing line -> truncate to last verified offset
                cur_end = self._out_fh.tell()
                self.truncated_partial_bytes = cur_end - last_good_offset
                self._out_fh.truncate(last_good_offset)
                self._out_fh.seek(last_good_offset)
                break

        self._out_fh.seek(0, os.SEEK_END)
        return self

    def write_record(self, record: dict[str, Any]) -> None:
        uid = ensure_uuid(record)
        payload = (json.dumps(record, ensure_ascii=False) + "\n").encode("utf-8")
        self._out_fh.write(payload)
        self._out_fh.flush()
        self.completed_uuids.add(uid)

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        if self._out_fh is not None:
            self._out_fh.flush()
            self._out_fh.close()
            self._out_fh = None
        if self._lock_fh is not None:
            try:
                fcntl.flock(self._lock_fh.fileno(), fcntl.LOCK_UN)
            finally:
                self._lock_fh.close()
                self._lock_fh = None


# ---------------------------------------------------------------------------
# Exact Binomial MCQ Chance Filter & Competence-Band Classification
# ---------------------------------------------------------------------------
def binom_upper_tail(n: int, c: int, p_guess: float) -> float:
    """Exact upper-tail `P(X >= c)` for `X ~ Binomial(n, p_guess)`."""
    if c <= 0:
        return 1.0
    if c > n or p_guess <= 0.0:
        return 0.0
    if p_guess >= 1.0:
        return 1.0
    total = 0.0
    for k in range(c, n + 1):
        total += math.comb(n, k) * (p_guess ** k) * ((1.0 - p_guess) ** (n - k))
    return min(1.0, max(0.0, total))


def classify_competence_band(
    item: dict[str, Any],
    n: int,
    c: int,
    *,
    alpha: float = 0.10,
    easy_threshold: float = 0.75,
    min_mcq_k: int = 16,
    strict_k16_mcq: bool = False,
) -> dict[str, Any]:
    """Classify an item into `blindspot_0_of_k`, `diagnose_mcq_chance`, `pending_k16_mcq`, `boundary_zpd`, or `easy_anchor_pool`."""
    if n <= 0:
        raise ValueError("Number of trials `n` must be >= 1")
    c = max(0, min(n, c))
    opts = tv_mod.options_from(item)
    vtype = tv_mod.infer_vtype(item)
    is_mcq = (vtype == "mcq") and (len(opts) >= 2)
    m = len(opts) if is_mcq else 0
    p_hat = c / n

    if is_mcq:
        p_guess = 1.0 / m
        p_adj = max(0.0, (p_hat - p_guess) / (1.0 - p_guess))
        p_val = binom_upper_tail(n, c, p_guess)
        above_chance = p_val < alpha
    else:
        p_guess = 0.0
        p_adj = p_hat
        p_val = 0.0 if c > 0 else 1.0
        above_chance = c > 0

    if c == 0:
        band = "blindspot_0_of_k"
    elif is_mcq and strict_k16_mcq and n < min_mcq_k and c < n:
        band = "pending_k16_mcq"
    elif is_mcq and not above_chance:
        band = "diagnose_mcq_chance"
    elif c == n or (n >= 8 and p_adj >= easy_threshold):
        band = "easy_anchor_pool"
    else:
        band = "boundary_zpd"

    return {
        "n": n,
        "c": c,
        "vtype": vtype,
        "is_mcq": is_mcq,
        "n_options": m,
        "p_hat": round(p_hat, 4),
        "p_guess": round(p_guess, 4),
        "p_adj": round(p_adj, 4),
        "p_value_vs_chance": round(p_val, 6),
        "above_chance": above_chance,
        "band": band,
    }


# ---------------------------------------------------------------------------
# Trace Hygiene, META_LEAK_RE & Reasoning->Answer Consistency Check
# ---------------------------------------------------------------------------
def _has_ngram_loop(text: str, n: int = 10, max_repeats: int = 8) -> bool:
    words = text.lower().split()
    if len(words) < n * max_repeats:
        return False
    counts: Counter[tuple[str, ...]] = Counter()
    # Stride by 2 on very long texts for speed while still catching loops reliably
    step = 2 if len(words) > 10000 else 1
    for i in range(0, len(words) - n + 1, step):
        g = tuple(words[i : i + n])
        counts[g] += 1
        if counts[g] >= max_repeats:
            return True
    return False


def check_trace_hygiene_and_consistency(
    item: dict[str, Any],
    reasoning: str,
    content: str,
    *,
    min_think_chars: int = 80,
    max_think_chars: int = 240000,
    require_reasoning_anchor: bool = True,
    check_brand_leak: bool = True,
    stripped_spec_bullets: list[str] | None = None,
    is_rescued: bool = False,
    thinking_tokens: int | None = None,
    min_thinking_tokens: int = 500,
    llm_consistency_fn: Callable[[dict[str, Any], str, str], bool] | None = None,
) -> tuple[bool, str]:
    """Validate candidate SFT trace via 4-layer scaffold hygiene, verifier pass, and reasoning->answer consistency."""
    rc, ct = sh_mod.split_reasoning_and_content(reasoning or "", content or "")

    if len(rc) < min_think_chars:
        return False, "short_or_empty_think"
    if len(rc) > max_think_chars:
        return False, "overlong_think_chars"
    if not ct:
        return False, "empty_visible_answer"
    if "<think>" in rc.lower() or "</think>" in rc.lower():
        return False, "nested_think_tag_in_reasoning"
    if "<think>" in ct.lower() or "</think>" in ct.lower():
        return False, "leaked_think_tag_in_answer"
    if ct.count("```") % 2 != 0:
        return False, "unclosed_code_fence"

    bullets = stripped_spec_bullets if stripped_spec_bullets is not None else (sh_mod.extract_spec_bullets(item) or None)
    rescued_flag = is_rescued or bool(bullets) or (
        str((item.get("metadata") or {}).get("sft_source") or "").startswith("arm_a_v2")
    )
    hyg_issues = sh_mod.check_4layer_scaffold_hygiene(
        rc,
        ct,
        raw_prompt=extract_prompt_text(item),
        stripped_spec_bullets=bullets,
        is_rescued=rescued_flag,
        thinking_tokens=thinking_tokens,
        min_thinking_tokens=min_thinking_tokens,
        min_think_chars=min_think_chars,
        is_atomic_rubric=sh_mod.is_atomic_rubric_item(item),
        gold=sh_mod.extract_gold(item),
        check_brand_leak=check_brand_leak,
    )
    if hyg_issues:
        first = hyg_issues[0]
        if first.startswith("layer1_meta_leak:"):
            return False, "meta_leak"
        if first.startswith("layer1_brand_leak:"):
            return False, "brand_leak"
        if first.startswith("layer3_paraphrased_spec_ack:"):
            return False, "paraphrased_spec_ack"
        return False, first

    # Check final answer against deterministic verifier if item is rule/rubric verifiable
    vtype = tv_mod.infer_vtype(item)
    full_resp = f"<think>\n{rc}\n</think>\n\n{ct}"
    vres = tv_mod.verify(item, full_resp)
    if vtype in tv_mod.ALL_VERIFIABLE_TYPES and vres["reward"] <= 0:
        return False, f"fails_verifier:{vres['method']}"

    # Reasoning -> Answer Consistency Check
    tail_window = rc[-2000:]
    if GUESS_PHRASE_RE.search(tail_window):
        return False, "inconsistent_explicit_guess"

    if require_reasoning_anchor and vtype in tv_mod.RL_RULE_TYPES:
        pred_raw = vres.get("pred") or tv_mod.extract_final(full_resp)
        tail_norm = tv_mod.norm_text(tail_window)
        if vtype == "mcq":
            letter = tv_mod._mcq_letter(item, pred_raw)
            if letter:
                # Reject if final sentence explicitly concludes a different option letter
                last_350 = rc[-350:]
                concl_m = re.findall(
                    r"(?:correct\s+(?:answer|option|choice)\s+is|therefore[,\s]+(?:choose|select|option)|final\s+choice\s+is)\s*\(?([A-J])\)?(?!\w)",
                    last_350,
                    flags=re.I,
                )
                if concl_m and concl_m[-1].upper() != letter:
                    return False, f"inconsistent_mcq_switch:{concl_m[-1].upper()}_vs_{letter}"
                opt_map = tv_mod.option_texts(item)
                opt_txt_norm = tv_mod.norm_text(opt_map.get(letter, ""))
                has_letter_ref = bool(re.search(rf"\b(?:option|choice)?\s*\(?{letter}\)?\b", tail_window, re.I))
                has_text_ref = bool(opt_txt_norm and opt_txt_norm in tail_norm)
                if not (has_letter_ref or has_text_ref):
                    return False, "inconsistent_mcq_unanchored"
        elif vtype in ("integer", "numeric", "short_str"):
            p_norm = tv_mod.norm_text(pred_raw)
            pv, _ = tv_mod.parse_number(pred_raw)
            anchored = False
            if p_norm and p_norm in tail_norm:
                anchored = True
            elif pv is not None:
                # Check common numeric formatting representations (int, 2dp, 3sig, percentage)
                probes = {
                    str(int(round(pv))) if abs(pv - round(pv)) < 1e-6 else f"{pv:.4g}",
                    f"{pv:.2f}",
                    f"{pv:.3g}",
                }
                if any(pr in tail_window for pr in probes if pr):
                    anchored = True
            if not anchored:
                return False, "inconsistent_answer_unanchored_in_reasoning"

    if llm_consistency_fn is not None:
        if not llm_consistency_fn(item, rc, ct):
            return False, "inconsistent_llm_audit"

    return True, "ok"


# ---------------------------------------------------------------------------
# Hashed TF-IDF / Embedding D² Diversity Coreset Sampler & TV Drift Report
# ---------------------------------------------------------------------------
def _tokenize_for_tfidf(text: str) -> list[str]:
    toks = WORD_TOK_RE.findall((text or "").lower())
    if len(toks) >= 2:
        bigrams = [f"{toks[i]}_{toks[i + 1]}" for i in range(min(len(toks) - 1, 512))]
        return toks[:1024] + bigrams
    return toks


def _stable_feature_bucket(tok: str, dim: int) -> tuple[int, float]:
    h = hashlib.blake2b(tok.encode("utf-8"), digest_size=8).digest()
    val = int.from_bytes(h, "little")
    idx = val % dim
    sign = 1.0 if ((val >> 63) & 1) == 0 else -1.0
    return idx, sign


def compute_tfidf_vectors(records: list[dict[str, Any]], *, dim: int = 256) -> list[list[float]]:
    """Return L2-normalized dense vectors from precomputed `embedding` or zero-dep hashed TF-IDF."""
    if not records:
        return []
    if all(isinstance(r.get("embedding"), list) and len(r["embedding"]) > 0 for r in records):
        vecs: list[list[float]] = []
        for r in records:
            raw = [float(x) for x in r["embedding"]]
            norm = math.sqrt(sum(x * x for x in raw)) or 1.0
            vecs.append([x / norm for x in raw])
        return vecs

    doc_tokens: list[Counter[str]] = []
    df: Counter[str] = Counter()
    for r in records:
        txt = extract_prompt_text(r)
        # Include domain/subject metadata token gently if present
        meta_tag = str(r.get("domain") or r.get("subject") or r.get("pool") or "")
        c = Counter(_tokenize_for_tfidf(f"{meta_tag} {txt}"))
        doc_tokens.append(c)
        for tok in c:
            df[tok] += 1

    n_docs = len(records)
    vecs = []
    for c in doc_tokens:
        v = [0.0] * dim
        for tok, tf in c.items():
            idf = math.log((n_docs + 1.0) / (df[tok] + 1.0)) + 1.0
            weight = (1.0 + math.log(tf)) * idf
            b_idx, sign = _stable_feature_bucket(tok, dim)
            v[b_idx] += sign * weight
        norm = math.sqrt(sum(x * x for x in v))
        if norm > 0:
            v = [x / norm for x in v]
        else:
            v[0] = 1.0
        vecs.append(v)
    return vecs


def _sq_dist_unit(u: list[float], v: list[float]) -> float:
    dot = sum(a * b for a, b in zip(u, v))
    return max(0.0, 2.0 * (1.0 - dot))


def d2_coreset_indices(vectors: list[list[float]], k: int, *, seed: int = 20261210) -> list[int]:
    """Deterministic k-means++ D² diversity seeding returning `k` distinct indices in selection order."""
    n = len(vectors)
    if k <= 0 or n == 0:
        return []
    if k >= n:
        return list(range(n))

    rng = random.Random(seed)
    first = rng.randrange(n)
    selected = [first]
    chosen_mask = [False] * n
    chosen_mask[first] = True

    first_vec = vectors[first]
    min_d2 = [_sq_dist_unit(vectors[i], first_vec) for i in range(n)]
    min_d2[first] = 0.0

    for _ in range(1, k):
        total_w = sum(min_d2[i] for i in range(n) if not chosen_mask[i])
        if total_w <= 1e-12:
            remaining = [i for i in range(n) if not chosen_mask[i]]
            nxt = remaining[rng.randrange(len(remaining))]
        else:
            thresh = rng.random() * total_w
            acc = 0.0
            nxt = -1
            for i in range(n):
                if chosen_mask[i]:
                    continue
                acc += min_d2[i]
                if acc >= thresh:
                    nxt = i
                    break
            if nxt < 0:
                nxt = next(i for i in range(n - 1, -1, -1) if not chosen_mask[i])

        selected.append(nxt)
        chosen_mask[nxt] = True
        min_d2[nxt] = 0.0
        c_vec = vectors[nxt]
        for i in range(n):
            if not chosen_mask[i]:
                d2 = _sq_dist_unit(vectors[i], c_vec)
                if d2 < min_d2[i]:
                    min_d2[i] = d2

    return selected


def _extract_attr(rec: dict[str, Any], key: str) -> str:
    if key in rec and rec[key] is not None:
        return str(rec[key])
    for sub in ("meta", "metadata", "item"):
        if isinstance(rec.get(sub), dict) and rec[sub].get(key) is not None:
            return str(rec[sub][key])
    return "UNKNOWN"


def compute_tv_distance(
    keep_records: list[dict[str, Any]],
    selected_records: list[dict[str, Any]],
    attr_keys: list[str],
) -> dict[str, float]:
    """Compute exact Total Variation distance `0.5 * sum_v |P_keep(v) - P_sel(v)|` per attribute."""
    if not keep_records or not selected_records:
        return {k: 0.0 for k in attr_keys}
    n_k = len(keep_records)
    n_s = len(selected_records)
    out: dict[str, float] = {}
    for attr in attr_keys:
        ck = Counter(_extract_attr(r, attr) for r in keep_records)
        cs = Counter(_extract_attr(r, attr) for r in selected_records)
        vocab = set(ck.keys()) | set(cs.keys())
        tv = 0.5 * sum(abs((ck[v] / n_k) - (cs[v] / n_s)) for v in vocab)
        out[attr] = round(tv, 6)
    return out


def stratified_d2_sample(
    records: list[dict[str, Any]],
    k: int,
    *,
    seed: int = 20261210,
    stratify_by: list[str] | None = None,
    tfidf_dim: int = 256,
    tv_attrs: list[str] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Select `k` diverse records via (optionally stratified) D² sampling + compute TV & replay digests."""
    for r in records:
        ensure_uuid(r)

    # Canonical sort by UUID before digesting & sampling so file-order jitter cannot break replay
    ordered = sorted(records, key=lambda r: r["uuid"])
    n = len(ordered)
    k = max(0, min(k, n))

    cand_entries = [f"{r['uuid']}:{prompt_norm_sha256(extract_prompt_text(r))}" for r in ordered]
    candidate_digest = hashlib.sha256("\n".join(cand_entries).encode("utf-8")).hexdigest()

    policy_obj = {
        "sampler": "stratified_d2_v1",
        "k": k,
        "seed": seed,
        "stratify_by": sorted(stratify_by) if stratify_by else [],
        "tfidf_dim": tfidf_dim,
    }
    policy_digest = hashlib.sha256(
        json.dumps(policy_obj, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()

    vectors = compute_tfidf_vectors(ordered, dim=tfidf_dim)

    if not stratify_by:
        idxs = d2_coreset_indices(vectors, k, seed=seed)
        selected = [ordered[i] for i in idxs]
    else:
        strata: dict[str, list[int]] = defaultdict(list)
        for idx, r in enumerate(ordered):
            s_key = "|".join(_extract_attr(r, sk) for sk in stratify_by)
            strata[s_key].append(idx)

        # Largest-Remainder (Hamilton) proportional allocation
        exact_quotas = {sk: (len(idxs) * k) / max(1, n) for sk, idxs in strata.items()}
        alloc = {sk: int(math.floor(q)) for sk, q in exact_quotas.items()}
        rem = k - sum(alloc.values())
        remainders = sorted(
            strata.keys(),
            key=lambda sk: (-(exact_quotas[sk] - alloc[sk]), sk),
        )
        for sk in remainders[:rem]:
            alloc[sk] += 1

        selected_indices: list[int] = []
        for s_idx, sk in enumerate(sorted(strata.keys())):
            q = alloc[sk]
            if q <= 0:
                continue
            member_idxs = strata[sk]
            sub_vecs = [vectors[i] for i in member_idxs]
            sub_sel = d2_coreset_indices(sub_vecs, q, seed=seed + s_idx * 1009)
            selected_indices.extend(member_idxs[j] for j in sub_sel)
        selected = [ordered[i] for i in selected_indices]

    selected_uuids = [r["uuid"] for r in selected]
    selected_uuids_digest = hashlib.sha256("\n".join(selected_uuids).encode("utf-8")).hexdigest()

    attrs_to_check = tv_attrs or (list(stratify_by) if stratify_by else [])
    if not attrs_to_check:
        for candidate_attr in ("domain", "subject", "pool", "difficulty", "source", "vtype"):
            if any(_extract_attr(r, candidate_attr) != "UNKNOWN" for r in ordered):
                attrs_to_check.append(candidate_attr)

    tv_report = compute_tv_distance(ordered, selected, attrs_to_check)
    manifest = {
        "seed": seed,
        "total_candidates": n,
        "selected_count": len(selected),
        "candidate_digest": candidate_digest,
        "policy": policy_obj,
        "policy_digest": policy_digest,
        "selected_uuids_digest": selected_uuids_digest,
        "selected_uuids": selected_uuids,
        "tv_distance_keep_vs_selected": tv_report,
        "max_tv_distance": max(tv_report.values()) if tv_report else 0.0,
    }
    return selected, manifest


# ---------------------------------------------------------------------------
# End-to-End Competence Partition Pipeline
# ---------------------------------------------------------------------------
def _extract_rollouts(record: dict[str, Any], item: dict[str, Any]) -> tuple[int, int, list[dict[str, str]]]:
    """Extract `(n_trials, c_passes, candidate_traces)` from flexible Pass@k JSONL schemas."""
    rollouts = record.get("rollouts") or record.get("samples") or record.get("tries")
    traces: list[dict[str, str]] = []

    if isinstance(rollouts, list) and rollouts:
        n = len(rollouts)
        c = 0
        vtype = tv_mod.infer_vtype(item)
        for r in rollouts:
            if not isinstance(r, dict):
                continue
            rc = str(r.get("reasoning") or r.get("reasoning_content") or "")
            ct = str(r.get("content") or r.get("response") or "")
            pred = r.get("pred") if isinstance(r.get("pred"), str) else None
            if "ok" in r and vtype not in tv_mod.ALL_VERIFIABLE_TYPES:
                ok = bool(r["ok"])
            elif ct or pred:
                full = f"<think>\n{rc}\n</think>\n\n{ct}" if (rc and "<think>" not in ct) else ct
                vres = tv_mod.verify(item, full, finish_reason=r.get("finish_reason") or r.get("fin"), pred=pred)
                ok = vres["reward"] > 0 if vtype in tv_mod.ALL_VERIFIABLE_TYPES else bool(r.get("ok"))
            else:
                ok = bool(r.get("ok"))
            if ok:
                c += 1
                if rc or ct:
                    traces.append({"reasoning": rc, "content": ct})
        for extra in (record.get("correct_traces") or []):
            if isinstance(extra, dict):
                traces.append({
                    "reasoning": str(extra.get("reasoning") or extra.get("reasoning_content") or ""),
                    "content": str(extra.get("content") or extra.get("response") or ""),
                })
        return n, c, traces

    # Explicit `(n, c)` summary fields + optional `correct_traces` / `messages`
    n = int(record.get("n_trials") or record.get("n") or 4)
    c = int(record.get("n_pass") if record.get("n_pass") is not None else record.get("c", 0))
    for extra in (record.get("correct_traces") or []):
        if isinstance(extra, dict):
            traces.append({
                "reasoning": str(extra.get("reasoning") or extra.get("reasoning_content") or ""),
                "content": str(extra.get("content") or extra.get("response") or ""),
            })
    if not traces and isinstance(record.get("sft_trace"), dict):
        st = record["sft_trace"]
        traces.append({
            "reasoning": str(st.get("reasoning") or st.get("reasoning_content") or ""),
            "content": str(st.get("content") or ""),
        })
    return n, c, traces


def partition_candidates(
    records: list[dict[str, Any]],
    *,
    exclude_ids: set[str] | None = None,
    exclude_prompt_hashes: set[str] | None = None,
    sft_share: float = 0.50,
    anchor_max_ratio: float = 0.10,
    alpha: float = 0.10,
    easy_threshold: float = 0.75,
    min_mcq_k: int = 16,
    strict_k16_mcq: bool = False,
    rlvr_exclude_pools: set[str] | None = None,
    min_think_chars: int = 80,
    stratify_by: list[str] | None = None,
    tv_attrs: list[str] | None = None,
    seed: int = 20261210,
) -> dict[str, Any]:
    """Route Pass@k records into zero-overlap SFT, RLVR, 0/k Arm-A-v2 rescue queue, and D² easy anchors."""
    excl_ids = exclude_ids or set()
    excl_p_hashes = exclude_prompt_hashes or set()
    rl_excl = rlvr_exclude_pools or set()

    sft_main: list[dict[str, Any]] = []
    rlvr_pool: list[dict[str, Any]] = []
    rescue_queue_0_of_k: list[dict[str, Any]] = []
    mcq_chance_quarantine: list[dict[str, Any]] = []
    pending_k16: list[dict[str, Any]] = []
    easy_candidates: list[tuple[dict[str, Any], dict[str, str]]] = []
    dropped_counts: Counter[str] = Counter()

    seen_uuids: set[str] = set()
    seen_prompt_hashes: set[str] = set()

    for raw_rec in records:
        rec = dict(raw_rec)
        uid = ensure_uuid(rec)
        item = dict(rec.get("item")) if isinstance(rec.get("item"), dict) else rec
        item.setdefault("uuid", uid)
        raw_id = str(rec.get("id") or item.get("id") or "")
        prompt_txt = extract_prompt_text(rec)
        p_hash = prompt_norm_sha256(prompt_txt)

        if uid in excl_ids or (raw_id and raw_id in excl_ids) or p_hash in excl_p_hashes:
            dropped_counts["holdout_or_proxy_dev_excluded"] += 1
            continue
        if uid in seen_uuids or p_hash in seen_prompt_hashes:
            dropped_counts["duplicate_uuid_or_prompt"] += 1
            continue
        seen_uuids.add(uid)
        seen_prompt_hashes.add(p_hash)

        n, c, cand_traces = _extract_rollouts(rec, item)
        band_info = classify_competence_band(
            item,
            n,
            c,
            alpha=alpha,
            easy_threshold=easy_threshold,
            min_mcq_k=min_mcq_k,
            strict_k16_mcq=strict_k16_mcq,
        )
        band = band_info["band"]
        pool_name = str(rec.get("pool") or item.get("pool") or "default")

        base_meta = {
            "uuid": uid,
            "id": raw_id or uid,
            "pool": pool_name,
            "domain": _extract_attr(rec, "domain"),
            **band_info,
        }

        if band == "blindspot_0_of_k":
            rescue_queue_0_of_k.append({
                **base_meta,
                "prompt": prompt_txt,
                "gold": item.get("gold"),
                "options": item.get("options") or [],
                "images": item.get("images") or [],
                "rubric": tv_mod.extract_rubric_criteria(item),
                "required_pipeline": [
                    "step1_blind_independent_teacher_gold_audit",
                    "step2_pink_elephant_free_arm_a_v2_neutral_spec",
                    "step3_closed_book_student_pass4_and_spec_strip",
                    "step4_verifier_and_blind_consistency_gate",
                ],
            })
            continue

        if band == "pending_k16_mcq":
            pending_k16.append({**base_meta, "prompt": prompt_txt, "gold": item.get("gold")})
            continue

        if band == "diagnose_mcq_chance":
            mcq_chance_quarantine.append({**base_meta, "prompt": prompt_txt, "gold": item.get("gold")})
            dropped_counts["mcq_at_random_chance"] += 1
            continue

        # Pick shortest clean consistent trace if available
        best_trace: dict[str, str] | None = None
        if cand_traces:
            sorted_traces = sorted(
                cand_traces,
                key=lambda t: len((t.get("reasoning") or "").strip()) + len((t.get("content") or "").strip()),
            )
            for tr in sorted_traces:
                ok, why = check_trace_hygiene_and_consistency(
                    item,
                    tr.get("reasoning", ""),
                    tr.get("content", ""),
                    min_think_chars=min_think_chars,
                )
                if ok:
                    best_trace = tr
                    break
                dropped_counts[f"trace_rejected:{why.split(':')[0]}"] += 1

        if band == "easy_anchor_pool":
            if best_trace is not None:
                easy_candidates.append(({**rec, **base_meta, "prompt": prompt_txt}, best_trace))
            else:
                dropped_counts["easy_dropped_no_clean_trace"] += 1
            continue

        # Boundary ZPD (`1..(k-1)/k`, above chance): 50/50 deterministic UUID-hash split
        is_rl_ok = tv_mod.rl_eligible(item) and (pool_name not in rl_excl)
        assign_sft = deterministic_hash_fraction("boundary_sft_rlvr_v1", uid) < sft_share

        if assign_sft and best_trace is not None:
            rc = best_trace["reasoning"].strip()
            ct = best_trace["content"].strip()
            if rc and not ct.startswith("<think>"):
                asst_msg = {"role": "assistant", "content": ct, "reasoning_content": rc}
            else:
                asst_msg = {"role": "assistant", "content": ct}
            sft_main.append({
                **base_meta,
                "sft_bucket": "boundary_on_policy",
                "gold": item.get("gold"),
                "images": item.get("images") or [],
                "messages": [
                    {"role": "user", "content": prompt_txt},
                    asst_msg,
                ],
            })
        elif is_rl_ok:
            rlvr_pool.append({
                **base_meta,
                "prompt": prompt_txt,
                "gold": item.get("gold"),
                "options": item.get("options") or [],
                "images": item.get("images") or [],
                "rubric": tv_mod.extract_rubric_criteria(item),
                "metadata": item.get("metadata") or {},
                "messages": [{"role": "user", "content": prompt_txt}],
            })
        else:
            dropped_counts["boundary_no_clean_trace_and_not_rl_eligible"] += 1

    # Select `<= anchor_max_ratio * len(sft_main)` easy anchors via D² diversity sampling
    anchor_cap = int(math.floor(anchor_max_ratio * len(sft_main))) if anchor_max_ratio > 0 else 0
    sft_anchors: list[dict[str, Any]] = []
    anchor_d2_manifest: dict[str, Any] | None = None
    if anchor_cap > 0 and easy_candidates:
        trace_by_uuid = {r["uuid"]: tr for r, tr in easy_candidates}
        easy_recs = [r for r, _ in easy_candidates]
        picked_easy, anchor_d2_manifest = stratified_d2_sample(
            easy_recs,
            min(anchor_cap, len(easy_recs)),
            seed=seed,
            stratify_by=stratify_by,
            tv_attrs=tv_attrs,
        )
        for er in picked_easy:
            tr = trace_by_uuid[er["uuid"]]
            rc, ct = tr["reasoning"].strip(), tr["content"].strip()
            asst_msg = {"role": "assistant", "content": ct, "reasoning_content": rc} if (rc and not ct.startswith("<think>")) else {"role": "assistant", "content": ct}
            sft_anchors.append({
                "uuid": er["uuid"],
                "id": er["id"],
                "pool": er["pool"],
                "domain": er["domain"],
                "n": er["n"],
                "c": er["c"],
                "vtype": er["vtype"],
                "p_hat": er["p_hat"],
                "p_adj": er["p_adj"],
                "band": er["band"],
                "sft_bucket": "easy_d2_anchor",
                "gold": er.get("gold"),
                "images": er.get("images") or [],
                "messages": [
                    {"role": "user", "content": er["prompt"]},
                    asst_msg,
                ],
            })
    dropped_counts["easy_dropped_over_cap"] += max(0, len(easy_candidates) - len(sft_anchors))

    sft_all = sft_main + sft_anchors

    # Hard zero-overlap programmatic assertions (UUID + normalized prompt SHA256)
    sft_uuids = {r["uuid"] for r in sft_all}
    rlvr_uuids = {r["uuid"] for r in rlvr_pool}
    rescue_uuids = {r["uuid"] for r in rescue_queue_0_of_k}
    sft_p_hashes = {prompt_norm_sha256(extract_prompt_text(r)) for r in sft_all}
    rlvr_p_hashes = {prompt_norm_sha256(extract_prompt_text(r)) for r in rlvr_pool}

    if sft_uuids & rlvr_uuids:
        raise AssertionError(f"FATAL: SFT/RLVR UUID overlap detected: {len(sft_uuids & rlvr_uuids)}")
    if sft_p_hashes & rlvr_p_hashes:
        raise AssertionError(f"FATAL: SFT/RLVR normalized prompt overlap detected: {len(sft_p_hashes & rlvr_p_hashes)}")
    if (sft_uuids | rlvr_uuids | rescue_uuids) & excl_ids:
        raise AssertionError("FATAL: Holdout / Proxy-Dev ID leaked into routed splits")

    summary = {
        "input_total": len(records),
        "sft_total": len(sft_all),
        "sft_boundary_main": len(sft_main),
        "sft_easy_d2_anchors": len(sft_anchors),
        "rlvr_total": len(rlvr_pool),
        "blindspot_0_of_k_rescue_queue": len(rescue_queue_0_of_k),
        "mcq_chance_quarantined": len(mcq_chance_quarantine),
        "pending_k16_mcq": len(pending_k16),
        "dropped_counts": dict(dropped_counts),
        "zero_overlap_checks": {
            "sft_rlvr_uuid_overlap": len(sft_uuids & rlvr_uuids),
            "sft_rlvr_prompt_overlap": len(sft_p_hashes & rlvr_p_hashes),
            "holdout_id_overlap": len((sft_uuids | rlvr_uuids | rescue_uuids) & excl_ids),
            "holdout_prompt_overlap": len((sft_p_hashes | rlvr_p_hashes) & excl_p_hashes),
        },
        "anchor_d2_manifest": anchor_d2_manifest,
    }
    return {
        "sft": sft_all,
        "rlvr": rlvr_pool,
        "rescue_0_of_k": rescue_queue_0_of_k,
        "mcq_chance": mcq_chance_quarantine,
        "pending_k16": pending_k16,
        "summary": summary,
    }


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


def _write_crash_safe_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    if path.exists():
        path.unlink()
    with CrashSafeAppendWriter(path) as writer:
        for row in rows:
            writer.write_record(row)


def _load_exclusions(ids_path: Path | None, prompts_path: Path | None) -> tuple[set[str], set[str]]:
    excl_ids: set[str] = set()
    excl_hashes: set[str] = set()
    if ids_path and ids_path.exists():
        if ids_path.suffix.lower() == ".json":
            data = json.loads(ids_path.read_text(encoding="utf-8"))
            if isinstance(data, list):
                excl_ids.update(str(x) for x in data)
            elif isinstance(data, dict):
                for k in ("ids", "uuids", "dev_ids"):
                    if isinstance(data.get(k), list):
                        excl_ids.update(str(x) for x in data[k])
        else:
            for r in _load_jsonl(ids_path):
                for k in ("uuid", "id"):
                    if r.get(k):
                        excl_ids.add(str(r[k]))
                pt = extract_prompt_text(r)
                if pt:
                    excl_hashes.add(prompt_norm_sha256(pt))
    if prompts_path and prompts_path.exists():
        for r in _load_jsonl(prompts_path):
            for k in ("uuid", "id"):
                if r.get(k):
                    excl_ids.add(str(r[k]))
            pt = extract_prompt_text(r)
            if pt:
                excl_hashes.add(prompt_norm_sha256(pt))
    return excl_ids, excl_hashes


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="Crash-safe competence-band SFT/RLVR router + D² diversity coreset sampler & TV auditor."
    )
    sub = ap.add_subparsers(dest="cmd", required=True)

    # Subcommand 1: partition
    p_part = sub.add_parser("partition", help="Route Pass@k rollouts into 0-overlap SFT, RLVR, and 0/k rescue queues")
    p_part.add_argument("--input", type=Path, required=True, help="Input Pass@k JSONL")
    p_part.add_argument("--out-dir", type=Path, required=True, help="Output directory")
    p_part.add_argument("--exclude-ids", type=Path, default=None, help="JSON/JSONL of frozen Holdout / Proxy-Dev IDs")
    p_part.add_argument("--exclude-prompts", type=Path, default=None, help="JSONL of frozen Holdout / Proxy-Dev items")
    p_part.add_argument("--sft-share", type=float, default=0.50, help="Boundary ZPD SFT share (default: 0.50)")
    p_part.add_argument("--anchor-max-ratio", type=float, default=0.10, help="Easy anchor cap vs SFT main (default: 0.10)")
    p_part.add_argument("--alpha", type=float, default=0.10, help="Exact binomial p-value cutoff for MCQ vs chance")
    p_part.add_argument("--easy-threshold", type=float, default=0.75, help="Chance-adjusted accuracy cutoff for easy band")
    p_part.add_argument("--min-mcq-k", type=int, default=16, help="Minimum k required when --strict-k16-mcq is set")
    p_part.add_argument("--strict-k16-mcq", action="store_true", help="Hold back MCQs with n < min-mcq-k into pending_k16")
    p_part.add_argument("--rlvr-exclude-pools", default="", help="Comma-separated pools excluded from strict RLVR")
    p_part.add_argument("--min-think-chars", type=int, default=80, help="Minimum reasoning chars for valid SFT trace")
    p_part.add_argument("--stratify-by", default="", help="Comma-separated metadata keys for anchor stratification")
    p_part.add_argument("--tv-attrs", default="domain,pool,vtype", help="Comma-separated attributes for TV drift report")
    p_part.add_argument("--seed", type=int, default=20261210)

    # Subcommand 2: d2-sample
    p_d2 = sub.add_parser("d2-sample", help="Sample a diverse coreset via D² seeding + compute TV drift & replay digest")
    p_d2.add_argument("--input", type=Path, required=True, help="Candidate JSONL pool")
    p_d2.add_argument("--out-dir", type=Path, required=True, help="Output directory")
    p_d2.add_argument("--sample-count", type=int, default=0, help="Exact number of items to sample (overrides --sample-ratio)")
    p_d2.add_argument("--sample-ratio", type=float, default=0.20, help="Fraction of items to sample (default: 0.20)")
    p_d2.add_argument("--stratify-by", default="", help="Optional comma-separated primary stratification axes")
    p_d2.add_argument("--tv-attrs", default="", help="Comma-separated hidden attributes for Total Variation report")
    p_d2.add_argument("--max-tv", type=float, default=0.0, help="Optional hard upper bound on max TV distance (0=no gate)")
    p_d2.add_argument("--tfidf-dim", type=int, default=256)
    p_d2.add_argument("--seed", type=int, default=20261210)

    # Subcommand 3: verify-replay
    p_rep = sub.add_parser("verify-replay", help="Verify exact deterministic replay against a saved replay_manifest.json")
    p_rep.add_argument("--input", type=Path, required=True, help="Candidate JSONL pool")
    p_rep.add_argument("--manifest", type=Path, required=True, help="Saved replay_manifest.json")

    args = ap.parse_args(argv)

    if args.cmd == "partition":
        args.out_dir.mkdir(parents=True, exist_ok=True)
        excl_ids, excl_hashes = _load_exclusions(args.exclude_ids, args.exclude_prompts)
        rl_excl = {x.strip() for x in args.rlvr_exclude_pools.split(",") if x.strip()}
        strat = [x.strip() for x in args.stratify_by.split(",") if x.strip()] or None
        tv_attrs = [x.strip() for x in args.tv_attrs.split(",") if x.strip()] or None

        recs = _load_jsonl(args.input)
        res = partition_candidates(
            recs,
            exclude_ids=excl_ids,
            exclude_prompt_hashes=excl_hashes,
            sft_share=args.sft_share,
            anchor_max_ratio=args.anchor_max_ratio,
            alpha=args.alpha,
            easy_threshold=args.easy_threshold,
            min_mcq_k=args.min_mcq_k,
            strict_k16_mcq=args.strict_k16_mcq,
            rlvr_exclude_pools=rl_excl,
            min_think_chars=args.min_think_chars,
            stratify_by=strat,
            tv_attrs=tv_attrs,
            seed=args.seed,
        )
        _write_crash_safe_jsonl(args.out_dir / "sft_routed.jsonl", res["sft"])
        _write_crash_safe_jsonl(args.out_dir / "rlvr_pool.jsonl", res["rlvr"])
        _write_crash_safe_jsonl(args.out_dir / "blind_teacher_audit_and_arm_a_v2_queue.jsonl", res["rescue_0_of_k"])
        if res["mcq_chance"]:
            _write_crash_safe_jsonl(args.out_dir / "diagnose_mcq_chance.jsonl", res["mcq_chance"])
        if res["pending_k16"]:
            _write_crash_safe_jsonl(args.out_dir / "pending_k16_mcq.jsonl", res["pending_k16"])
        (args.out_dir / "partition_manifest.json").write_text(
            json.dumps(res["summary"], indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        print(json.dumps(res["summary"], indent=2, ensure_ascii=False))
        return 0

    if args.cmd == "d2-sample":
        args.out_dir.mkdir(parents=True, exist_ok=True)
        recs = _load_jsonl(args.input)
        k = args.sample_count if args.sample_count > 0 else max(1, int(round(len(recs) * args.sample_ratio)))
        strat = [x.strip() for x in args.stratify_by.split(",") if x.strip()] or None
        tv_attrs = [x.strip() for x in args.tv_attrs.split(",") if x.strip()] or None
        selected, manifest = stratified_d2_sample(
            recs,
            k,
            seed=args.seed,
            stratify_by=strat,
            tfidf_dim=args.tfidf_dim,
            tv_attrs=tv_attrs,
        )
        sel_set = set(manifest["selected_uuids"])
        sel_p_hashes = {prompt_norm_sha256(extract_prompt_text(r)) for r in selected}
        remaining_clean: list[dict[str, Any]] = []
        hold_leakage_guard: list[dict[str, Any]] = []
        for r in recs:
            uid = ensure_uuid(r)
            if uid in sel_set:
                continue
            if prompt_norm_sha256(extract_prompt_text(r)) in sel_p_hashes:
                hold_leakage_guard.append(r)
            else:
                remaining_clean.append(r)

        manifest["remaining_after_hold_count"] = len(remaining_clean)
        manifest["hold_leakage_guard_count"] = len(hold_leakage_guard)

        _write_crash_safe_jsonl(args.out_dir / "selected_coreset.jsonl", selected)
        _write_crash_safe_jsonl(args.out_dir / "remaining_after_hold.jsonl", remaining_clean)
        if hold_leakage_guard:
            _write_crash_safe_jsonl(args.out_dir / "hold_leakage_guard.jsonl", hold_leakage_guard)
        (args.out_dir / "replay_manifest.json").write_text(
            json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        summary_out = {k_name: v for k_name, v in manifest.items() if k_name != "selected_uuids"}
        print(json.dumps(summary_out, indent=2, ensure_ascii=False))
        if args.max_tv > 0 and manifest["max_tv_distance"] > args.max_tv:
            return 2
        return 0

    if args.cmd == "verify-replay":
        recs = _load_jsonl(args.input)
        saved = json.loads(args.manifest.read_text(encoding="utf-8"))
        pol = saved["policy"]
        _, rerun = stratified_d2_sample(
            recs,
            int(pol["k"]),
            seed=int(pol["seed"]),
            stratify_by=pol.get("stratify_by") or None,
            tfidf_dim=int(pol.get("tfidf_dim", 256)),
        )
        ok = (
            rerun["candidate_digest"] == saved["candidate_digest"]
            and rerun["policy_digest"] == saved["policy_digest"]
            and rerun["selected_uuids_digest"] == saved["selected_uuids_digest"]
            and rerun["selected_uuids"] == saved["selected_uuids"]
        )
        verdict = {
            "replay_verified": ok,
            "expected_selected_uuids_digest": saved["selected_uuids_digest"],
            "actual_selected_uuids_digest": rerun["selected_uuids_digest"],
            "candidate_digest_match": rerun["candidate_digest"] == saved["candidate_digest"],
            "policy_digest_match": rerun["policy_digest"] == saved["policy_digest"],
        }
        print(json.dumps(verdict, indent=2, ensure_ascii=False))
        return 0 if ok else 1

    return 0


if __name__ == "__main__":
    sys.exit(main())
