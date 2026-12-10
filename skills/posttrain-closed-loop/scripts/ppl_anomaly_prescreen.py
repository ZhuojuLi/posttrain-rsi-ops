#!/usr/bin/env python3
"""Zero-Generation Prompt-Logprob PPL Pre-Screener & Length-Bucketed Anomaly Triage CLI.

Absorbs the high-throughput signal of zero-generation `/v1/completions` prompt-logprob
scoring while eliminating the two empirical traps quantified on 99,631 STEM SFT rows:
  1. Reasoning-Conditioned Boundary-Exact Scoring (`score`):
     - Jointly tokenizes `prefix + target` with character `offset_mapping` (`stop > target_start`)
       so BPE boundary merges at the prompt/answer seam never drift.
     - Defaults to `--include-thinking` (`True`): when `<think>` or `reasoning_content` is
       present on the target assistant turn, conditions the visible final answer on the
       preceding `<think>...</think>` chain rather than scoring bare short answers cold.
     - Enforces `fcntl.flock(LOCK_EX | LOCK_NB)`, SHA256 tokenizer + chat-template + input
       stat checkpoint headers, and partial-tail `truncate()` crash recovery.
  2. Strict `uuid` Join + 2D `turn_type x length_bucket` Stratification (`select` & `context`):
     - Joins `scores.jsonl` to `original.jsonl` strictly by `uuid` (with optional `--verify-line`
       instead of silently dropping 99.9% of filtered subsets when line numbers differ).
     - Stratifies candidates across BOTH turn type (`tool_call` vs `assistant_text`) AND
       answer token-length buckets (`short_<=16tok`, `medium_17_256tok`, `long_>256tok`)
       before selecting Top `--percent` (default `1%`) or `--top N` highest `log_ppl` per bucket,
       neutralizing the `Spearman = -0.7071` length confounding on short `\\boxed{}` STEM answers.
     - Enforces the core triage contract: PPL is an **anomaly selector** producing review batches
       for evidence-backed `ok | issue | uncertain` verdicts—NEVER an automated threshold deleter.

CLI:
  python3 ppl_anomaly_prescreen.py score \\
    --input sft_candidates.jsonl --output ppl_scores.jsonl \\
    --base-url http://127.0.0.1:8000/v1 --model student-thinking-model \\
    --tokenizer-dir /path/to/local_tokenizer --include-thinking

  python3 ppl_anomaly_prescreen.py select \\
    original.jsonl ppl_scores.jsonl --percent 1 > anomaly_candidates.jsonl

  python3 ppl_anomaly_prescreen.py context \\
    original.jsonl anomaly_candidates.jsonl --offset 0 --limit 5 > review_batch_0.jsonl
"""

from __future__ import annotations

import argparse
import asyncio
from collections import Counter, defaultdict
from dataclasses import dataclass
import fcntl
from fractions import Fraction
import hashlib
from itertools import islice
import json
import math
import os
from pathlib import Path
import re
import sys
import urllib.error
import urllib.request
from typing import Any, Callable


THINK_BLOCK_RE = re.compile(r"^\s*<think>(.*?)</think>\s*(.*)$", re.S | re.I)

LENGTH_BUCKETS: tuple[tuple[str, int, int | None], ...] = (
    ("short_<=16tok", 1, 16),
    ("medium_17_256tok", 17, 256),
    ("long_>256tok", 257, None),
)


# ---------------------------------------------------------------------------
# Helpers: Math, Length Buckets & Assistant Turn Decomposition
# ---------------------------------------------------------------------------
def is_finite_number(val: Any) -> bool:
    if type(val) not in (int, float):
        return False
    try:
        return math.isfinite(val)
    except OverflowError:
        return False


def compute_perplexity(nll: float, token_count: int) -> float | None:
    if token_count <= 0:
        return None
    mean_nll = nll / token_count
    # Cap exponent input at 700 to avoid float overflow while preserving monotonic log_ppl
    return math.exp(min(700.0, mean_nll))


def estimate_fallback_tokens(text: str) -> int:
    if not text or not text.strip():
        return 0
    cjk = sum(1 for ch in text if "\u4e00" <= ch <= "\u9fff")
    non_cjk = len(text) - cjk
    return max(1, max(len(text.split()), cjk + int(math.ceil(non_cjk / 3.5))))


def classify_length_bucket(token_count: int) -> str:
    if token_count <= 16:
        return "short_<=16tok"
    if token_count <= 256:
        return "medium_17_256tok"
    return "long_>256tok"


def split_assistant_reasoning_and_visible(msg: dict[str, Any]) -> tuple[str, str]:
    """Extract `(reasoning_text, visible_answer_or_tool_text)` from an OpenAI or `<think>` assistant dict."""
    raw_content = str(msg.get("content") or "")
    rc = str(msg.get("reasoning_content") or msg.get("reasoning") or "").strip()

    m = THINK_BLOCK_RE.match(raw_content)
    if m:
        inline_think = m.group(1).strip()
        visible = m.group(2).strip()
        thought = inline_think if inline_think else rc
    else:
        thought = rc
        visible = raw_content.strip()

    if not visible and msg.get("tool_calls"):
        visible = json.dumps(msg["tool_calls"], ensure_ascii=False)
    return thought, visible


def classify_turn_type(msg: dict[str, Any]) -> str:
    if msg.get("tool_calls"):
        return "tool_call"
    content = str(msg.get("content") or "")
    if "<tool_call>" in content:
        return "tool_call"
    return "assistant_text"


def assistant_turn_meta(record: dict[str, Any]) -> dict[int, dict[str, Any]] | None:
    msgs = record.get("messages")
    if not isinstance(msgs, list):
        return None
    out: dict[int, dict[str, Any]] = {}
    for idx, msg in enumerate(msgs):
        if isinstance(msg, dict) and msg.get("role") == "assistant":
            thought, visible = split_assistant_reasoning_and_visible(msg)
            out[idx] = {
                "turn_type": classify_turn_type(msg),
                "est_visible_tokens": estimate_fallback_tokens(visible),
                "has_thinking": bool(thought),
            }
    return out


# ---------------------------------------------------------------------------
# Subcommand 1: `score` — Zero-Gen Prompt-Logprob Scorer with Offset Alignment
# ---------------------------------------------------------------------------
@dataclass
class ScoreTotals:
    rows: int = 0
    empty_rows: int = 0
    input_bytes: int = 0
    answer_tokens: int = 0
    nll: float = 0.0

    def add(self, row: dict[str, Any]) -> None:
        self.rows += 1
        self.input_bytes += int(row.get("input_bytes", 0))
        toks = int(row.get("answer_tokens", 0))
        self.answer_tokens += toks
        if toks == 0:
            self.empty_rows += 1
        self.nll += float(row.get("nll", 0.0))

    def summary(self) -> dict[str, Any]:
        mean_nll = (self.nll / self.answer_tokens) if self.answer_tokens > 0 else None
        return {
            "rows": self.rows,
            "empty_rows": self.empty_rows,
            "answer_tokens": self.answer_tokens,
            "nll": round(self.nll, 6),
            "log_ppl": round(mean_nll, 6) if mean_nll is not None else None,
            "ppl": compute_perplexity(self.nll, self.answer_tokens),
        }


def _write_score_records(output_fh: Any, records: list[dict[str, Any]]) -> None:
    payload = b"".join((json.dumps(r, ensure_ascii=False, allow_nan=False) + "\n").encode("utf-8") for r in records)
    output_fh.write(payload)
    output_fh.flush()
    os.fsync(output_fh.fileno())


def load_or_init_score_checkpoint(
    output_fh: Any,
    expected_meta: dict[str, Any],
    limit: int | None = None,
) -> tuple[dict[int, int], ScoreTotals, int]:
    """Validate checkpoint metadata header, truncate any partial tail, and return `(completed_lines, totals, truncated_bytes)`."""
    output_fh.seek(0)
    header = output_fh.readline()
    truncated_bytes = 0

    if not header:
        _write_score_records(output_fh, [expected_meta])
        return {}, ScoreTotals(), 0

    if header.endswith(b"\n"):
        saved_meta = json.loads(header.decode("utf-8"))
        if saved_meta != expected_meta:
            raise ValueError(
                "Existing score file belongs to a different input, model, tokenizer, or `--include-thinking` setup"
            )
    else:
        expected_bytes = json.dumps(expected_meta, ensure_ascii=False, allow_nan=False).encode("utf-8")
        if not expected_bytes.startswith(header):
            raise ValueError("Existing score file does not start with a valid checkpoint metadata header")
        truncated_bytes = len(header)
        output_fh.truncate(0)
        _write_score_records(output_fh, [expected_meta])
        return {}, ScoreTotals(), truncated_bytes

    completed: dict[int, int] = {}
    totals = ScoreTotals()
    while True:
        start_pos = output_fh.tell()
        raw_line = output_fh.readline()
        if not raw_line:
            break
        if not raw_line.endswith(b"\n"):
            truncated_bytes += len(raw_line)
            output_fh.truncate(start_pos)
            output_fh.seek(start_pos)
            break
        try:
            row = json.loads(raw_line.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            truncated_bytes += len(raw_line)
            output_fh.truncate(start_pos)
            output_fh.seek(start_pos)
            break
        line_no = int(row["line"])
        if line_no in completed:
            raise ValueError(f"Duplicate line number {line_no} in score checkpoint")
        completed[line_no] = int(row["input_end"])
        if limit is None or line_no <= limit:
            totals.add(row)

    output_fh.seek(0, os.SEEK_END)
    return completed, totals, truncated_bytes


def prepare_row_for_logprobs(
    tokenizer: Any,
    line_no: int,
    input_end: int,
    raw_line: bytes,
    *,
    include_thinking: bool = True,
    score_span: str = "answer",
) -> tuple[dict[str, Any], list[int] | None, list[int]]:
    """Build boundary-aligned `(record_stub, full_input_ids, scored_token_positions)`.

    Uses joint `prefix + target` tokenization with character `offset_mapping` so BPE tokens
    straddling the prompt/target seam are never mis-indexed.
    """
    try:
        row = json.loads(raw_line.decode("utf-8"))
        msgs = row.get("messages")
        if not isinstance(msgs, list) or len(msgs) < 2 or msgs[-1].get("role") != "assistant":
            raise ValueError("Expected `messages` ending with an assistant turn after >=1 context turn")

        *history, target_msg = msgs
        msg_idx = len(msgs) - 1
        turn_type = classify_turn_type(target_msg)
        thought, visible = split_assistant_reasoning_and_visible(target_msg)

        used_thinking_context = bool(include_thinking and thought)
        base_record: dict[str, Any] = {
            "line": line_no,
            "uuid": row.get("uuid"),
            "message_index": msg_idx,
            "turn_type": turn_type,
            "include_thinking": used_thinking_context,
            "score_span": score_span,
            "input_end": input_end,
            "input_bytes": len(raw_line),
            "answer_tokens": 0,
            "length_bucket": "short_<=16tok",
            "nll": 0.0,
            "log_ppl": None,
            "ppl": None,
        }

        if score_span == "full_assistant" and thought:
            scored_text = f"<think>\n{thought}\n</think>\n\n{visible}".strip()
        else:
            scored_text = visible

        if not scored_text:
            return base_record, None, []

        clean_history = [
            {k: v for k, v in m.items() if k not in {"reasoning", "reasoning_content"}}
            for m in history
        ]
        tools = row.get("tools") or None
        if isinstance(tools, str):
            tools = json.loads(tools) if tools.strip() else None

        enable_think_tpl = bool(include_thinking and (thought or score_span == "full_assistant"))
        try:
            prefix = tokenizer.apply_chat_template(
                clean_history,
                tools=tools or None,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=enable_think_tpl,
            )
        except TypeError:
            prefix = tokenizer.apply_chat_template(
                clean_history,
                tokenize=False,
                add_generation_prompt=True,
            )

        if score_span == "answer" and used_thinking_context:
            # Condition visible answer on the full `<think>...</think>` derivation without double-opening `<think>`
            trimmed = prefix.rstrip()
            if trimmed.endswith("<think>"):
                prefix = f"{trimmed}\n{thought}\n</think>\n\n"
            else:
                prefix = f"{prefix}<think>\n{thought}\n</think>\n\n"
        elif score_span == "full_assistant" and thought and prefix.rstrip().endswith("<think>"):
            # Template already emitted `<think>` inside prompt prefix; strip duplicate `<think>` from scored_text
            prefix = prefix.rstrip() + "\n"
            scored_text = f"{thought}\n</think>\n\n{visible}".strip()

        combined = prefix + scored_text
        encoded = tokenizer(
            combined,
            add_special_tokens=False,
            return_attention_mask=False,
            return_offsets_mapping=True,
        )
        input_ids: list[int] = list(encoded["input_ids"])
        offsets: list[tuple[int, int]] = list(encoded["offset_mapping"])
        target_char_start = len(prefix)

        positions = [
            idx
            for idx, (ch_start, ch_stop) in enumerate(offsets)
            if ch_stop > target_char_start and ch_stop > ch_start
        ]
        if not positions or positions[0] == 0:
            raise ValueError("Could not locate target answer tokens strictly after prompt prefix")

        return base_record, input_ids, positions
    except (AttributeError, KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"Input line {line_no}: {exc}") from exc


def _extract_token_logprob(slot: dict[str, Any], token_id: int) -> float:
    """Extract logprob from OpenAI/vLLM `prompt_logprobs[pos]` dict keyed by str(token_id) or int(token_id)."""
    entry = slot.get(str(token_id))
    if entry is None:
        entry = slot.get(token_id)
    if isinstance(entry, dict):
        return float(entry["logprob"])
    if isinstance(entry, (int, float)):
        return float(entry)
    raise KeyError(f"Missing token_id={token_id} in prompt_logprobs entry")


def _stdlib_post_completions(
    base_url: str,
    api_key: str,
    payload: dict[str, Any],
    timeout: float,
) -> list[dict[str, Any]]:
    """Zero-dependency HTTP POST fallback (bypasses env proxies via `ProxyHandler({})`)."""
    url = base_url.rstrip("/") + "/completions"
    body = json.dumps(payload).encode("utf-8")
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    req = urllib.request.Request(url, data=body, headers=headers, method="POST")
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with opener.open(req, timeout=timeout) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    return data["choices"]


async def request_vllm_prompt_logprobs(
    base_url: str,
    api_key: str,
    model: str,
    token_id_batches: list[list[int]],
    *,
    timeout: float = 120.0,
    retries: int = 3,
    http_post_fn: Callable[[dict[str, Any]], Any] | None = None,
) -> list[dict[str, Any]]:
    payload = {
        "model": model,
        "prompt": token_id_batches,
        "prompt_logprobs": 0,
        "max_tokens": 1,
        "temperature": 0,
    }
    for attempt in range(retries + 1):
        try:
            if http_post_fn is not None:
                res = http_post_fn(payload)
                if asyncio.iscoroutine(res):
                    res = await res
                return res["choices"] if isinstance(res, dict) else res
            return await asyncio.to_thread(_stdlib_post_completions, base_url, api_key, payload, timeout)
        except urllib.error.HTTPError as exc:
            status = exc.code
            err_txt = exc.read().decode("utf-8", "replace")[:600]
            if (status not in {408, 429} and status < 500) or attempt == retries:
                raise RuntimeError(f"Completions HTTP {status}: {err_txt}") from exc
        except Exception as exc:
            if attempt == retries:
                raise RuntimeError(f"Completions logprob request failed: {exc}") from exc
        await asyncio.sleep(min(2 ** attempt, 15))
    raise RuntimeError("Unreachable retry loop exit")


async def score_batch_entries(
    tokenizer: Any,
    batch: list[tuple[int, int, bytes]],
    *,
    base_url: str,
    api_key: str,
    model: str,
    include_thinking: bool = True,
    score_span: str = "answer",
    timeout: float = 120.0,
    retries: int = 3,
    http_post_fn: Callable[[dict[str, Any]], Any] | None = None,
) -> list[dict[str, Any]]:
    prepared = [
        prepare_row_for_logprobs(
            tokenizer,
            ln_no,
            end_pos,
            raw_ln,
            include_thinking=include_thinking,
            score_span=score_span,
        )
        for ln_no, end_pos, raw_ln in batch
    ]
    to_score = [(rec, ids, pos) for rec, ids, pos in prepared if ids is not None]
    if to_score:
        choices = await request_vllm_prompt_logprobs(
            base_url,
            api_key,
            model,
            [ids for _, ids, _ in to_score],
            timeout=timeout,
            retries=retries,
            http_post_fn=http_post_fn,
        )
        by_idx = {int(c["index"]): c for c in choices}
        if len(choices) != len(to_score) or set(by_idx.keys()) != set(range(len(to_score))):
            raise ValueError("Server returned mismatched completion choice indices")

        for idx, (rec, ids, positions) in enumerate(to_score):
            logprobs = by_idx[idx].get("prompt_logprobs")
            if not isinstance(logprobs, list) or len(logprobs) != len(ids):
                raise ValueError(f"Line {rec['line']}: prompt_logprobs length mismatch vs input_ids")
            nlls = [-_extract_token_logprob(logprobs[p], ids[p]) for p in positions]
            if not all(math.isfinite(v) for v in nlls):
                raise ValueError(f"Line {rec['line']}: non-finite token logprob encountered")
            total_nll = math.fsum(nlls)
            n_toks = len(positions)
            mean_nll = total_nll / n_toks
            rec.update({
                "answer_tokens": n_toks,
                "length_bucket": classify_length_bucket(n_toks),
                "nll": round(total_nll, 6),
                "log_ppl": round(mean_nll, 6),
                "ppl": compute_perplexity(total_nll, n_toks),
            })

    return [rec for rec, _, _ in prepared]


def _iter_unscored_batches(
    source_fh: Any,
    completed: dict[int, int],
    limit: int | None,
    batch_size: int,
):
    first = 1
    while first in completed and (limit is None or first <= limit):
        first += 1
    source_fh.seek(completed.get(first - 1, 0))
    batch: list[tuple[int, int, bytes]] = []
    line_no = first
    while limit is None or line_no <= limit:
        raw = source_fh.readline()
        if not raw:
            break
        if not raw.strip():
            line_no += 1
            continue
        if line_no not in completed:
            batch.append((line_no, source_fh.tell(), raw))
            if len(batch) == batch_size:
                yield batch
                batch = []
        line_no += 1
    if batch:
        yield batch


async def run_score_pipeline(
    input_path: Path,
    output_path: Path,
    *,
    tokenizer: Any,
    tokenizer_sha256: str,
    template_sha256: str,
    base_url: str,
    api_key: str,
    model: str,
    include_thinking: bool = True,
    score_span: str = "answer",
    concurrency: int = 4,
    batch_size: int = 16,
    limit: int | None = None,
    timeout: float = 120.0,
    retries: int = 3,
    http_post_fn: Callable[[dict[str, Any]], Any] | None = None,
) -> dict[str, Any]:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with input_path.open("rb") as source_fh, output_path.open("a+b") as output_fh:
        try:
            fcntl.flock(output_fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError(f"Score output file is locked by another process: {output_path}") from exc

        st = os.fstat(source_fh.fileno())
        metadata = {
            "type": "metadata",
            "version": 2,
            "input": str(input_path.resolve()),
            "size": st.st_size,
            "mtime_ns": st.st_mtime_ns,
            "model": model,
            "base_url": base_url.rstrip("/"),
            "tokenizer_sha256": tokenizer_sha256,
            "template_sha256": template_sha256,
            "include_thinking": include_thinking,
            "score_span": score_span,
        }
        completed, totals, truncated_bytes = load_or_init_score_checkpoint(output_fh, metadata, limit=limit)
        batches = _iter_unscored_batches(source_fh, completed, limit, batch_size)
        pending: set[asyncio.Task[list[dict[str, Any]]]] = set()

        try:
            while True:
                while len(pending) < concurrency:
                    b = next(batches, None)
                    if b is None:
                        break
                    pending.add(
                        asyncio.create_task(
                            score_batch_entries(
                                tokenizer,
                                b,
                                base_url=base_url,
                                api_key=api_key,
                                model=model,
                                include_thinking=include_thinking,
                                score_span=score_span,
                                timeout=timeout,
                                retries=retries,
                                http_post_fn=http_post_fn,
                            )
                        )
                    )
                if not pending:
                    break
                done, pending = await asyncio.wait(pending, return_when=asyncio.FIRST_COMPLETED)
                first_err: Exception | None = None
                for task in done:
                    try:
                        recs = task.result()
                    except Exception as exc:
                        first_err = exc
                        continue
                    _write_score_records(output_fh, recs)
                    for r in recs:
                        totals.add(r)
                if first_err is not None:
                    raise first_err
        finally:
            for t in pending:
                t.cancel()
            if pending:
                await asyncio.gather(*pending, return_exceptions=True)
            fcntl.flock(output_fh.fileno(), fcntl.LOCK_UN)

    rep = totals.summary()
    rep["truncated_partial_bytes"] = truncated_bytes
    rep["include_thinking"] = include_thinking
    rep["score_span"] = score_span
    return rep


# ---------------------------------------------------------------------------
# Subcommand 2 & 3: `select` & `context` — UUID-Strict Length-Bucketed Triage
# ---------------------------------------------------------------------------
def _iter_jsonl_safe(path: Path):
    with path.open("rb") as fh:
        for line_no, raw in enumerate(fh, 1):
            if not raw.strip():
                continue
            try:
                obj = json.loads(raw.decode("utf-8"))
            except (UnicodeDecodeError, ValueError, RecursionError):
                obj = None
            yield line_no, (obj if isinstance(obj, dict) else None)


def _uuid_of(rec: dict[str, Any]) -> str | None:
    val = rec.get("uuid")
    return val.strip() if isinstance(val, str) and val.strip() else None


def _extract_log_ppl(score_obj: dict[str, Any]) -> float | None:
    lp = score_obj.get("log_ppl")
    if lp is not None:
        return float(lp) if is_finite_number(lp) else None
    nll = score_obj.get("nll")
    toks = score_obj.get("answer_tokens")
    if is_finite_number(nll) and type(toks) is int and toks > 0:
        return float(nll) / toks
    ppl = score_obj.get("ppl")
    if is_finite_number(ppl) and float(ppl) > 0:
        return math.log(float(ppl))
    return None


def index_original_dataset(original_path: Path, skipped: Counter[str]) -> tuple[dict[int, tuple[str | None, dict[int, dict[str, Any]]]], dict[str, list[int]]]:
    by_line: dict[int, tuple[str | None, dict[int, dict[str, Any]]]] = {}
    uuid_to_lines: dict[str, list[int]] = defaultdict(list)

    for line_no, rec in _iter_jsonl_safe(original_path):
        if rec is None:
            skipped["invalid_original_json"] += 1
            continue
        uid = _uuid_of(rec)
        if uid is not None:
            uuid_to_lines[uid].append(line_no)
        tmeta = assistant_turn_meta(rec)
        if not tmeta:
            skipped["no_assistant_messages"] += 1
            continue
        by_line[line_no] = (uid, tmeta)
    return by_line, uuid_to_lines


def resolve_original_line(
    score_rec: dict[str, Any],
    uuid_to_lines: dict[str, list[int]],
    *,
    verify_line: bool = False,
    allow_line_without_uuid: bool = False,
    skipped: Counter[str],
) -> int | None:
    """Resolve `score_rec` to its 1-based line in `original.jsonl` strictly via `uuid` by default."""
    uid = _uuid_of(score_rec)
    score_line = score_rec.get("line")
    if uid is not None:
        matches = uuid_to_lines.get(uid, [])
        if len(matches) > 1:
            skipped["duplicate_uuid_in_original"] += 1
            return None
        if len(matches) == 1:
            matched_line = matches[0]
            if verify_line and score_line is not None and score_line != matched_line:
                skipped["line_mismatch_under_verify_line"] += 1
                return None
            return matched_line
        skipped["unmatched_uuid"] += 1
        return None

    if allow_line_without_uuid and type(score_line) is int and score_line > 0:
        return score_line
    skipped["missing_uuid"] += 1
    return None


def collect_stratified_anomalies(
    original_path: Path,
    scores_path: Path,
    *,
    verify_line: bool = False,
    allow_line: bool = False,
    percent: Fraction | None = Fraction(1, 1),
    top: int | None = None,
    min_log_ppl: float | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Join `scores_path` to `original_path` by UUID and select top high-PPL review candidates per 2D stratum."""
    skipped: Counter[str] = Counter()
    originals, uuid_to_lines = index_original_dataset(original_path, skipped)

    candidates_by_key: dict[tuple[int, int], dict[str, Any]] = {}
    occurrences: Counter[tuple[int, int]] = Counter()

    for _, srec in _iter_jsonl_safe(scores_path):
        if srec is None:
            skipped["invalid_score_json"] += 1
            continue
        if srec.get("type") == "metadata":
            skipped["metadata_headers_ignored"] += 1
            continue
        if srec.get("error"):
            skipped["scoring_error"] += 1
            continue

        orig_line = resolve_original_line(
            srec,
            uuid_to_lines,
            verify_line=verify_line,
            allow_line_without_uuid=allow_line,
            skipped=skipped,
        )
        if orig_line is None or orig_line not in originals:
            if orig_line is not None:
                skipped["unmatched_line"] += 1
            continue

        uid, turn_map = originals[orig_line]

        # Support both per-turn `assistant_turns` list AND single-target session/final-turn score records
        sub_turns = srec.get("assistant_turns")
        if isinstance(sub_turns, list) and sub_turns:
            raw_targets = sub_turns
        else:
            default_idx = srec.get("message_index")
            if type(default_idx) is not int or default_idx not in turn_map:
                default_idx = max(turn_map.keys())
            raw_targets = [{**srec, "message_index": default_idx}]

        for t_obj in raw_targets:
            if not isinstance(t_obj, dict):
                skipped["invalid_turn_entry"] += 1
                continue
            if t_obj.get("error"):
                skipped["scoring_error"] += 1
                continue
            m_idx = t_obj.get("message_index")
            if type(m_idx) is not int or m_idx not in turn_map:
                skipped["invalid_message_index"] += 1
                continue

            lp = _extract_log_ppl(t_obj)
            if lp is None:
                skipped["empty_or_missing_score"] += 1
                continue

            t_info = turn_map[m_idx]
            raw_toks = t_obj.get("answer_tokens")
            tok_count = int(raw_toks) if (type(raw_toks) is int and raw_toks > 0) else int(t_info["est_visible_tokens"])
            turn_type = str(t_obj.get("turn_type") or t_info["turn_type"])
            len_bucket = classify_length_bucket(tok_count)
            stratum = f"{turn_type}:{len_bucket}"

            key = (orig_line, m_idx)
            occurrences[key] += 1
            candidates_by_key[key] = {
                "uuid": uid,
                "line": orig_line,
                "score_source_line": srec.get("line"),
                "message_index": m_idx,
                "turn_type": turn_type,
                "length_bucket": len_bucket,
                "stratum": stratum,
                "answer_tokens": tok_count,
                "include_thinking": t_obj.get("include_thinking", srec.get("include_thinking")),
                "log_ppl": round(lp, 6),
                "ppl": round(math.exp(min(700.0, lp)), 4),
                "triage_policy": "review_only_never_blind_delete",
            }

    skipped["duplicate_targets"] += sum(1 for c in occurrences.values() if c > 1)

    strata_groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for key, cand in candidates_by_key.items():
        if occurrences[key] != 1:
            continue
        strata_groups[cand["stratum"]].append(cand)

    selected_all: list[dict[str, Any]] = []
    strata_summary: dict[str, dict[str, int]] = {}
    eff_percent = percent if percent is not None else Fraction(1, 1)

    for stratum, rows in sorted(strata_groups.items()):
        rows.sort(key=lambda r: (-r["log_ppl"], r["line"], r["message_index"], r.get("uuid") or ""))
        if min_log_ppl is not None:
            chosen = [r for r in rows if r["log_ppl"] >= min_log_ppl]
        elif top is not None:
            chosen = rows[:top]
        else:
            quota = math.ceil(Fraction(len(rows), 100) * eff_percent)
            chosen = rows[:quota]
        selected_all.extend(chosen)
        strata_summary[stratum] = {"eligible": len(rows), "selected": len(chosen)}

    report = {
        "triage_contract": "PPL is a stratified anomaly selector for ok|issue|uncertain human/agent audit; NEVER auto-delete short STEM answers by raw PPL.",
        "total_eligible": sum(v["eligible"] for v in strata_summary.values()),
        "total_selected": len(selected_all),
        "strata": strata_summary,
        "skipped": {k: v for k, v in skipped.items() if v > 0},
    }
    return selected_all, report


def load_review_contexts(
    original_path: Path,
    candidates_path: Path,
    *,
    offset: int = 0,
    limit: int = 5,
) -> list[dict[str, Any]]:
    """Fetch original conversations for a paginated batch `[offset : offset + limit]` of anomaly candidates."""
    raw_cands = [rec for _, rec in _iter_jsonl_safe(candidates_path) if rec is not None]
    batch = raw_cands[offset : offset + limit]
    if not batch:
        return []

    wanted_uuids = {_uuid_of(c) for c in batch if _uuid_of(c) is not None}
    wanted_lines = {int(c["line"]) for c in batch if _uuid_of(c) is None and type(c.get("line")) is int}

    by_uuid: dict[str, tuple[int, dict[str, Any]]] = {}
    by_line: dict[int, dict[str, Any]] = {}

    for line_no, rec in _iter_jsonl_safe(original_path):
        if rec is None:
            continue
        uid = _uuid_of(rec)
        if uid and uid in wanted_uuids:
            by_uuid[uid] = (line_no, rec)
        if line_no in wanted_lines:
            by_line[line_no] = rec
        if len(by_uuid) == len(wanted_uuids) and len(by_line) == len(wanted_lines):
            break

    contexts: list[dict[str, Any]] = []
    for idx, cand in enumerate(batch, start=offset + 1):
        uid = _uuid_of(cand)
        if uid is not None:
            if uid not in by_uuid:
                raise ValueError(f"Candidate #{idx} (uuid={uid}) not found in {original_path}")
            actual_line, orig = by_uuid[uid]
        else:
            ln = cand.get("line")
            if type(ln) is not int or ln not in by_line:
                raise ValueError(f"Candidate #{idx} (line={ln}) not found in {original_path}")
            actual_line, orig = ln, by_line[ln]

        tmeta = assistant_turn_meta(orig)
        m_idx = cand.get("message_index")
        if not tmeta or (m_idx is not None and (type(m_idx) is not int or m_idx not in tmeta)):
            raise ValueError(f"Candidate #{idx} has invalid assistant message_index={m_idx!r}")

        contexts.append({
            "candidate": {**cand, "resolved_original_line": actual_line},
            "review_message_indices": sorted(tmeta.keys()) if m_idx is None else [m_idx],
            "review_guidelines": {
                "allowed_verdicts": ["ok", "issue", "uncertain"],
                "required_fields": ["uuid", "message_index", "log_ppl", "stratum", "verdict", "evidence"],
                "anti_bias_rule": "Inspect full prompt + <think> + tool calls/responses; do NOT reject correct concise/boxed answers solely due to high PPL.",
            },
            "original": orig,
        })
    return contexts


def _parse_percent_fraction(raw: str) -> Fraction:
    try:
        val = Fraction(raw)
    except (ValueError, ZeroDivisionError) as exc:
        raise argparse.ArgumentTypeError("percent must be a valid number") from exc
    if not (Fraction(0, 1) < val <= Fraction(100, 1)):
        raise argparse.ArgumentTypeError("percent must satisfy 0 < percent <= 100")
    return val


def _load_fast_tokenizer_and_hashes(tokenizer_dir: Path) -> tuple[Any, str, str]:
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    from transformers import AutoTokenizer  # type: ignore

    tok = AutoTokenizer.from_pretrained(tokenizer_dir.resolve(), local_files_only=True, use_fast=True)
    if not getattr(tok, "is_fast", False) or not isinstance(getattr(tok, "chat_template", None), str):
        raise ValueError(f"Fast tokenizer with chat_template required at {tokenizer_dir}")
    tok_sha = hashlib.sha256(tok.backend_tokenizer.to_str().encode("utf-8")).hexdigest()
    tpl_sha = hashlib.sha256(tok.chat_template.encode("utf-8")).hexdigest()
    return tok, tok_sha, tpl_sha


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="Zero-generation prompt-logprob PPL pre-screener & 2D length-bucketed anomaly triage CLI."
    )
    sub = ap.add_subparsers(dest="cmd", required=True)

    # 1) score
    p_sc = sub.add_parser("score", help="Score assistant turns via zero-gen /v1/completions prompt_logprobs")
    p_sc.add_argument("--input", type=Path, required=True, help="Input SFT JSONL")
    p_sc.add_argument("--output", type=Path, required=True, help="Output crash-safe PPL score JSONL")
    p_sc.add_argument("--base-url", required=True, help="OpenAI/vLLM base URL (e.g. http://127.0.0.1:8000/v1)")
    p_sc.add_argument("--model", required=True, help="Served model identifier")
    p_sc.add_argument("--tokenizer-dir", type=Path, required=True, help="Local fast HF tokenizer directory")
    p_sc.add_argument("--api-key-env", default="VLLM_API_KEY", help="Env var holding API key (default: VLLM_API_KEY)")
    p_sc.add_argument("--allow-empty-key", action="store_true", help="Allow empty key for local unauthenticated vLLM")
    p_sc.add_argument(
        "--include-thinking",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Condition final answer on `<think>` / `reasoning_content` when present (default: True)",
    )
    p_sc.add_argument(
        "--score-span",
        choices=["answer", "full_assistant"],
        default="answer",
        help="Score visible answer conditioned on thinking (`answer`) or entire assistant turn (`full_assistant`)",
    )
    p_sc.add_argument("--concurrency", type=int, default=4)
    p_sc.add_argument("--batch-size", type=int, default=16)
    p_sc.add_argument("--limit", type=int, default=None)
    p_sc.add_argument("--timeout", type=float, default=120.0)
    p_sc.add_argument("--retries", type=int, default=3)

    # 2) select
    p_sel = sub.add_parser(
        "select",
        help="Join scores by UUID and select top high-PPL anomalies per (turn_type x length_bucket) stratum",
    )
    p_sel.add_argument("original", type=Path, help="Original or filtered SFT JSONL")
    p_sel.add_argument("scores", type=Path, help="PPL score JSONL produced by `score`")
    p_sel.add_argument(
        "--verify-line",
        action="store_true",
        help="Require score `line` to equal `original` line even when `uuid` matches (off by default for filtered subsets)",
    )
    p_sel.add_argument(
        "--allow-line",
        action="store_true",
        help="Allow 1-based line fallback when `uuid` is absent and file provenance is identical",
    )
    sel_mode = p_sel.add_mutually_exclusive_group()
    sel_mode.add_argument("--percent", type=_parse_percent_fraction, help="Top percentage per stratum, rounded up (default: 1)")
    sel_mode.add_argument("--top", type=int, help="Exact maximum candidates per stratum")
    sel_mode.add_argument("--min-log-ppl", type=float, help="Inclusive natural-log PPL threshold per stratum")
    p_sel.add_argument("--out", type=Path, default=None, help="Optional output JSONL path (default: stdout)")
    p_sel.add_argument("--report", type=Path, default=None, help="Optional JSON summary report path (also printed to stderr)")

    # 3) context
    p_ctx = sub.add_parser("context", help="Load paginated original conversations for selected anomaly candidates")
    p_ctx.add_argument("original", type=Path, help="Original SFT JSONL")
    p_ctx.add_argument("candidates", type=Path, help="Selected candidates JSONL from `select`")
    p_ctx.add_argument("--offset", type=int, default=0, help="0-based candidate offset (default: 0)")
    p_ctx.add_argument("--limit", type=int, default=5, help="Max candidates in this review batch (default: 5)")
    p_ctx.add_argument("--out", type=Path, default=None, help="Optional output JSONL path (default: stdout)")

    args = ap.parse_args(argv)

    if args.cmd == "score":
        if args.concurrency < 1 or args.batch_size < 1 or (args.limit is not None and args.limit < 1):
            ap.error("--concurrency, --batch-size, and --limit must be >= 1")
        if args.input.resolve() == args.output.resolve():
            ap.error("--input and --output must be distinct files")
        api_key = os.environ.get(args.api_key_env) or os.environ.get("OPENAI_API_KEY") or ""
        if not api_key and not args.allow_empty_key:
            ap.error(f"Set {args.api_key_env} in environment or pass --allow-empty-key for local vLLM")
        tok, tok_sha, tpl_sha = _load_fast_tokenizer_and_hashes(args.tokenizer_dir)
        summary = asyncio.run(
            run_score_pipeline(
                args.input,
                args.output,
                tokenizer=tok,
                tokenizer_sha256=tok_sha,
                template_sha256=tpl_sha,
                base_url=args.base_url,
                api_key=api_key,
                model=args.model,
                include_thinking=args.include_thinking,
                score_span=args.score_span,
                concurrency=args.concurrency,
                batch_size=args.batch_size,
                limit=args.limit,
                timeout=args.timeout,
                retries=args.retries,
            )
        )
        print(json.dumps(summary, indent=2, ensure_ascii=False, allow_nan=False))
        return 0

    if args.cmd == "select":
        if args.top is not None and args.top <= 0:
            ap.error("--top must be >= 1")
        if args.min_log_ppl is not None and not is_finite_number(args.min_log_ppl):
            ap.error("--min-log-ppl must be finite")
        selected, rep = collect_stratified_anomalies(
            args.original,
            args.scores,
            verify_line=args.verify_line,
            allow_line=args.allow_line,
            percent=args.percent,
            top=args.top,
            min_log_ppl=args.min_log_ppl,
        )
        if args.out:
            args.out.parent.mkdir(parents=True, exist_ok=True)
            with args.out.open("w", encoding="utf-8") as f:
                for row in selected:
                    f.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
        else:
            for row in selected:
                print(json.dumps(row, ensure_ascii=False, allow_nan=False), file=sys.stdout)
        print(json.dumps(rep, ensure_ascii=False, allow_nan=False), file=sys.stderr)
        if args.report:
            args.report.parent.mkdir(parents=True, exist_ok=True)
            args.report.write_text(json.dumps(rep, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        return 0

    if args.cmd == "context":
        if args.offset < 0 or args.limit <= 0:
            ap.error("--offset must be >= 0 and --limit must be >= 1")
        ctxs = load_review_contexts(
            args.original,
            args.candidates,
            offset=args.offset,
            limit=args.limit,
        )
        if args.out:
            args.out.parent.mkdir(parents=True, exist_ok=True)
            with args.out.open("w", encoding="utf-8") as f:
                for row in ctxs:
                    f.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
        else:
            for row in ctxs:
                print(json.dumps(row, ensure_ascii=False, allow_nan=False), file=sys.stdout)
        return 0

    return 0


if __name__ == "__main__":
    sys.exit(main())
