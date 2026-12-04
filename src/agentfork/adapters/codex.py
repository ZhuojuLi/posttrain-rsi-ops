"""OpenAI Codex CLI (codex) adapter: session parser and headless driver."""

from __future__ import annotations

import collections
import glob
import json
import os

from agentfork.adapters import iso_to_utc_str
from agentfork.core.schema import SessionRecord


def parse_transcript(
    transcript_path: str,
    *,
    cid: str,
    start_utc_str: str,
    cut_10m_str: str,
    cut_30m_str: str,
    cut_2h_str: str,
) -> SessionRecord | None:
    unc = cac = out = turns = over200k = 0
    tok_10m = tok_30m = tok_2h = turns_10m = 0
    max_ctx = 0
    models: dict[str, int] = collections.defaultdict(int)
    first_ts = last_ts = ""
    current_model = "codex-unknown"
    last_seen_total: int | None = None

    try:
        with open(transcript_path, "r", encoding="utf-8", errors="ignore") as f:
            for ln in f:
                if '"token_count"' not in ln and '"turn_context"' not in ln and '"session_meta"' not in ln:
                    continue
                try:
                    o = json.loads(ln)
                except Exception:
                    continue
                otype = o.get("type")
                payload = o.get("payload") or {}
                if otype in ("turn_context", "session_meta") and isinstance(payload, dict):
                    m = payload.get("model") or payload.get("model_provider")
                    if m:
                        current_model = str(m)
                    continue
                if otype != "event_msg" or not isinstance(payload, dict) or payload.get("type") != "token_count":
                    continue
                info = payload.get("info")
                if not isinstance(info, dict):
                    continue
                tot_usage = info.get("total_token_usage") or {}
                cum_tot = int(tot_usage.get("total_tokens") or 0)
                if last_seen_total is not None and cum_tot == last_seen_total:
                    continue  # deduplicate repeated token_count snapshots
                last_seen_total = cum_tot

                ts = iso_to_utc_str(str(o.get("timestamp") or ""))
                if not ts or ts < start_utc_str:
                    continue
                last_u = info.get("last_token_usage") or {}
                inp_all = int(last_u.get("input_tokens") or 0)
                c_tok = int(last_u.get("cached_input_tokens") or 0)
                i_tok = max(0, inp_all - c_tok)
                o_tok = int(last_u.get("output_tokens") or 0)
                ctx = inp_all
                tot = ctx + o_tok
                if tot == 0:
                    continue

                unc += i_tok
                cac += c_tok
                out += o_tok
                turns += 1
                if ctx > max_ctx:
                    max_ctx = ctx
                if ctx > 200_000:
                    over200k += 1

                models[current_model] += tot
                if not first_ts or ts < first_ts:
                    first_ts = ts
                if not last_ts or ts > last_ts:
                    last_ts = ts

                if ts >= cut_2h_str:
                    tok_2h += tot
                if ts >= cut_30m_str:
                    tok_30m += tot
                if ts >= cut_10m_str:
                    tok_10m += tot
                    turns_10m += 1
    except OSError:
        return None

    if turns == 0:
        return None

    return SessionRecord(
        cli="codex",
        cid=cid,
        root=cid,
        status="RUN" if turns_10m > 0 else "IDLE",
        tot=unc + cac + out,
        unc=unc,
        cac=cac,
        out=out,
        turns=turns,
        over200k=over200k,
        max_ctx=max_ctx,
        tok_10m=tok_10m,
        turns_10m=turns_10m,
        tok_30m=tok_30m,
        tok_2h=tok_2h,
        models=dict(models),
        first_ts=first_ts,
        last_ts=last_ts,
    )


def collect_sessions(
    start_utc_str: str,
    cutoff_epoch: float,
    cut_10m_str: str,
    cut_30m_str: str,
    cut_2h_str: str,
    sessions_dir: str = "~/.codex/sessions",
) -> list[SessionRecord]:
    sdir = os.path.expanduser(sessions_dir)
    if not os.path.isdir(sdir):
        return []
    records: list[SessionRecord] = []
    for tp in glob.glob(os.path.join(sdir, "**", "*.jsonl"), recursive=True):
        try:
            if os.path.getmtime(tp) < cutoff_epoch:
                continue
        except OSError:
            continue
        base = os.path.splitext(os.path.basename(tp))[0]
        cid = base.split("-")[-1] if "-" in base else base
        rec = parse_transcript(
            tp,
            cid=cid,
            start_utc_str=start_utc_str,
            cut_10m_str=cut_10m_str,
            cut_30m_str=cut_30m_str,
            cut_2h_str=cut_2h_str,
        )
        if rec is not None:
            records.append(rec)
    return records


def build_headless_command(prompt: str, *, model: str = "") -> list[str]:
    cmd = ["codex", "exec"]
    if model:
        cmd.extend(["-m", model])
    cmd.append(prompt)
    return cmd
