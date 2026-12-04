"""Pi coding agent (pi) adapter: session parser and headless driver."""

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

    try:
        with open(transcript_path, "r", encoding="utf-8", errors="ignore") as f:
            for ln in f:
                if '"usage"' not in ln:
                    continue
                try:
                    o = json.loads(ln)
                except Exception:
                    continue
                if o.get("type") != "message":
                    continue
                msg = o.get("message") or {}
                usage = msg.get("usage")
                if not isinstance(usage, dict):
                    continue
                ts = iso_to_utc_str(str(o.get("timestamp") or ""))
                if not ts or ts < start_utc_str:
                    continue

                i_tok = int(usage.get("input") or 0) + int(usage.get("cacheWrite") or 0)
                c_tok = int(usage.get("cacheRead") or 0)
                o_tok = int(usage.get("output") or 0)
                ctx = i_tok + c_tok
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

                m = str(msg.get("model") or "pi-unknown")
                models[m] += tot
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
        cli="pi",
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
    sessions_dir: str = "~/.pi/agent/sessions",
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
        cid = base.split("_")[-1] if "_" in base else base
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
    cmd = ["pi", "-p"]
    if model:
        cmd.extend(["--model", model])
    cmd.append(prompt)
    return cmd
