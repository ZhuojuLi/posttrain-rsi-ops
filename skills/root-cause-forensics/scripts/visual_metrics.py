#!/usr/bin/env python3
"""Visual/layout pixel forensics for rendered slide/page PNGs.

Quantifies ink density, empty-cell whitespace, left-right body skew, and
quadrant void imbalance across one or more labeled image globs in a single run.

Usage:
  python3 visual_metrics.py kimi='kimi/slide-*.png' cand='v42/slide-*.png'
  python3 visual_metrics.py --per-page cand='v42/slide-*.png'
"""
from __future__ import annotations

import argparse
import glob
import statistics
import sys
from pathlib import Path

import numpy as np
from PIL import Image


def measure_image(path: str, color_thresh: int = 45) -> dict[str, float]:
    im = Image.open(path).convert("RGB").resize((480, 270))
    arr = np.asarray(im, dtype=np.int16)

    # Estimate canvas background from border pixels (robust for light or dark slides).
    border = np.concatenate([arr[0], arr[-1], arr[:, 0], arr[:, -1]], axis=0)
    # Quantize to 4-step buckets to avoid slight JPEG/anti-aliasing noise splitting the mode.
    q_border = (border // 4) * 4
    vals, counts = np.unique(q_border.reshape(-1, 3), axis=0, return_counts=True)
    bg = vals[counts.argmax()]

    diff = np.abs(arr - bg).sum(axis=2)
    mask = diff > color_thresh
    ink = float(mask.mean())

    # 30x30 cell grid -> 16x9 = 144 cells on 480x270 canvas.
    h, w = mask.shape
    cs = 30
    cells = [
        float(mask[y : y + cs, x : x + cs].mean())
        for y in range(0, h - cs + 1, cs)
        for x in range(0, w - cs + 1, cs)
    ]
    empty_cells = sum(c < 0.01 for c in cells) / max(len(cells), 1)

    # Body zone (exclude top header band y<18% and footer y>92%) for layout balance.
    y0, y1 = int(h * 0.18), int(h * 0.92)
    ym, xm = (y0 + y1) // 2, w // 2
    body = mask[y0:y1, :]
    left_ink = float(body[:, :xm].mean())
    right_ink = float(body[:, xm:].mean())
    lr_skew = abs(left_ink - right_ink) / (left_ink + right_ink + 1e-4)

    quads = [
        float(mask[y0:ym, :xm].mean()),
        float(mask[y0:ym, xm:].mean()),
        float(mask[ym:y1, :xm].mean()),
        float(mask[ym:y1, xm:].mean()),
    ]
    quad_min = min(quads)
    quad_max = max(quads)
    quad_ratio = quad_max / (quad_min + 0.005)
    body_ink = float(body.mean())

    return {
        "ink": ink,
        "body_ink": body_ink,
        "empty_cells": empty_cells,
        "lr_skew": lr_skew,
        "quad_min": quad_min,
        "quad_max": quad_max,
        "quad_ratio": quad_ratio,
        "q_tl": quads[0],
        "q_tr": quads[1],
        "q_bl": quads[2],
        "q_br": quads[3],
    }


def _flag_page(m: dict[str, float]) -> str:
    flags = []
    if m["empty_cells"] < 0.12:
        flags.append("CROWDED")
    if m["body_ink"] < 0.085 and m["empty_cells"] > 0.44 and m["quad_min"] < 0.032:
        flags.append("EMPTY_VOID")
    elif m["body_ink"] > 0.04 and m["quad_min"] < 0.015 and m["quad_ratio"] > 5.0:
        flags.append("VOID_SKEW")
    if m["quad_ratio"] > 10.0 and m["quad_max"] > 0.55:
        flags.append("CONTRAST_BLOCK")
    if m["body_ink"] < 0.035:
        flags.append("SPARSE")
    return ",".join(flags) if flags else "-"


def main() -> int:
    ap = argparse.ArgumentParser(description="Compute slide ink, whitespace, and layout balance metrics.")
    ap.add_argument(
        "groups",
        nargs="+",
        help="Labeled globs in the form label='path/to/slide-*.png' (or bare glob path).",
    )
    ap.add_argument("--per-page", action="store_true", help="Print per-page breakdown and anomaly flags.")
    ap.add_argument("--include-overview", action="store_true", help="Include overview.png contact sheets in stats.")
    ap.add_argument("--thresh", type=int, default=45, help="RGB L1 delta from background to count as ink (default: 45).")
    args = ap.parse_args()

    print(
        f"{'GROUP':16s} {'N':>3s}  {'INK_MED':>7s}  {'EMPTY_MED':>9s}  {'EMPTY_MIN':>9s}  "
        f"{'LR_SKEW_M':>9s}  {'Q_MIN_MED':>9s}  {'Q_RATIO_M':>9s}  {'ANOMALIES':>9s}"
    )
    print("-" * 100)

    per_group_details: list[tuple[str, list[tuple[str, dict[str, float]]]]] = []

    for spec in args.groups:
        if "=" in spec:
            label, pattern = spec.split("=", 1)
        else:
            label, pattern = Path(spec).parent.name or spec, spec
        files = sorted(glob.glob(pattern))
        if not args.include_overview:
            files = [f for f in files if "overview" not in Path(f).name.lower()]
        if not files:
            print(f"{label:16s}   0  (no files matched: {pattern})")
            continue

        rows = [(f, measure_image(f, color_thresh=args.thresh)) for f in files]
        per_group_details.append((label, rows))

        inks = [m["ink"] for _, m in rows]
        empties = [m["empty_cells"] for _, m in rows]
        skews = [m["lr_skew"] for _, m in rows]
        qmins = [m["quad_min"] for _, m in rows]
        qrats = [m["quad_ratio"] for _, m in rows]
        anomalies = sum(1 for _, m in rows if _flag_page(m) != "-")

        print(
            f"{label:16s} {len(rows):3d}  {statistics.median(inks):7.3f}  "
            f"{statistics.median(empties):9.3f}  {min(empties):9.3f}  "
            f"{statistics.median(skews):9.3f}  {statistics.median(qmins):9.3f}  "
            f"{statistics.median(qrats):9.2f}  {anomalies:9d}"
        )

    if args.per_page:
        for label, rows in per_group_details:
            print(f"\n=== PER-PAGE: {label} ===")
            print(
                f"  {'FILE':20s} {'INK':>6s} {'BODY':>6s} {'EMPTY':>6s} {'LRSKW':>6s} "
                f"{'Q_TL':>6s} {'Q_TR':>6s} {'Q_BL':>6s} {'Q_BR':>6s} {'QRAT':>6s}  FLAG"
            )
            for path, m in rows:
                name = Path(path).name
                print(
                    f"  {name:20s} {m['ink']:6.3f} {m['body_ink']:6.3f} {m['empty_cells']:6.3f} "
                    f"{m['lr_skew']:6.3f} {m['q_tl']:6.3f} {m['q_tr']:6.3f} {m['q_bl']:6.3f} "
                    f"{m['q_br']:6.3f} {m['quad_ratio']:6.2f}  {_flag_page(m)}"
                )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
