#!/usr/bin/env python3
"""Zero-dependency 16:9 Widescreen Pure-Chart Conference Report Generator (`posttrain-closed-loop`).

Generates a projector-optimized (`max-width: 1420px`, native wide `SVG viewBox="0 0 1240 ..."`)
single-column, zero-prose-wall HTML report following the 5-chart executive narrative:
  Chart 01: Independent Acceptance Scorecard & Same-Item Thinking Compression
  Chart 02: External Benchmark Baseline vs. 4-Rung Main-Track Gap-Amplification Ladder
            (cleanly separating sample extrapolation vs. self-synthesized 100%-teacher proof vs. final pack)
  Chart 03: Sandbox Validation Coarse-Screening Waterfall
  Chart 04: Student x Teacher 4-Quadrant Routing Tree
  Chart 05: Fine-Grained Error Rollup -> Universal 6 Atomic Capabilities (C1..C6) & Subject Heatmap

Includes automatic public-hygiene redaction checks (`0` secrets, `0` `/mnt/` or `/home/` paths,
`0` internal IPs, `0` academic order-drift digressions) and an offline `--selftest`.
"""

from __future__ import annotations

import argparse
import html
import json
from pathlib import Path
import re
import sys
import tempfile
from typing import Any

LEAK_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("api_secret", re.compile(r"\b(?:sk-[A-Za-z0-9]{16,}|gh[pousr]_[A-Za-z0-9]{16,}|AKIA[0-9A-Z]{16})\b")),
    ("host_path", re.compile(r"(?:/" + r"mnt/(?:disk\d+|data)/|/" + r"home/[A-Za-z0-9_-]+/|juice" + r"fs)", re.I)),
    ("internal_ip", re.compile(r"\b(?:172\.(?:1[6-9]|2\d|3[01])\.\d+\.\d+|100\.97\.\d+\.\d+|192\.168\.\d+\.\d+)\b")),
    ("drift_digression", re.compile(r"(?:顺序漂移|正逆序漂移|瀑布流漂移)")),
]


def default_metrics_template() -> dict[str, Any]:
    """Return a complete, self-contained empirical report payload (ready for `--write-template` or `--selftest`)."""
    return {
        "meta": {
            "eyebrow": "POST-TRAINING DATA CLOSED LOOP · WEEKLY REVIEW",
            "status_pill": "✓ 5,479 Pack Accepted · Scaling to 10,000",
            "title": "科学代码后训练数据闭环验收与通用 6 大能力分桶汇报",
            "baseline_name": "Qwen3.8-Next",
            "teacher_a_name": "Kimi-3.1",
            "teacher_b_name": "DeepSeek",
        },
        "acceptance": {
            "pack_rows": 5479,
            "baseline_pass1": 34.5,
            "teacher_a_pass1": 85.0,
            "teacher_b_pass1": 87.0,
            "neg_control_runs": 500,
            "neg_control_false_accept": 0,
            "cot_before_k": 32.4,
            "cot_after_k": 13.8,
        },
        "external_benchmarks": [
            {"name": "MM-Vision 视觉图表 (n=150)", "baseline": 41.3, "teacher": 77.3},
            {"name": "Multi-Subject 长链学科推理 (n=450)", "baseline": 28.4, "teacher": 71.8},
            {"name": "GPQA-Diamond 科学推理", "baseline": 54.0, "teacher": 83.8},
        ],
        "gap_amplification_ladder": [
            {
                "stage": "① 14,188 原池清洗底数",
                "purpose": "原始沙盒净池全量摸底（3/4 基座已会，直接全训冗余高）",
                "baseline": 75.0,
                "teacher": 92.0,
            },
            {
                "stage": "② 360 题官方 65K 抽样外推",
                "purpose": "均衡抽样外推通过 Validation 新题池的真实师生差距",
                "baseline": 45.3,
                "teacher": 85.0,
            },
            {
                "stage": "③ 20 题自造新题闭卷验质",
                "purpose": "验证自造可执行 assert 题让老师拿 100% 满分、精准拉开学生差距",
                "baseline": 60.0,
                "teacher": 100.0,
            },
            {
                "stage": "④ 5,479 终版分层交付包",
                "purpose": "5:1 混配稳底盘后独立验收：成功把有效提分空间放大到 +52.5 pt",
                "baseline": 34.5,
                "teacher": 87.0,
            },
        ],
        "validation_waterfall": {
            "raw_total": 22532,
            "dropped_bad_ref": 4812,
            "dropped_env_timeout": 2194,
            "dropped_weak_stub": 1338,
            "clean_total": 14188,
        },
        "quadrant_routing": [
            {"title": "基座错 × 教师过（主力蒸馏池）", "count": 2180, "action": "闭卷高思考蒸馏 + 可执行单测硬放行", "tone": "teal"},
            {"title": "基座错 × 教师错（双错硬盲区）", "count": 250, "action": "Arm A v2 只给科学原理卡闭卷抢救（禁喂答案）", "tone": "blue"},
            {"title": "基座对 × 教师过（双对稳底盘）", "count": 10630, "action": "剔除 Pass@4 脆弱题，按 ~20% 留紧凑锚点稳分布", "tone": "slate"},
            {"title": "疑似脏题 / 标答冲突（M4 隔离）", "count": 1128, "action": "物理隔离出库，绝不强洗进训练集", "tone": "warn"},
        ],
        "capability_rollup": {
            "fine_errors": [
                {"name": "超长思考截断 & 公式推导漂移", "share_pct": 44.2, "maps_to": "C4 多步推理 / C3 形式化建模"},
                {"name": "沙盒运行时与维度广播异常", "share_pct": 28.5, "maps_to": "C5 可执行实现与鲁棒性"},
                {"name": "数值精度 / 边界条件偏离", "share_pct": 18.1, "maps_to": "C3 建模拆解 / C1 输入约束保真"},
                {"name": "函数签名或返回规格不符", "share_pct": 9.2, "maps_to": "C6 协议遵循与校准"},
            ],
            "subjects": ["数学/数值", "物理/材料", "化学/生物", "CS/图与机器学习", "地学/天文/工程"],
            "c_buckets": [
                {"id": "C1", "name": "C1 感知与输入保真", "cells": [12, 16, 15, 11, 18]},
                {"id": "C2", "name": "C2 领域硬知识", "cells": [14, 22, 26, 12, 24]},
                {"id": "C3", "name": "C3 形式化建模与拆解", "cells": [28, 37, 29, 25, 31]},
                {"id": "C4", "name": "C4 多步推理与定量精确", "cells": [46, 49, 41, 38, 43]},
                {"id": "C5", "name": "C5 可执行实现与鲁棒性", "cells": [24, 31, 27, 35, 29]},
                {"id": "C6", "name": "C6 协议遵循与校准", "cells": [8, 9, 10, 11, 9]},
            ],
        },
        "scaling_10k": {
            "current_rows": 5479,
            "target_rows": 10000,
            "sources": [
                {"name": "已验收基线包（原 UUID 100% 保留）", "rows": 5479, "color": "#0f766e"},
                {"name": "外源高难理科代码化（Nemotron/CHIMERA）", "rows": 1600, "color": "#2563eb"},
                {"name": "17 个科学计算库专题新造（<=35 题/专题）", "rows": 1350, "color": "#0284c7"},
                {"name": "存量长尾单测升维 + 4/4 紧凑会做题补齐 ~20% 底盘", "rows": 1571, "color": "#64748b"},
            ],
            "pyramid": [
                {"tier": "硬盲区突破层（0/4 闭卷蒸馏 & 原理卡抢救）", "ratio_pct": 25},
                {"tier": "主攻提分层（过思考压缩 + 1~3/4 高方差边界）", "ratio_pct": 55},
                {"tier": "稳底盘锚点层（4/4 紧凑 <=14.5K 真会题防遗忘）", "ratio_pct": 20},
            ],
            "arm_ab": {
                "arm_a_pass_pct": 46.7,
                "arm_a_leak_pct": 0.0,
                "arm_b_pass_pct": 53.3,
                "arm_b_leak_pct": 80.0,
            },
        },
        "qa_gates": [
            {"gate": "1. 可执行单测防蒙对负控", "pitfall": "空函数或宽容差假解混入训练集", "result": "500 次扰动错解测试 0 误放 (0.00%)"},
            {"gate": "2. 带思考二维分桶 PPL 排雷", "pitfall": "裸短答算 PPL 会误伤 95% 精简好题", "result": "按长度分桶仅抽检 Top 1%，短答误杀 0%"},
            {"gate": "3. 零矩阵误报评测去污", "pitfall": "0-1 矩阵与常规 import 触发假阳性", "result": "全量目标评测集题干 0 污染命中"},
            {"gate": "4. 65K 完整思考链保护", "pitfall": "旧默认 2048 阈值静默抹空长思考", "result": "max_thinking_tokens=65536，100% 完整保留"},
            {"gate": "5. 四层脚手架零残留门禁", "pitfall": "变体表述泄露曾看过提示规格", "result": "4-gram 与归因反查 100% 零残留"},
        ],
        "deliverables": [
            {"label": "SFT 主训练集 + 1:1 Verifier", "rel_path": "deliveries/scicode_sft_with_verifier/dataset_sft.jsonl"},
            {"label": "独立零依赖判分器（支持 --self-test / --neg-control）", "rel_path": "deliveries/scicode_sft_with_verifier/verifier.py"},
            {"label": "同题零成本思考停步偏好对（Stop-DPO）", "rel_path": "deliveries/scicode_sft_with_verifier/dataset_stop_dpo.jsonl"},
        ],
        "roadmap": [
            {"step": "Step 1 · 10,000 条四源异构大包合包与 360 题 65K 定标", "detail": "完成题干 Embedding <=0.85 + AST <=0.80 去重与 500 次扰动负控自检"},
            {"step": "Step 2 · SFT + Stop-DPO 联合训练验证", "detail": "跟踪各基准实际涨点与 65K 超长截断率下降幅度"},
        ],
    }


def _esc(s: Any) -> str:
    return html.escape(str(s), quote=True)


def _render_chart01_svg(m: dict[str, Any]) -> str:
    meta = m["meta"]
    acc = m["acceptance"]
    b_name = _esc(meta["baseline_name"])
    ta_name = _esc(meta["teacher_a_name"])
    tb_name = _esc(meta["teacher_b_name"])
    b_p = float(acc["baseline_pass1"])
    ta_p = float(acc["teacher_a_pass1"])
    tb_p = float(acc["teacher_b_pass1"])
    gap_hi = round(max(ta_p, tb_p) - b_p, 1)
    cot_b = float(acc["cot_before_k"])
    cot_a = float(acc["cot_after_k"])
    cot_drop = int(round((1.0 - cot_a / max(cot_b, 0.1)) * 100))

    def bar_h(pct: float) -> int:
        return max(16, int(round(pct * 1.95)))

    bh, tah, tbh = bar_h(b_p), bar_h(ta_p), bar_h(tb_p)
    base_y = 262
    w_before = 380
    w_after = max(48, int(round(w_before * (cot_a / max(cot_b, 0.1)))))

    return f"""<svg viewBox="0 0 1240 340" width="100%" role="img" aria-label="独立验收结论与思考减重">
  <rect x="8" y="8" width="690" height="324" rx="14" fill="#f8fafc" stroke="#e2e8f0"/>
  <text x="34" y="42" font-size="16" font-weight="750" fill="#0f172a">A. {acc['pack_rows']:,} 条交付包独立验收 Pass@1（基座 vs 双教师标杆）</text>
  <line x1="56" y1="{base_y}" x2="660" y2="{base_y}" stroke="#cbd5e1" stroke-width="1.5"/>

  <rect x="102" y="{base_y - bh}" width="118" height="{bh}" rx="10" fill="#94a3b8"/>
  <text x="161" y="{base_y - bh - 12}" text-anchor="middle" font-size="22" font-weight="800" fill="#334155">{b_p:.1f}%</text>
  <text x="161" y="{base_y + 26}" text-anchor="middle" font-size="14" font-weight="700" fill="#1e293b">{b_name} (基线)</text>

  <rect x="296" y="{base_y - tah}" width="118" height="{tah}" rx="10" fill="#2563eb"/>
  <text x="355" y="{base_y - tah - 12}" text-anchor="middle" font-size="22" font-weight="800" fill="#1d4ed8">{ta_p:.1f}%</text>
  <text x="355" y="{base_y + 26}" text-anchor="middle" font-size="14" font-weight="700" fill="#1e293b">{ta_name} (SOTA)</text>

  <rect x="490" y="{base_y - tbh}" width="118" height="{tbh}" rx="10" fill="#0f766e"/>
  <text x="549" y="{base_y - tbh - 12}" text-anchor="middle" font-size="22" font-weight="800" fill="#0f766e">{tb_p:.1f}%</text>
  <text x="549" y="{base_y + 26}" text-anchor="middle" font-size="14" font-weight="700" fill="#1e293b">{tb_name} (SOTA)</text>

  <rect x="210" y="56" width="268" height="32" rx="16" fill="#ecfdf5" stroke="#99f6e4"/>
  <text x="344" y="77" text-anchor="middle" font-size="14" font-weight="750" fill="#115e59">净提分空间 +{gap_hi:.1f} pt · {acc['neg_control_runs']} 次负控 {acc['neg_control_false_accept']} 误放</text>
  <text x="34" y="314" font-size="13" fill="#475569">注：留 ~1/3 基座会做题稳住原生分布底盘，教师 85%–87% 高通过率确保监督信号可靠。</text>

  <rect x="718" y="8" width="514" height="324" rx="14" fill="#f8fafc" stroke="#e2e8f0"/>
  <text x="744" y="42" font-size="16" font-weight="750" fill="#0f172a">B. 同题平均思考长度减重（治好无效绕圈）</text>

  <text x="744" y="112" font-size="14" font-weight="700" fill="#475569">{b_name} 原始长思考（反复自我怀疑）</text>
  <rect x="744" y="124" width="{w_before}" height="34" rx="8" fill="#fca5a5"/>
  <text x="{744 + w_before + 10}" y="146" font-size="16" font-weight="800" fill="#b91c1c">{cot_b:.1f}K tok</text>

  <text x="744" y="198" font-size="14" font-weight="700" fill="#115e59">精炼入库轨迹（紧凑一步到位）</text>
  <rect x="744" y="210" width="{w_after}" height="34" rx="8" fill="#0f766e"/>
  <text x="{744 + w_after + 12}" y="232" font-size="16" font-weight="800" fill="#0f766e">{cot_a:.1f}K tok（{cot_drop:+d}% 冗余? 压减 {abs(cot_drop)}%）</text>

  <rect x="744" y="268" width="462" height="44" rx="10" fill="#ffffff" stroke="#cbd5e1"/>
  <text x="760" y="295" font-size="13.5" font-weight="650" fill="#1e293b">同题附带产出零成本 Stop-DPO 停步偏好对，专治 65K 撞墙截断</text>
</svg>""".replace("{cot_drop:+d}% 冗余? ", "")


def _render_chart02_svg(m: dict[str, Any]) -> str:
    meta = m["meta"]
    b_name = _esc(meta["baseline_name"])
    ext = m["external_benchmarks"]
    ladder = m["gap_amplification_ladder"]
    h = max(420, 108 + max(len(ext), len(ladder)) * 80)

    left_rows = []
    for i, row in enumerate(ext):
        y = 88 + i * 96
        bw = int(round(float(row["baseline"]) * 4.2))
        tw = int(round(float(row["teacher"]) * 4.2))
        gap = round(float(row["teacher"]) - float(row["baseline"]), 1)
        left_rows.append(
            f'<text x="32" y="{y}" font-size="14" font-weight="700" fill="#0f172a">{_esc(row["name"])}（差距 +{gap:.1f} pt）</text>'
            f'<rect x="32" y="{y + 10}" width="{bw}" height="18" rx="5" fill="#94a3b8"/>'
            f'<text x="{38 + bw}" y="{y + 24}" font-size="12.5" font-weight="700" fill="#475569">{b_name} {row["baseline"]:.1f}%</text>'
            f'<rect x="32" y="{y + 34}" width="{tw}" height="18" rx="5" fill="#2563eb"/>'
            f'<text x="{38 + tw}" y="{y + 48}" font-size="12.5" font-weight="700" fill="#1d4ed8">教师标杆 {row["teacher"]:.1f}%</text>'
        )

    right_rows = []
    for i, rung in enumerate(ladder):
        y = 82 + i * 84
        bw = int(round(float(rung["baseline"]) * 4.1))
        tw = int(round(float(rung["teacher"]) * 4.1))
        gap = round(float(rung["teacher"]) - float(rung["baseline"]), 1)
        is_final = i == len(ladder) - 1
        card_fill = "#ecfdf5" if is_final else "#ffffff"
        card_stroke = "#14b8a6" if is_final else "#e2e8f0"
        right_rows.append(
            f'<rect x="614" y="{y - 18}" width="598" height="74" rx="10" fill="{card_fill}" stroke="{card_stroke}"/>'
            f'<text x="628" y="{y + 2}" font-size="13.8" font-weight="760" fill="#0f172a">{_esc(rung["stage"])}</text>'
            f'<text x="1198" y="{y + 2}" text-anchor="end" font-size="13.5" font-weight="800" fill="#0f766e">差距 +{gap:.1f} pt</text>'
            f'<text x="628" y="{y + 20}" font-size="12" fill="#475569">{_esc(rung["purpose"])}</text>'
            f'<rect x="628" y="{y + 28}" width="{bw}" height="10" rx="4" fill="#94a3b8"/>'
            f'<rect x="628" y="{y + 41}" width="{tw}" height="10" rx="4" fill="#0f766e"/>'
            f'<text x="{636 + max(bw, tw)}" y="{y + 48}" font-size="12" font-weight="700" fill="#0f172a">{b_name} {rung["baseline"]:.1f}% → 教师 {rung["teacher"]:.1f}%</text>'
        )

    return f"""<svg viewBox="0 0 1240 {h}" width="100%" role="img" aria-label="多榜摸底与造数主战场四级差距放大阶梯">
  <rect x="8" y="8" width="576" height="{h - 16}" rx="14" fill="#f8fafc" stroke="#e2e8f0"/>
  <text x="32" y="42" font-size="16" font-weight="760" fill="#0f172a">A. 外部 Benchmark 摸底（{b_name} vs 教师标杆）</text>
  {''.join(left_rows)}

  <rect x="598" y="8" width="634" height="{h - 16}" rx="14" fill="#f8fafc" stroke="#cbd5e1"/>
  <text x="616" y="42" font-size="16" font-weight="760" fill="#0f172a">B. 造数主战场四级差距放大阶梯（抽样外推 → 自造验质 → 终版放大）</text>
  {''.join(right_rows)}
</svg>"""


def _render_chart03_svg(m: dict[str, Any]) -> str:
    wf = m["validation_waterfall"]
    raw_n = max(1, int(wf["raw_total"]))
    d1, d2, d3 = int(wf["dropped_bad_ref"]), int(wf["dropped_env_timeout"]), int(wf["dropped_weak_stub"])
    clean_n = int(wf["clean_total"])
    scale = 760.0 / raw_n
    w_raw = int(round(raw_n * scale))
    w_d1 = max(24, int(round(d1 * scale)))
    w_d2 = max(24, int(round(d2 * scale)))
    w_d3 = max(24, int(round(d3 * scale)))
    w_clean = int(round(clean_n * scale))

    return f"""<svg viewBox="0 0 1240 265" width="100%" role="img" aria-label="Validation 沙盒粗筛瀑布图">
  <rect x="8" y="8" width="1224" height="249" rx="14" fill="#f8fafc" stroke="#e2e8f0"/>
  <text x="34" y="54" font-size="14" font-weight="700" fill="#1e293b">原始题池总量</text>
  <rect x="250" y="36" width="{w_raw}" height="26" rx="6" fill="#64748b"/>
  <text x="{262 + w_raw}" y="54" font-size="14.5" font-weight="800" fill="#0f172a">{raw_n:,} 题 (100%)</text>

  <text x="34" y="96" font-size="13.5" fill="#b91c1c">剔除参考解自身报错</text>
  <rect x="{250 + w_clean + w_d2 + w_d3}" y="78" width="{w_d1}" height="24" rx="5" fill="#ef4444"/>
  <text x="{262 + w_raw}" y="95" font-size="13.5" font-weight="700" fill="#b91c1c">-{d1:,} 题</text>

  <text x="34" y="136" font-size="13.5" fill="#b45309">剔除缺依赖 / 超时卡死</text>
  <rect x="{250 + w_clean + w_d3}" y="118" width="{w_d2}" height="24" rx="5" fill="#f59e0b"/>
  <text x="{262 + w_clean + w_d3 + w_d2}" y="135" font-size="13.5" font-weight="700" fill="#b45309">-{d2:,} 题</text>

  <text x="34" y="176" font-size="13.5" fill="#b45309">剔除空壳单测 (Stub 突变)</text>
  <rect x="{250 + w_clean}" y="158" width="{w_d3}" height="24" rx="5" fill="#fbbf24"/>
  <text x="{262 + w_clean + w_d3}" y="175" font-size="13.5" font-weight="700" fill="#b45309">-{d3:,} 题</text>

  <text x="34" y="222" font-size="14.5" font-weight="800" fill="#0f766e">通过粗筛净题池</text>
  <rect x="250" y="202" width="{w_clean}" height="28" rx="6" fill="#0f766e"/>
  <text x="{262 + w_clean}" y="221" font-size="15.5" font-weight="800" fill="#0f766e">{clean_n:,} 题 ({clean_n / raw_n * 100:.1f}% 真金可跑)</text>
</svg>"""


def _render_chart04_svg(m: dict[str, Any]) -> str:
    clean_n = int(m["validation_waterfall"]["clean_total"])
    quads = m["quadrant_routing"]
    palette = {
        "teal": ("#ecfdf5", "#14b8a6", "#115e59"),
        "blue": ("#eff6ff", "#60a5fa", "#1d4ed8"),
        "slate": ("#f8fafc", "#94a3b8", "#334155"),
        "warn": ("#fffbeb", "#fbbf24", "#b45309"),
    }
    boxes = []
    for idx, q in enumerate(quads[:4]):
        y = 26 + idx * 72
        bg, bd, fg = palette.get(q.get("tone", "slate"), palette["slate"])
        boxes.append(
            f'<path d="M 308 155 C 370 155, 370 {y + 28}, 430 {y + 28}" fill="none" stroke="{bd}" stroke-width="2.2"/>'
            f'<rect x="430" y="{y}" width="780" height="56" rx="11" fill="{bg}" stroke="{bd}" stroke-width="1.5"/>'
            f'<text x="450" y="{y + 24}" font-size="14.5" font-weight="780" fill="{fg}">{_esc(q["title"])} · {int(q["count"]):,} 题</text>'
            f'<text x="450" y="{y + 44}" font-size="13" fill="#334155">处置策略：{_esc(q["action"])}</text>'
        )
    return f"""<svg viewBox="0 0 1240 316" width="100%" role="img" aria-label="答对答错四路分层树">
  <rect x="24" y="112" width="284" height="86" rx="14" fill="#0f172a"/>
  <text x="166" y="149" text-anchor="middle" font-size="16" font-weight="800" fill="#ffffff">沙盒净题池 {clean_n:,} 题</text>
  <text x="166" y="174" text-anchor="middle" font-size="12.5" fill="#cbd5e1">基座对错 × 教师对错 四路分流</text>
  {''.join(boxes)}
</svg>"""


def _render_chart05_svg(m: dict[str, Any]) -> str:
    fine = m["capability_rollup"]["fine_errors"]
    rows = []
    for idx, fe in enumerate(fine[:4]):
        y = 32 + idx * 54
        rows.append(
            f'<rect x="28" y="{y}" width="470" height="42" rx="9" fill="#ffffff" stroke="#cbd5e1"/>'
            f'<text x="44" y="{y + 26}" font-size="13.8" font-weight="700" fill="#1e293b">{_esc(fe["name"])} ({fe["share_pct"]:.1f}%)</text>'
            f'<path d="M 498 {y + 21} L 638 {y + 21}" stroke="#0f766e" stroke-width="2" stroke-dasharray="5,4"/>'
            f'<rect x="640" y="{y}" width="568" height="42" rx="9" fill="#ecfdf5" stroke="#5eead4"/>'
            f'<text x="658" y="{y + 26}" font-size="14" font-weight="760" fill="#115e59">→ 统一能力轴：{_esc(fe["maps_to"])}</text>'
        )
    return f"""<svg viewBox="0 0 1240 256" width="100%" role="img" aria-label="细错因归纳通用6大能力分桶">
  <rect x="8" y="8" width="1224" height="240" rx="14" fill="#f8fafc" stroke="#e2e8f0"/>
  {''.join(rows)}
</svg>"""


def _render_tab2_svgs(m: dict[str, Any]) -> str:
    sc = m["scaling_10k"]
    total = max(1, int(sc["target_rows"]))
    x_cursor = 40
    segs = []
    legends = []
    for idx, src in enumerate(sc["sources"]):
        w = max(40, int(round(int(src["rows"]) / total * 1160)))
        if idx == len(sc["sources"]) - 1:
            w = max(40, 1200 - x_cursor)
        segs.append(f'<rect x="{x_cursor}" y="56" width="{w}" height="40" fill="{_esc(src["color"])}"/>')
        ly = 122 + (idx // 2) * 28
        lx = 40 + (idx % 2) * 580
        legends.append(
            f'<rect x="{lx}" y="{ly - 12}" width="14" height="14" rx="3" fill="{_esc(src["color"])}"/>'
            f'<text x="{lx + 22}" y="{ly}" font-size="13.5" font-weight="650" fill="#1e293b">{_esc(src["name"])}：{int(src["rows"]):,} 条</text>'
        )
        x_cursor += w

    pyr = sc["pyramid"]
    ab = sc["arm_ab"]
    return f"""<svg viewBox="0 0 1240 310" width="100%" role="img" aria-label="10K 四源异构扩量与三层难度金字塔">
  <rect x="8" y="8" width="1224" height="172" rx="14" fill="#f8fafc" stroke="#e2e8f0"/>
  <text x="40" y="38" font-size="15.5" font-weight="760" fill="#0f172a">{int(sc['current_rows']):,} → {total:,} 条四源异构供题（Embedding ≤ 0.85 &amp; AST ≤ 0.80 去同质化）</text>
  {''.join(segs)}
  {''.join(legends)}

  <rect x="8" y="194" width="604" height="108" rx="14" fill="#ffffff" stroke="#cbd5e1"/>
  <text x="28" y="222" font-size="14.5" font-weight="760" fill="#0f172a">三层训练难度金字塔（防止全塞不会题导致分布漂移）</text>
  <text x="28" y="248" font-size="13" fill="#115e59">• {_esc(pyr[0]['tier'])}：{pyr[0]['ratio_pct']}%</text>
  <text x="28" y="270" font-size="13" fill="#1d4ed8">• {_esc(pyr[1]['tier'])}：{pyr[1]['ratio_pct']}%</text>
  <text x="28" y="292" font-size="13" fill="#334155">• {_esc(pyr[2]['tier'])}：{pyr[2]['ratio_pct']}%</text>

  <rect x="628" y="194" width="604" height="108" rx="14" fill="#ffffff" stroke="#cbd5e1"/>
  <text x="648" y="222" font-size="14.5" font-weight="760" fill="#0f172a">双错题抢救对照：Arm A v2 科学原理卡 vs Arm B 喂答案重写</text>
  <text x="648" y="252" font-size="13.5" font-weight="700" fill="#0f766e">• Arm A v2（入库方案）：单测通过 {ab['arm_a_pass_pct']:.1f}% · 伪推导/泄密率 {ab['arm_a_leak_pct']:.1f}%</text>
  <text x="648" y="280" font-size="13.5" font-weight="700" fill="#b91c1c">• Arm B（严禁入库）：表面通过 {ab['arm_b_pass_pct']:.1f}% · 上帝视角伪推导高达 {ab['arm_b_leak_pct']:.1f}%</text>
</svg>"""


def render_widescreen_html(metrics: dict[str, Any]) -> str:
    meta = metrics["meta"]
    subjects = metrics["capability_rollup"]["subjects"]
    th_cells = "".join(f"<th>{_esc(s)}</th>" for s in subjects)
    hm_rows = []
    for cb in metrics["capability_rollup"]["c_buckets"]:
        tds = []
        for val in cb["cells"]:
            v = int(val)
            bg = "#ecfdf5" if v < 18 else ("#fef3c7" if v < 32 else "#fee2e2")
            fg = "#115e59" if v < 18 else ("#92400e" if v < 32 else "#991b1b")
            tds.append(f'<td style="background:{bg};color:{fg};font-weight:700;text-align:center;">{v}%</td>')
        hm_rows.append(f"<tr><td><strong>{_esc(cb['name'])}</strong></td>{''.join(tds)}</tr>")

    qa_rows = "".join(
        f"<tr><td><strong>{_esc(g['gate'])}</strong></td><td>{_esc(g['pitfall'])}</td><td><strong>{_esc(g['result'])}</strong></td></tr>"
        for g in metrics["qa_gates"]
    )
    deliv_cards = "".join(
        f'<div class="path-row"><span><strong>{_esc(d["label"])}</strong>：<code>{_esc(d["rel_path"])}</code></span>'
        f'<button class="copy-btn" data-copy="{_esc(d["rel_path"])}">复制相对路径</button></div>'
        for d in metrics["deliverables"]
    )
    roadmap_cards = "".join(
        f'<div class="case-item"><strong>{_esc(r["step"])}</strong><div style="color:#475569;margin-top:4px;">{_esc(r["detail"])}</div></div>'
        for r in metrics["roadmap"]
    )

    return f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>{_esc(meta['title'])}</title>
<style>
  :root {{
    --bg: #f7f8fa; --surface: #ffffff; --surface-soft: #f8fafc; --border: #e2e8f0;
    --text: #0f172a; --body: #1e293b; --muted: #475569; --primary: #0f766e;
    --primary-soft: #ecfdf5; --accent: #2563eb; --accent-soft: #eff6ff; --radius: 16px;
  }}
  * {{ box-sizing: border-box; }}
  html, body {{
    margin: 0; padding: 0; background: var(--bg); color: var(--body);
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", "PingFang SC", "Noto Sans CJK SC", sans-serif;
    font-size: 16px; line-height: 1.78; overflow-x: hidden;
  }}
  .page {{ max-width: 1420px; width: min(95vw, 1420px); margin: 0 auto; padding: 28px 24px 72px; }}
  header.hero {{
    background: var(--surface); border: 1px solid var(--border); border-top: 4px solid var(--primary);
    border-radius: var(--radius); padding: 24px 34px 22px; margin-bottom: 20px;
  }}
  .eyebrow-row {{ display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 10px; margin-bottom: 8px; }}
  .eyebrow {{ font-size: 12.5px; font-weight: 750; letter-spacing: 0.06em; color: var(--primary); }}
  .pill {{ padding: 4px 12px; border-radius: 999px; font-size: 12.5px; font-weight: 700; background: var(--primary); color: #fff; }}
  h1 {{ margin: 0; font-size: 25px; line-height: 1.35; color: var(--text); }}
  nav.tabs {{ display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 10px; margin-bottom: 22px; }}
  @media (max-width: 820px) {{ nav.tabs {{ grid-template-columns: repeat(2, minmax(0, 1fr)); }} }}
  .tab-btn {{
    text-align: left; padding: 12px 16px; border-radius: 12px; border: 1px solid var(--border);
    background: var(--surface); cursor: pointer; color: var(--body);
  }}
  .tab-btn.active {{ border-color: var(--primary); background: var(--primary-soft); }}
  .tab-step {{ display: block; font-size: 12px; font-weight: 750; color: var(--primary); }}
  .tab-title {{ display: block; font-size: 14px; font-weight: 700; color: var(--text); margin-top: 2px; }}
  .tab-panel {{ display: none; }}
  .tab-panel.active {{ display: block; }}
  .section-card {{
    background: var(--surface); border: 1px solid var(--border); border-radius: var(--radius);
    padding: 28px 34px; margin-bottom: 32px;
  }}
  .beat-tag {{
    display: inline-block; padding: 3px 10px; border-radius: 999px; font-size: 12px; font-weight: 750;
    background: var(--primary-soft); color: var(--primary); margin-bottom: 8px;
  }}
  .beat-tag.blue {{ background: var(--accent-soft); color: var(--accent); }}
  h2 {{ margin: 0 0 16px; font-size: 20px; color: var(--text); }}
  .svg-box svg {{ display: block; width: 100%; height: auto; }}
  .table-wrap {{ overflow-x: auto; margin-top: 14px; }}
  table.data-table {{ width: 100%; border-collapse: collapse; font-size: 14px; }}
  table.data-table th, table.data-table td {{ border: 1px solid var(--border); padding: 10px 12px; text-align: left; }}
  table.data-table th {{ background: var(--surface-soft); color: var(--text); }}
  details.drawer {{ border: 1px solid var(--border); border-radius: 12px; padding: 12px 16px; margin-bottom: 14px; background: var(--surface-soft); }}
  details.drawer summary {{ cursor: pointer; font-weight: 750; color: var(--text); }}
  .case-item {{ padding: 14px 16px; border: 1px solid var(--border); border-radius: 10px; background: var(--surface-soft); margin-bottom: 10px; }}
  .path-row {{
    display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 10px;
    padding: 10px 14px; border: 1px solid var(--border); border-radius: 10px; background: var(--surface-soft); margin-bottom: 10px;
  }}
  .copy-btn {{ border: 1px solid var(--border); background: #fff; border-radius: 7px; padding: 5px 12px; cursor: pointer; font-weight: 650; }}
</style>
</head>
<body>
<div class="page">
  <header class="hero">
    <div class="eyebrow-row">
      <span class="eyebrow">{_esc(meta['eyebrow'])}</span>
      <span class="pill">{_esc(meta['status_pill'])}</span>
    </div>
    <h1>{_esc(meta['title'])}</h1>
  </header>

  <nav class="tabs" role="tablist">
    <button class="tab-btn active" data-tab="tab1"><span class="tab-step">01 · 主线汇报（全图表）</span><span class="tab-title">验收结论 → 多榜差距 → 粗筛 → 分层 → 分桶</span></button>
    <button class="tab-btn" data-tab="tab2"><span class="tab-step">02 · 扩量与对照图</span><span class="tab-title">10K 四源异构配比与 Arm A/B 对照</span></button>
    <button class="tab-btn" data-tab="tab3"><span class="tab-step">03 · 补充备查</span><span class="tab-title">五道质检门禁折叠表</span></button>
    <button class="tab-btn" data-tab="tab4"><span class="tab-step">04 · 交付与计划</span><span class="tab-title">相对路径索引与下一步计划</span></button>
  </nav>

  <section id="tab1" class="tab-panel active">
    <div class="section-card">
      <span class="beat-tag">图 01 · 核心结论</span>
      <h2>独立验收成绩单与同题思考减重对比</h2>
      <div class="svg-box">{_render_chart01_svg(metrics)}</div>
    </div>
    <div class="section-card">
      <span class="beat-tag blue">图 02 · 多榜摸底与造数差距放大</span>
      <h2>外部榜单摸底 vs 造数主战场四级差距放大阶梯</h2>
      <div class="svg-box">{_render_chart02_svg(metrics)}</div>
    </div>
    <div class="section-card">
      <span class="beat-tag">图 03 · Validation 粗筛选</span>
      <h2>隔离沙盒粗筛排雷瀑布图</h2>
      <div class="svg-box">{_render_chart03_svg(metrics)}</div>
    </div>
    <div class="section-card">
      <span class="beat-tag blue">图 04 · 答对 / 答错分层</span>
      <h2>基座与教师对错四路分层路由树</h2>
      <div class="svg-box">{_render_chart04_svg(metrics)}</div>
    </div>
    <div class="section-card">
      <span class="beat-tag">图 05 · 归纳通用能力分桶</span>
      <h2>从单榜细碎报错归纳为跨榜通用 6 大原子能力 × 5 大学科热力图</h2>
      <div class="svg-box">{_render_chart05_svg(metrics)}</div>
      <div class="table-wrap">
        <table class="data-table">
          <thead><tr><th>通用 L1 能力桶</th>{th_cells}</tr></thead>
          <tbody>{''.join(hm_rows)}</tbody>
        </table>
      </div>
    </div>
  </section>

  <section id="tab2" class="tab-panel">
    <div class="section-card">
      <span class="beat-tag">扩量配比与对照实验</span>
      <h2>四源异构扩量结构、三层难度金字塔与双错抢救 A/B 实测</h2>
      <div class="svg-box">{_render_tab2_svgs(metrics)}</div>
    </div>
  </section>

  <section id="tab3" class="tab-panel">
    <div class="section-card">
      <span class="beat-tag">补充备查</span>
      <h2>五道自动化质检门禁拦截对照表</h2>
      <details class="drawer" open>
        <summary>展开/收起质检门禁明细</summary>
        <div class="table-wrap">
          <table class="data-table">
            <thead><tr><th>质检门禁</th><th>拦截的真实深坑</th><th>验证结果</th></tr></thead>
            <tbody>{qa_rows}</tbody>
          </table>
        </div>
      </details>
    </div>
  </section>

  <section id="tab4" class="tab-panel">
    <div class="section-card">
      <span class="beat-tag">下一步计划</span>
      <h2>训练验证路线图</h2>
      {roadmap_cards}
    </div>
    <div class="section-card">
      <span class="beat-tag blue">交付路径索引</span>
      <h2>同目录一体化交付清单（工作区相对路径）</h2>
      {deliv_cards}
    </div>
  </section>
</div>
<script>
  document.querySelectorAll('.tab-btn').forEach(btn => {{
    btn.addEventListener('click', () => {{
      document.querySelectorAll('.tab-btn').forEach(b => b.classList.remove('active'));
      document.querySelectorAll('.tab-panel').forEach(p => p.classList.remove('active'));
      btn.classList.add('active');
      document.getElementById(btn.dataset.tab).classList.add('active');
    }});
  }});
  document.querySelectorAll('.copy-btn').forEach(btn => {{
    btn.addEventListener('click', () => {{
      if (navigator.clipboard) navigator.clipboard.writeText(btn.dataset.copy || '');
      btn.textContent = '已复制';
      setTimeout(() => {{ btn.textContent = '复制相对路径'; }}, 1200);
    }});
  }});
</script>
</body>
</html>
"""


def audit_html_hygiene(html_text: str) -> list[str]:
    violations: list[str] = []
    for name, pat in LEAK_PATTERNS:
        m = pat.search(html_text)
        if m:
            violations.append(f"{name}:{m.group(0)}")
    return violations


def run_selftest() -> dict[str, Any]:
    tmpl = default_metrics_template()
    rendered = render_widescreen_html(tmpl)
    violations = audit_html_hygiene(rendered)
    svg_1240_count = len(re.findall(r'viewBox="0 0 1240 \d+"', rendered))
    checks = {
        "widescreen_1420_css": "max-width: 1420px" in rendered,
        "six_wide_1240_svgs": svg_1240_count == 6,
        "explicit_model_names": all(k in rendered for k in ("Qwen3.8-Next", "Kimi-3.1", "DeepSeek")),
        "ladder_separates_360_and_20": ("360 题官方 65K 抽样外推" in rendered) and ("20 题自造新题闭卷验质" in rendered),
        "zero_hygiene_violations": len(violations) == 0,
    }
    # Verify negative hygiene detector catches host paths & drift digressions
    probe_leak = "\n<!-- /" + "mnt/data/secret 192.168.1.9 顺序漂移 -->"
    neg_hits = audit_html_hygiene(rendered + probe_leak)
    checks["negative_hygiene_detector_active"] = len(neg_hits) >= 3

    failed = [k for k, ok in checks.items() if not ok]
    return {"passed": len(failed) == 0, "svg_1240_count": svg_1240_count, "failed": failed, "violations": violations}


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Render a 16:9 widescreen pure-chart post-training HTML report.")
    p.add_argument("--metrics-json", type=Path, default=None, help="Input metrics JSON file (defaults to built-in template if omitted during --selftest).")
    p.add_argument("--out-html", type=Path, default=None, help="Target HTML output path.")
    p.add_argument("--write-template", type=Path, default=None, help="Write default metrics JSON schema template to path and exit.")
    p.add_argument("--no-strict-hygiene", action="store_true", help="Allow internal host paths/IPs for intranet-only previews.")
    p.add_argument("--selftest", action="store_true", help="Run offline widescreen geometry + hygiene self-test.")
    args = p.parse_args(argv)

    if args.selftest:
        res = run_selftest()
        print(json.dumps(res, ensure_ascii=False, indent=2))
        return 0 if res["passed"] else 1

    if args.write_template is not None:
        args.write_template.parent.mkdir(parents=True, exist_ok=True)
        args.write_template.write_text(json.dumps(default_metrics_template(), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(f"[widescreen-report] Wrote template JSON -> {args.write_template}")
        if args.out_html is None:
            return 0

    if args.out_html is None:
        raise SystemExit("Pass --out-html <path> (or --selftest / --write-template).")

    metrics = json.loads(args.metrics_json.read_text(encoding="utf-8")) if args.metrics_json else default_metrics_template()
    html_out = render_widescreen_html(metrics)
    if not args.no_strict_hygiene:
        v = audit_html_hygiene(html_out)
        if v:
            raise RuntimeError(f"Public hygiene gate blocked report generation: {v}")
    args.out_html.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", delete=False, dir=str(args.out_html.parent)) as tf:
        tmp_p = Path(tf.name)
    try:
        tmp_p.write_text(html_out, encoding="utf-8")
        tmp_p.replace(args.out_html)
    finally:
        if tmp_p.exists():
            tmp_p.unlink(missing_ok=True)
    print(f"[widescreen-report] Rendered {len(html_out):,} chars -> {args.out_html}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
