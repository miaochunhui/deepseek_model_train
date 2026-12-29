#!/usr/bin/env python3
# Generate sites/opensource/llm-training/pretraining/index.html directly from verified JSON and CSV artifacts in results/.
# Enforces terminology hygiene (no corporate slang, no slash-conjunctions in Chinese prose, no "not X but Y" phrasing) before writing output.

from __future__ import annotations

import argparse
import csv
import datetime
import json
import math
import re
import subprocess
from pathlib import Path

FORBIDDEN_TERMS = (
    "落地",
    "钉死",
    "对齐",
    "收口",
    "落盘",
    "兜底",
    "拍板",
    "假绿",
    "全绿",
    "席位",
    "真源",
    "台账",
    "母本",
    "冒烟",
    "烟测",
    "打满",
    "吃满",
    "硬吃",
    "口径",
    "抓手",
    "赋能",
    "心智负担",
    "消抖",
    "回排",
    "物化",
    "天花板",
    "甜点",
    "SOTA",
    "2×GPU",
    "2 卡",
    "debugmodel",
)

FORBIDDEN_PATTERNS = (
    re.compile(r"不是[^。；！？\n]{1,40}而是"),
    re.compile(r"[\u4e00-\u9fff]\s*/\s*[\u4e00-\u9fff]"),
)


def load_json(repo: Path, rel: str) -> dict:
    return json.loads((repo / rel).read_text(encoding="utf-8"))


def load_series(repo: Path, csv_rel: str, sum_rel: str) -> list[tuple[int, float, float]]:
    meta = load_json(repo, sum_rel)
    start_dt = datetime.datetime.strptime(meta["run"]["start_time"], "%Y-%m-%d %H:%M:%S,%f")
    points: list[tuple[int, float, float]] = []
    with (repo / csv_rel).open(encoding="utf-8") as f:
        for row in csv.DictReader(f):
            ts = datetime.datetime.strptime(row["timestamp"].strip(), "%Y-%m-%d %H:%M:%S.%f")
            points.append((int(row["step"]), (ts - start_dt).total_seconds(), float(row["loss"])))
    return points


def build_wallclock_svg(
    base_pts: list[tuple[int, float, float]],
    opt_pts: list[tuple[int, float, float]],
) -> str:
    W, H = 560, 320
    ML, MR, MT, MB = 52, 20, 34, 42
    PW, PH = W - ML - MR, H - MT - MB
    xmin, xmax = 0.0, 63.0
    ymin, ymax = 2.0, 11.2

    def sx(x: float) -> float:
        return ML + (x - xmin) / (xmax - xmin) * PW

    def sy(y: float) -> float:
        return MT + (ymax - y) / (ymax - ymin) * PH

    out = [
        f'<svg class="chart" viewBox="0 0 {W} {H}" role="img" aria-label="相同 1 分钟训练时间内原始基线与最终优化方案的训练损失下降曲线对比">',
        "<title>相同 1 分钟训练时间的损失下降对比（固定 40 层模型）</title>",
        f'<text x="{ML}" y="20" class="ctitle">图 1：相同 1 分钟训练时间的损失下降对比</text>',
    ]
    for yv in (2, 3, 4, 6, 8, 10):
        yp = sy(yv)
        out.append(f'<line x1="{ML}" y1="{yp:.1f}" x2="{W-MR}" y2="{yp:.1f}" class="grid"/>')
        out.append(f'<text x="{ML-7}" y="{yp+3.5:.1f}" text-anchor="end" class="tick">{yv}</text>')
    for xv in (0, 10, 20, 30, 40, 50, 60):
        xp = sx(xv)
        out.append(f'<line x1="{xp:.1f}" y1="{MT}" x2="{xp:.1f}" y2="{H-MB}" class="grid"/>')
        out.append(f'<text x="{xp:.1f}" y="{H-MB+15}" text-anchor="middle" class="tick">{xv}s</text>')
    out.append(f'<line x1="{ML}" y1="{MT}" x2="{ML}" y2="{H-MB}" class="axis"/>')
    out.append(f'<line x1="{ML}" y1="{H-MB}" x2="{W-MR}" y2="{H-MB}" class="axis"/>')
    out.append(f'<text x="{ML + PW/2:.1f}" y="{H-6}" text-anchor="middle" class="alabel">训练开始后的实际经过时间（秒）</text>')
    out.append(f'<text x="14" y="{MT + PH/2:.1f}" text-anchor="middle" transform="rotate(-90 14 {MT + PH/2:.1f})" class="alabel">训练损失（Loss）</text>')

    x_npu = sx(44.008)
    out.append(f'<line x1="{x_npu:.1f}" y1="{MT+82}" x2="{x_npu:.1f}" y2="{H-MB}" stroke="#0284c7" stroke-width="1.3" stroke-dasharray="3,3"/>')
    out.append(f'<text x="{x_npu-4:.1f}" y="{MT+96}" text-anchor="end" class="callout" fill="#0284c7">950PR 基线完成 40 步（44.0s）</text>')

    d_base = " ".join(f"{'M' if i == 0 else 'L'}{sx(t):.1f},{sy(l):.1f}" for i, (_, t, l) in enumerate(base_pts))
    out.append(f'<path d="{d_base}" fill="none" stroke="#64748b" stroke-width="2.0" stroke-dasharray="5,3" stroke-linejoin="round"/>')
    _, tb, lb = base_pts[-1]
    out.append(f'<circle cx="{sx(tb):.1f}" cy="{sy(lb):.1f}" r="3.4" fill="#64748b"/>')
    out.append(f'<text x="{sx(tb)-5:.1f}" y="{sy(lb)-8:.1f}" text-anchor="end" class="callout" fill="#64748b">基线末尾 {lb:.3f}（40 步）</text>')

    min_idx = min(range(len(opt_pts)), key=lambda i: opt_pts[i][2])
    keep = sorted(set(list(range(0, 40)) + list(range(40, len(opt_pts), 2)) + [len(opt_pts) - 1, min_idx]))
    draw_opt = [opt_pts[i] for i in keep]
    d_opt = " ".join(f"{'M' if i == 0 else 'L'}{sx(t):.1f},{sy(l):.1f}" for i, (_, t, l) in enumerate(draw_opt))
    out.append(f'<path d="{d_opt}" fill="none" stroke="#059669" stroke-width="2.6" stroke-linejoin="round" stroke-linecap="round"/>')
    _, to, lo = opt_pts[-1]
    out.append(f'<circle cx="{sx(to):.1f}" cy="{sy(lo):.1f}" r="3.6" fill="#059669"/>')
    out.append(f'<text x="{sx(to)-5:.1f}" y="{sy(lo)+14:.1f}" text-anchor="end" class="callout" fill="#059669">优化方案末尾 {lo:.3f}（264 步）</text>')

    lx, ly = ML + 172, MT + 6
    out.append(f'<rect x="{lx}" y="{ly}" width="310" height="62" rx="6" class="legbox"/>')
    out.append(f'<line x1="{lx+10}" y1="{ly+15}" x2="{lx+32}" y2="{ly+15}" stroke="#64748b" stroke-width="2.0" stroke-dasharray="5,3"/>')
    out.append(f'<text x="{lx+38}" y="{ly+18}" class="legtxt">RTX 4500 原始基线（40 步，62.1 秒 → 2.853）</text>')
    out.append(f'<line x1="{lx+10}" y1="{ly+33}" x2="{lx+32}" y2="{ly+33}" stroke="#059669" stroke-width="2.6"/>')
    out.append(f'<text x="{lx+38}" y="{ly+36}" class="legtxt">RTX 4500 最终优化方案（264 步，60.5 秒 → 2.231）</text>')
    out.append(f'<line x1="{lx+10}" y1="{ly+50}" x2="{lx+32}" y2="{ly+50}" stroke="#0284c7" stroke-width="1.5" stroke-dasharray="3,3"/>')
    out.append(f'<text x="{lx+38}" y="{ly+53}" class="legtxt">昇腾 950PR 基线报告锚点（40 步用时 44.0 秒）</text>')
    out.append("</svg>")
    return "\n".join(out)


def build_step_equiv_svg(
    ref_mb4_pts: list[tuple[int, float, float]],
    opt_pts: list[tuple[int, float, float]],
    equiv: dict,
) -> str:
    W, H = 560, 320
    ML, MR, MT = 52, 20, 34
    TOP_H = 164
    GAP = 34
    BOT_Y = MT + TOP_H + GAP
    BOT_H = 52
    PW = W - ML - MR

    def sx_top(step: float) -> float:
        return ML + (step - 1.0) / (264.0 - 1.0) * PW

    def sy_top(y: float) -> float:
        return MT + (11.2 - y) / (11.2 - 2.0) * TOP_H

    def sx_bot(step: float) -> float:
        return ML + (step - 1.0) / (48.0 - 1.0) * PW

    def sy_bot(pct: float) -> float:
        return BOT_Y + (0.20 - pct) / 0.20 * BOT_H

    out = [
        f'<svg class="chart" viewBox="0 0 {W} {H}" role="img" aria-label="相同微批次下第 1 至 264 步损失曲线与前 48 步相对误差分布">',
        "<title>同微批次按步数损失重合度与前 48 步误差检验</title>",
        f'<text x="{ML}" y="20" class="ctitle">图 2：同微批次（MB=4）按步数轨迹重合与误差检验</text>',
    ]
    for yv in (2, 4, 6, 8, 10):
        yp = sy_top(yv)
        out.append(f'<line x1="{ML}" y1="{yp:.1f}" x2="{W-MR}" y2="{yp:.1f}" class="grid"/>')
        out.append(f'<text x="{ML-7}" y="{yp+3.5:.1f}" text-anchor="end" class="tick">{yv}</text>')
    for xv in (1, 48, 100, 150, 200, 264):
        xp = sx_top(xv)
        out.append(f'<line x1="{xp:.1f}" y1="{MT}" x2="{xp:.1f}" y2="{MT+TOP_H}" class="grid"/>')
        out.append(f'<text x="{xp:.1f}" y="{MT+TOP_H+13}" text-anchor="middle" class="tick">{xv}</text>')
    out.append(f'<line x1="{ML}" y1="{MT}" x2="{ML}" y2="{MT+TOP_H}" class="axis"/>')
    out.append(f'<line x1="{ML}" y1="{MT+TOP_H}" x2="{W-MR}" y2="{MT+TOP_H}" class="axis"/>')
    out.append(f'<text x="14" y="{MT+TOP_H/2:.1f}" text-anchor="middle" transform="rotate(-90 14 {MT+TOP_H/2:.1f})" class="alabel">训练损失</text>')

    min_idx = min(range(len(opt_pts)), key=lambda i: opt_pts[i][2])
    keep = sorted(set(list(range(0, 50)) + list(range(50, len(opt_pts), 2)) + [len(opt_pts) - 1, min_idx]))
    d_opt = " ".join(f"{'M' if i == 0 else 'L'}{sx_top(opt_pts[k][0]):.1f},{sy_top(opt_pts[k][2]):.1f}" for i, k in enumerate(keep))
    out.append(f'<path d="{d_opt}" fill="none" stroke="#059669" stroke-width="2.6" stroke-linejoin="round"/>')

    d_ref = " ".join(f"{'M' if i == 0 else 'L'}{sx_top(s):.1f},{sy_top(l):.1f}" for i, (s, _, l) in enumerate(ref_mb4_pts))
    out.append(f'<path d="{d_ref}" fill="none" stroke="#d97706" stroke-width="2.0" stroke-dasharray="3,2.5"/>')

    sr, _, lr = ref_mb4_pts[-1]
    so, _, lo = opt_pts[-1]
    out.append(f'<circle cx="{sx_top(sr):.1f}" cy="{sy_top(lr):.1f}" r="3.2" fill="#d97706"/>')
    out.append(f'<text x="{sx_top(sr)+5:.1f}" y="{sy_top(lr)-7:.1f}" class="callout" fill="#d97706">第 48 步重合（2.762 对比 2.764）</text>')
    out.append(f'<circle cx="{sx_top(so):.1f}" cy="{sy_top(lo):.1f}" r="3.4" fill="#059669"/>')
    out.append(f'<text x="{sx_top(so)-5:.1f}" y="{sy_top(lo)-8:.1f}" text-anchor="end" class="callout" fill="#059669">第 264 步降至 {lo:.3f}</text>')

    lx, ly = ML + 206, MT + 6
    out.append(f'<rect x="{lx}" y="{ly}" width="276" height="44" rx="6" class="legbox"/>')
    out.append(f'<line x1="{lx+10}" y1="{ly+14}" x2="{lx+32}" y2="{ly+14}" stroke="#059669" stroke-width="2.6"/>')
    out.append(f'<text x="{lx+38}" y="{ly+17}" class="legtxt">最终优化方案（第 1 至 264 步）</text>')
    out.append(f'<line x1="{lx+10}" y1="{ly+31}" x2="{lx+32}" y2="{ly+31}" stroke="#d97706" stroke-width="2.0" stroke-dasharray="3,2.5"/>')
    out.append(f'<text x="{lx+38}" y="{ly+34}" class="legtxt">同批次标准参考实现（第 1 至 48 步完全重合）</text>')

    max_rel_pct = equiv["max_rel_diff"] * 100.0
    mean_abs = equiv["mean_abs_diff"]
    out.append(
        f'<text x="{ML}" y="{BOT_Y-6}" class="sublabel">'
        f'前 48 步逐点相对误差百分比（最大 {max_rel_pct:.4f}%，平均绝对误差 {mean_abs:.5f}）</text>'
    )
    for pv in (0.0, 0.10, 0.20):
        yp = sy_bot(pv)
        out.append(f'<line x1="{ML}" y1="{yp:.1f}" x2="{W-MR}" y2="{yp:.1f}" class="grid"/>')
        out.append(f'<text x="{ML-7}" y="{yp+3:.1f}" text-anchor="end" class="tick">{pv:.1f}%</text>')
    for xv in (1, 10, 20, 30, 40, 48):
        xp = sx_bot(xv)
        out.append(f'<text x="{xp:.1f}" y="{BOT_Y+BOT_H+13}" text-anchor="middle" class="tick">{xv}</text>')
    out.append(f'<line x1="{ML}" y1="{BOT_Y}" x2="{ML}" y2="{BOT_Y+BOT_H}" class="axis"/>')
    out.append(f'<line x1="{ML}" y1="{BOT_Y+BOT_H}" x2="{W-MR}" y2="{BOT_Y+BOT_H}" class="axis"/>')
    out.append(f'<text x="{ML+PW/2:.1f}" y="{H-4}" text-anchor="middle" class="alabel">训练步数（第 1 至 48 步同批次逐点核对）</text>')

    rows = equiv["rows"]
    bar_w = max(4.0, PW / len(rows) * 0.65)
    for r in rows:
        rel_pct = abs(r["new"] - r["ref"]) / r["ref"] * 100.0
        bx = sx_bot(r["step"]) - bar_w / 2.0
        by = sy_bot(min(rel_pct, 0.20))
        bh = BOT_Y + BOT_H - by
        out.append(f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bar_w:.1f}" height="{max(bh, 0.8):.1f}" fill="#059669" opacity="0.82"/>')

    out.append("</svg>")
    return "\n".join(out)


def build_step_breakdown_svg(hm: dict) -> str:
    W, H = 560, 326
    ML, MR = 112, 22
    PW = W - ML - MR
    tcu = hm["tcu_summary_mb4"]
    bw = hm["bandwidth_summary_mb4"]
    rem = hm["bottleneck_proof"]["remaining_sw_overhead_mb4"]

    comp_u = tcu["compute_union_ms"]
    tc_core = tcu["tc_core_union_ms"]
    tc_mhc = round(tcu["tc_all_union_ms"] - tc_core, 2)
    elem_cast_copy = round(rem["aten_elem_ms"] + rem["fsdp2_cast_ms"] + rem["mem_copy_ms"], 2)
    opt_tot = round(
        next(x["union_ms"] for x in hm["dka_v2_subsystems"] if x["key"] == "optim_adamw")
        + next(x["union_ms"] for x in hm["dka_v2_subsystems"] if x["key"] == "optim_gradnorm"),
        2,
    )
    other_nontc = round(max(0.1, comp_u - tc_core - tc_mhc - elem_cast_copy - opt_tot), 2)

    out = [
        f'<svg class="chart" viewBox="0 0 {W} {H}" role="img" aria-label="最终优化方案微批次 4 单步关键路径时间线与计算硬件构成拆解">',
        "<title>最终优化方案单步时间线与硬件单元构成（MB=4）</title>",
        '<text x="16" y="20" class="ctitle">图 3：单步关键路径与计算硬件构成拆解（MB=4，剖析实测）</text>',
        '<text x="16" y="38" class="sublabel">上部：单步关键路径（毫秒），展示计算流与 8 卡通信流的并发重叠</text>',
    ]

    max_ms = 140.0

    def sx(ms: float) -> float:
        return ML + (ms / max_ms) * PW

    for xv in (0, 20, 40, 60, 80, 100, 120, 140):
        xp = sx(xv)
        out.append(f'<line x1="{xp:.1f}" y1="46" x2="{xp:.1f}" y2="156" class="grid"/>')
        out.append(f'<text x="{xp:.1f}" y="170" text-anchor="middle" class="tick">{xv}ms</text>')

    # Row 1: Compute stream timeline (LF=1)
    y1, bh = 54, 22
    out.append(f'<text x="{ML-6}" y="{y1+14}" text-anchor="end" class="tick">计算流（每步日志）</text>')
    # u64 blocking wait 0..16.9
    out.append(f'<rect x="{sx(0.5):.1f}" y="{y1}" width="{sx(16.9)-sx(0.5):.1f}" height="{bh}" rx="3" fill="#f59e0b" opacity="0.88"/>')
    out.append(f'<text x="{sx(8.7):.1f}" y="{y1+14}" text-anchor="middle" font-size="9" font-weight="700" fill="#fff">同步 16.4</text>')
    # forward 16.9..48.3
    out.append(f'<rect x="{sx(16.9):.1f}" y="{y1}" width="{sx(48.3)-sx(16.9):.1f}" height="{bh}" rx="3" fill="#059669" opacity="0.9"/>')
    out.append(f'<text x="{sx(32.6):.1f}" y="{y1+14}" text-anchor="middle" font-size="9" font-weight="700" fill="#fff">前向 30.0ms</text>')
    # backward 50.6..126.6 (active compute 52.8ms interspersed inside 76ms window)
    out.append(f'<rect x="{sx(50.6):.1f}" y="{y1}" width="{sx(103.4)-sx(50.6):.1f}" height="{bh}" rx="3" fill="#0ea5e9" opacity="0.9"/>')
    out.append(f'<text x="{sx(77.0):.1f}" y="{y1+14}" text-anchor="middle" font-size="9" font-weight="700" fill="#fff">反向计算 52.8ms</text>')
    # exposed wait until 126.6
    out.append(f'<rect x="{sx(103.4):.1f}" y="{y1}" width="{sx(126.6)-sx(103.4):.1f}" height="{bh}" rx="3" fill="#cbd5e1" opacity="0.7"/>')
    out.append(f'<text x="{sx(115.0):.1f}" y="{y1+14}" text-anchor="middle" font-size="8.5" fill="#334155">等通信</text>')
    # optimizer 126.6..132.8
    out.append(f'<rect x="{sx(126.6):.1f}" y="{y1}" width="{sx(132.8)-sx(126.6):.1f}" height="{bh}" rx="3" fill="#6366f1" opacity="0.9"/>')
    out.append(f'<text x="{sx(132.8)+3:.1f}" y="{y1+14}" font-size="8.5" font-weight="700" fill="#6366f1">优化器</text>')

    # Row 2: NCCL communication stream
    y2 = 86
    out.append(f'<text x="{ML-6}" y="{y2+14}" text-anchor="end" class="tick">8 卡 NCCL 通信流</text>')
    out.append(f'<rect x="{sx(0.5):.1f}" y="{y2}" width="{sx(16.9)-sx(0.5):.1f}" height="{bh}" rx="3" fill="#f59e0b" opacity="0.88"/>')
    out.append(f'<rect x="{sx(50.7):.1f}" y="{y2}" width="{sx(126.6)-sx(50.7):.1f}" height="{bh}" rx="3" fill="#dc2626" opacity="0.88"/>')
    out.append(f'<text x="{sx(88.6):.1f}" y="{y2+14}" text-anchor="middle" font-size="9.5" font-weight="700" fill="#fff">42 桶梯度归约 {bw["nccl_train_bf16_ms"]:.1f}ms（物理下界 69.0ms）</text>')

    # Row 3: Low-freq log (LF=10) steady step 113.3ms vs 108.0ms floor
    y3 = 118
    out.append(f'<text x="{ML-6}" y="{y3+14}" text-anchor="end" class="tick">低频日志（113.3ms）</text>')
    out.append(f'<rect x="{sx(0):.1f}" y="{y3}" width="{sx(33.7)-sx(0):.1f}" height="{bh}" rx="3" fill="#059669" opacity="0.85"/>')
    out.append(f'<text x="{sx(16.8):.1f}" y="{y3+14}" text-anchor="middle" font-size="9" font-weight="700" fill="#fff">前向 33.7</text>')
    out.append(f'<rect x="{sx(33.7):.1f}" y="{y3}" width="{sx(108.0)-sx(33.7):.1f}" height="{bh}" rx="3" fill="#dc2626" opacity="0.78"/>')
    out.append(f'<text x="{sx(70.8):.1f}" y="{y3+14}" text-anchor="middle" font-size="9" font-weight="700" fill="#fff">通信覆盖反向（69.0ms 下界 + 优化器 5.3）</text>')
    out.append(f'<rect x="{sx(108.0):.1f}" y="{y3}" width="{sx(113.3)-sx(108.0):.1f}" height="{bh}" rx="2" fill="#94a3b8"/>')
    out.append(f'<line x1="{sx(108.0):.1f}" y1="{y3-4}" x2="{sx(108.0):.1f}" y2="{y3+bh+4}" stroke="#1e293b" stroke-width="1.3" stroke-dasharray="3,2"/>')
    out.append(f'<text x="{sx(114.5):.1f}" y="{y3+14}" class="callout" fill="#0f766e">达下界 95.3%</text>')

    # Lower half: Breakdown of the 86.91 ms pure compute union
    out.append(f'<text x="16" y="196" class="sublabel">下部：纯计算并集（{comp_u:.2f} 毫秒）内部硬件单元构成，非矩阵核占 {tcu["nontc_compute_exclusive_pct"]:.1f}%</text>')
    segs = [
        ("核心 TC（GEMM+Attn+Idx）", tc_core, "#059669"),
        ("带宽受限 TF32 TC（mHC）", tc_mhc, "#14b8a6"),
        ("ATen 逐元素、转换与拷贝", elem_cast_copy, "#f59e0b"),
        ("mHC Post、Norm、CE 与辅助", other_nontc, "#f97316"),
        ("AdamW 与梯度裁剪", opt_tot, "#6366f1"),
    ]
    bx0, by0, bw_tot, bh2 = 16.0, 208.0, W - 32.0, 30.0
    cur_x = bx0
    for lbl, val, col in segs:
        sw = (val / comp_u) * bw_tot
        pct = val / comp_u * 100.0
        out.append(f'<rect x="{cur_x:.1f}" y="{by0:.1f}" width="{sw:.1f}" height="{bh2:.1f}" fill="{col}" stroke="#fff" stroke-width="1"/>')
        if sw >= 42:
            out.append(f'<text x="{cur_x + sw/2:.1f}" y="{by0 + 19:.1f}" text-anchor="middle" font-size="9.5" font-weight="700" fill="#fff">{pct:.1f}%</text>')
        cur_x += sw

    # Legend for lower stacked bar (2 columns x 3 rows)
    for i, (lbl, val, col) in enumerate(segs):
        col_i = i % 2
        row_i = i // 2
        lx = 18 + col_i * 270
        ly = 256 + row_i * 21
        pct = val / comp_u * 100.0
        out.append(f'<rect x="{lx}" y="{ly-9}" width="11" height="11" rx="2" fill="{col}"/>')
        out.append(f'<text x="{lx+16}" y="{ly}" class="legtxt">{lbl}：{val:.2f} ms（{pct:.1f}%）</text>')

    out.append("</svg>")
    return "\n".join(out)


def build_roofline_svg(hm: dict) -> str:
    W, H = 560, 326
    ML, MR, MT, MB = 56, 20, 34, 44
    PW, PH = W - ML - MR, H - MT - MB

    rtx = hm["hardware_baselines"]["rtx4500"]
    tf_sust = rtx["bf16_sustained_tflops"]
    tf_boost = rtx["bf16_theoretical_2790mhz_tflops"]
    bw_copy = rtx["gddr7_copy_gbs"] / 1e3  # TB/s
    bw_read = rtx["gddr7_readonly_gbs"] / 1e3
    ridge = rtx["ridge_sust_flop_per_byte"]

    x_lo, x_hi = math.log10(10.0), math.log10(4000.0)
    y_lo, y_hi = math.log10(5.0), math.log10(320.0)

    def sx(ai: float) -> float:
        return ML + (math.log10(ai) - x_lo) / (x_hi - x_lo) * PW

    def sy(tf: float) -> float:
        return MT + (y_hi - math.log10(tf)) / (y_hi - y_lo) * PH

    out = [
        f'<svg class="chart" viewBox="0 0 {W} {H}" role="img" aria-label="RTX PRO 4500 SM120 屋顶线模型与各模块算术强度及实测算力定位">',
        "<title>RTX PRO 4500 SM120 屋顶线模型与各算子模块定位</title>",
        f'<text x="{ML}" y="20" class="ctitle">图 4：RTX PRO 4500 屋顶线模型与各模块实测定位（对数坐标）</text>',
    ]

    # Shaded regions: base40 narrow layer GEMMs vs full 552B GEMMs
    out.append(f'<rect x="{sx(10):.1f}" y="{MT}" width="{sx(170.7)-sx(10):.1f}" height="{PH}" fill="#f59e0b" opacity="0.11"/>')
    out.append(f'<rect x="{sx(853.3):.1f}" y="{MT}" width="{sx(2425.3)-sx(853.3):.1f}" height="{PH}" fill="#10b981" opacity="0.12"/>')
    out.append(f'<text x="{(sx(10)+sx(170.7))/2:.1f}" y="{H-MB-8}" text-anchor="middle" font-size="9.5" font-weight="700" fill="#d97706">base40 层内窄矩阵（≤171，带宽受限）</text>')
    out.append(f'<text x="{(sx(853.3)+sx(2425.3))/2:.1f}" y="{H-MB-8}" text-anchor="middle" font-size="9.5" font-weight="700" fill="#059669">552B 完整模型（853–2425）</text>')

    # Grid lines
    for yv in (5, 10, 20, 50, 100, 200):
        yp = sy(yv)
        out.append(f'<line x1="{ML}" y1="{yp:.1f}" x2="{W-MR}" y2="{yp:.1f}" class="grid"/>')
        out.append(f'<text x="{ML-7}" y="{yp+3.5:.1f}" text-anchor="end" class="tick">{yv}</text>')
    for xv in (10, 20, 50, 100, 200, 500, 1000, 2000):
        xp = sx(xv)
        out.append(f'<line x1="{xp:.1f}" y1="{MT}" x2="{xp:.1f}" y2="{H-MB}" class="grid"/>')
        out.append(f'<text x="{xp:.1f}" y="{H-MB+14}" text-anchor="middle" class="tick">{xv}</text>')
    out.append(f'<line x1="{ML}" y1="{MT}" x2="{ML}" y2="{H-MB}" class="axis"/>')
    out.append(f'<line x1="{ML}" y1="{H-MB}" x2="{W-MR}" y2="{H-MB}" class="axis"/>')
    out.append(f'<text x="{ML+PW/2:.1f}" y="{H-6}" text-anchor="middle" class="alabel">算术强度（FLOP / Byte，对数坐标）</text>')
    out.append(f'<text x="15" y="{MT+PH/2:.1f}" text-anchor="middle" transform="rotate(-90 15 {MT+PH/2:.1f})" class="alabel">有效矩阵算力（TFLOPS）</text>')

    # Theoretical boost roofline (dashed blue)
    r_boost = tf_boost / bw_read
    out.append(
        f'<polyline points="{sx(10):.1f},{sy(10*bw_read):.1f} {sx(r_boost):.1f},{sy(tf_boost):.1f} {sx(4000):.1f},{sy(tf_boost):.1f}" '
        f'fill="none" stroke="#0284c7" stroke-width="1.6" stroke-dasharray="5,3"/>'
    )
    out.append(f'<text x="{sx(3700):.1f}" y="{sy(tf_boost)-5:.1f}" text-anchor="end" font-size="9.5" font-weight="700" fill="#0284c7">理论加速峰值 {tf_boost:.0f} TF</text>')

    # Sustained cuBLAS + GDDR7 copy roofline (solid emerald)
    out.append(
        f'<polyline points="{sx(10):.1f},{sy(10*bw_copy):.1f} {sx(ridge):.1f},{sy(tf_sust):.1f} {sx(4000):.1f},{sy(tf_sust):.1f}" '
        f'fill="none" stroke="#059669" stroke-width="2.4"/>'
    )
    out.append(f'<text x="{sx(3700):.1f}" y="{sy(tf_sust)-5:.1f}" text-anchor="end" font-size="9.5" font-weight="700" fill="#059669">实测持续峰值 {tf_sust:.1f} TF</text>')

    # Ridge point vertical marker
    out.append(f'<line x1="{sx(ridge):.1f}" y1="{sy(tf_sust):.1f}" x2="{sx(ridge):.1f}" y2="{H-MB}" stroke="#0f766e" stroke-width="1.2" stroke-dasharray="3,3"/>')
    out.append(f'<text x="{sx(ridge)+4:.1f}" y="{sy(14):.1f}" font-size="9.5" font-weight="700" fill="#0f766e">拐点 {ridge:.1f}</text>')

    # Plot verified measured module dots from hw_metrics_analysis.json
    mods = {m["key"]: m for m in hm["tcu_summary_mb4"]["modules"]}
    pts = [
        ("mhc_hcpre", "mHC HcPre (19.9 TF)", "#0d9488", 6, -7, "start"),
        ("sparse_attn", "稀疏注意力 (30.7 TF)", "#d97706", -6, 13, "end"),
        ("dense_layers", "40 层稠密投影 (60.9 TF)", "#2563eb", -6, -8, "end"),
        ("moe_fullstep", "MoE 8 卡训练 (76.4 TF)", "#7c3aed", 7, 11, "start"),
        ("moe_standalone", "MoE 单卡冷 L2 (91.5 TF)", "#6d28d9", -7, -8, "end"),
        ("lm_head", "LM Head (126.5 TF, 87.9%)", "#dc2626", 8, 4, "start"),
    ]
    for key, lbl, col, dx, dy, anchor in pts:
        m = mods[key]
        px, py = sx(m["ai_flop_per_byte"]), sy(m["eff_tflops"])
        out.append(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="4.2" fill="{col}" stroke="#fff" stroke-width="1.2"/>')
        out.append(f'<text x="{px+dx:.1f}" y="{py+dy:.1f}" text-anchor="{anchor}" class="callout" fill="{col}">{lbl}</text>')

    out.append("</svg>")
    return "\n".join(out)


def lint_prose(main_body: str) -> None:
    plain = re.sub(r"<code>.*?</code>", " ", main_body, flags=re.S)
    plain = re.sub(r"<svg\b.*?</svg>", " ", plain, flags=re.S)
    plain = re.sub(r"<[^>]+>", " ", plain)
    for term in FORBIDDEN_TERMS:
        if term in main_body:
            raise ValueError(f"Forbidden term found in generated body: {term!r}")
    for pat in FORBIDDEN_PATTERNS:
        m = pat.search(plain)
        if m:
            raise ValueError(f"Forbidden syntax pattern {pat.pattern!r} matched: {m.group(0)!r}")
    depth = 0
    for ch in plain:
        if ch == "（":
            depth += 1
            if depth > 1:
                raise ValueError("Nested fullwidth parentheses '（...（...' found in generated prose")
        elif ch == "）":
            depth = max(0, depth - 1)


def render_page(repo: Path, existing_html: Path) -> str:
    base_sum = load_json(repo, "results/optimization_v41f_100m_fair/summary_base_ref_mb1.json")
    opt_1m_sum = load_json(repo, "results/optimization_v41f_kernel_fusion_v2/summary_dka_v2_1min_mb4.json")
    opt_lf10_sum = load_json(repo, "results/optimization_v41f_kernel_fusion_v2/summary_dka_v2_log10_mb4.json")
    opt_mb8_sum = load_json(repo, "results/optimization_v41f_kernel_fusion_v2/summary_dka_v2_mb8_log10.json")
    opt_mb12_sum = load_json(repo, "results/optimization_v41f_kernel_fusion_v2/summary_dka_v2_mb12_log10.json")
    equiv = load_json(repo, "results/optimization_v41f_kernel_fusion_v2/dka_v2_equiv_48.json")
    hw = load_json(repo, "results/optimization_v41f_kernel_fusion_v2/hardware_sol_rtx4500.json")
    hm = load_json(repo, "results/optimization_v41f_kernel_fusion_v2/hw_metrics_analysis.json")

    base_pts = load_series(
        repo,
        "results/optimization_v41f_100m_fair/metrics_base_ref_mb1.csv",
        "results/optimization_v41f_100m_fair/summary_base_ref_mb1.json",
    )
    ref_mb4_pts = load_series(
        repo,
        "results/optimization_v41f_100m_fair/metrics_opt_compile_mb4.csv",
        "results/optimization_v41f_100m_fair/summary_opt_compile_mb4.json",
    )
    opt_pts = load_series(
        repo,
        "results/optimization_v41f_kernel_fusion_v2/metrics_dka_v2_1min_mb4.csv",
        "results/optimization_v41f_kernel_fusion_v2/summary_dka_v2_1min_mb4.json",
    )

    rb = base_sum["run"]
    r1 = opt_1m_sum["run"]
    rl = opt_lf10_sum["run"]
    r8 = opt_mb8_sum["run"]
    r12 = opt_mb12_sum["run"]
    model_meta = opt_1m_sum["model"]
    peaks = hw["measured_peaks"]
    floor_info = hw["base40_mb4_physical_floor_ms"]

    rtx = hm["hardware_baselines"]["rtx4500"]
    asc = hm["hardware_baselines"]["ascend_950pr"]
    fa = hm["flops_accounting"]
    tcu = hm["tcu_summary_mb4"]
    bw = hm["bandwidth_summary_mb4"]
    bp = hm["bottleneck_proof"]
    sat = bp["mb8_to_mb12_saturation"]
    cntn = bp["nccl_contention_on_moe_dw"]
    rem = bp["remaining_sw_overhead_mb4"]
    mfu_by_key = {row["key"]: row for row in hm["mfu_table"]}
    w6, w8 = hm["wide_model_refs"]
    ev_v8 = hm["trace_stage_evolution"]["v8_compile_mb4"]
    ev_v10 = hm["trace_stage_evolution"]["v10_dka_v2_mb4"]

    step_speedup = rb["steady_step_ms_median"] / r1["steady_step_ms_median"]
    tps_speedup_1m = r1["steady_tps_per_rank_median"] / rb["steady_tps_per_rank_median"]
    tps_speedup_mb12 = r12["steady_tps_per_rank_median"] / rb["steady_tps_per_rank_median"]
    max_rel_pct = equiv["max_rel_diff"] * 100.0

    svg_1 = build_wallclock_svg(base_pts, opt_pts)
    svg_2 = build_step_equiv_svg(ref_mb4_pts, opt_pts, equiv)
    svg_3 = build_step_breakdown_svg(hm)
    svg_4 = build_roofline_svg(hm)

    # Build MFU rows HTML
    mfu_rows_html = []
    for row in hm["mfu_table"]:
        bold = row["key"] in ("dka_1m_mb4", "dka_mb12")
        td = (lambda s: f"<td><strong>{s}</strong></td>") if bold else (lambda s: f"<td>{s}</td>")
        mfu_rows_html.append(
            "<tr>"
            + td(row["label"])
            + td(f"{row['step_ms']:,.2f} 毫秒")
            + td(f"{row['tflops_6n']:.2f} TF（含注意力 {row['tflops_tt']:.2f} TF）")
            + td(f"{row['mfu_6n_sust_pct']:.2f}%（含注意力 {row['mfu_tt_sust_pct']:.2f}%）")
            + td(f"{row['mfu_6n_nom_pct']:.2f}% 与 {row['mfu_6n_boost_pct']:.2f}%")
            + td(f"{row['mfu_tt_a100_log_pct']:.2f}%（按 312 TF 回退）")
            + "</tr>"
        )
    for wref in hm["wide_model_refs"]:
        mfu_rows_html.append(
            f"<tr><td>{wref['label']}</td><td>{wref['step_ms']:.2f} 毫秒</td>"
            f"<td>{wref['tflops_6n']:.2f} TF</td>"
            f"<td>{wref['mfu_6n_sust_pct']:.2f}%</td>"
            f"<td>{wref['mfu_6n_nom_pct']:.2f}% 与 {wref['mfu_6n_boost_pct']:.2f}%</td>"
            f"<td>未融合与无静态图，矩阵强度 {wref['gemm_ai_max']:.1f}</td></tr>"
        )
    mfu_rows_html.append(
        f"<tr><td>昇腾 950PR 未融合基线（同 40 层 MB=1）</td><td>755.50 毫秒</td>"
        f"<td>{asc['baseline_tflops']:.3f} TF</td>"
        f"<td>{asc['baseline_mfu_measured_pct']:.2f}%（以实测 374 TF）</td>"
        f"<td>{asc['baseline_mfu_spec_pct']:.2f}%（以公开规格 425 TF）</td>"
        f"<td>尚待移植算子融合与静态图</td></tr>"
    )

    # Build TCU per-module rows HTML
    tcu_rows_html = []
    for m in tcu["modules"]:
        tcu_rows_html.append(
            f"<tr><td><strong>{m['label']}</strong></td>"
            f"<td>{m['calls']:,} 次，{m['time_ms']:.2f} 毫秒</td>"
            f"<td>{m['gflop']:.1f} GFLOP</td>"
            f"<td><strong>{m['eff_tflops']:.1f} TFLOPS</strong></td>"
            f"<td><strong>{m['tcu_sust_pct']:.1f}%</strong>（理论 {m['tcu_nom_pct']:.1f}% 与 {m['tcu_boost_pct']:.1f}%）</td>"
            f"<td>{m['ai_flop_per_byte']:.1f}（屋顶线占比 {m['roofline_attainment_pct']:.1f}%）</td>"
            f"<td>{m['note']}</td></tr>"
        )

    # Build full 20-subsystem collapsible rows HTML
    sub_rows_html = []
    for s in hm["dka_v2_subsystems"]:
        tag = "是（矩阵单元）" if s["is_tc"] else "否"
        sub_rows_html.append(
            f"<tr><td>{s['label']}</td><td>{tag}</td><td>{s['calls']:,}</td>"
            f"<td>{s['sum_ms']:.2f} 毫秒</td><td>{s['union_ms']:.2f} 毫秒</td>"
            f"<td>{s['pct_compute']:.1f}%</td><td>{s['pct_step_lf1']:.1f}%</td></tr>"
        )

    tz_cn = datetime.timezone(datetime.timedelta(hours=8))
    now_str = datetime.datetime.now(tz_cn).strftime("%Y-%m-%d %H:%M:%S +08:00")
    head_sha = subprocess.check_output(
        ["git", "-C", str(repo), "rev-parse", "--short", "HEAD"], text=True
    ).strip()

    cur = existing_html.read_text(encoding="utf-8")
    top_block = cur[cur.index("<!-- PAGE_VERSION_TOP:BEGIN -->"):cur.index("<!-- PAGE_VERSION_TOP:END -->") + len("<!-- PAGE_VERSION_TOP:END -->")]
    foot_block = cur[cur.index("<!-- PAGE_VERSION_FOOT:BEGIN -->"):cur.index("<!-- PAGE_VERSION_FOOT:END -->") + len("<!-- PAGE_VERSION_FOOT:END -->")]
    log_block = cur[cur.index("<!-- PAGE_VERSION_LOG:BEGIN -->"):cur.index("<!-- PAGE_VERSION_LOG:END -->") + len("<!-- PAGE_VERSION_LOG:END -->")]
    lp_block = cur[cur.index("<!-- LOCALPATH:BEGIN -->"):cur.index("<!-- LOCALPATH:END -->") + len("<!-- LOCALPATH:END -->")]
    pv_start = cur.index('<style id="page-version-css">')
    pv_css = cur[pv_start:cur.index("</style>", pv_start) + len("</style>")]

    main_sections = f"""<section class="panel" id="summary">
<h2>核心结论 <span class="pill">commit {head_sha}</span></h2>
<p>本项测试在单节点 8 张 NVIDIA RTX PRO 4500 Blackwell 工作站显卡上，固定运行裁剪至约 1 亿参数的 <code>DeepSeek-V4.1-Flash</code> 模型。该模型配置名为 <code>base40_v32k</code>，完整保留官方 40 层键值压缩与分层索引结构，总参数量为 {model_meta['total_parameters']:,}，每令牌激活参数量为 {model_meta['active_parameters']:,}，词表大小为 32,768，序列长度为 2,048。在数据集、分词器、<code>AdamW</code> 优化器、恒定学习率以及随机种子完全相同的条件下，相比原始基线额外引入五项底层优化技术后，单步稳态中位耗时从 <strong>{rb['steady_step_ms_median']:,.2f} 毫秒</strong>缩短至 <strong>{r1['steady_step_ms_median']:.2f} 毫秒</strong>，提速 <strong>{step_speedup:.2f} 倍</strong>；在相同的 1 分钟训练时间内，完成步数从 <strong>{rb['steps']} 步</strong>提升至 <strong>{r1['steps']} 步</strong>，末尾训练损失从 <strong>{rb['last_loss']:.5f}</strong> 降至 <strong>{r1['last_loss']:.5f}</strong>（最低达到 <strong>{r1['min_loss']:.5f}</strong>），单卡显存峰值从 <strong>{rb['memory_max_gib']:.2f} GiB</strong> 降至 <strong>{r1['memory_max_gib']:.2f} GiB</strong>。端到端性能审计表明，最终优化方案以实测持续矩阵峰值（144.03 TFLOPS）为基准的 MFU 达到 <strong>{mfu_by_key['dka_1m_mb4']['mfu_6n_sust_pct']:.2f}%（微批次 4 每步日志）</strong>至 <strong>{mfu_by_key['dka_mb12']['mfu_6n_sust_pct']:.2f}%（微批次 12 吞吐上限）</strong>，含注意力算力统计为 <strong>{mfu_by_key['dka_1m_mb4']['mfu_tt_sust_pct']:.2f}% 至 {mfu_by_key['dka_mb12']['mfu_tt_sust_pct']:.2f}%</strong>；微批次 4 受限于禁用点对点直连后的 8 卡共享内存通信墙（实测通信带宽仅 {bw['nccl_train_busbw_gbs']:.2f} GB/s），微批次 8 至 12 掩盖通信后则锁死在窄矩阵屋顶线显存带宽上限与非矩阵零碎访存开销上。</p>
<div class="table-wrap">
<table>
<thead><tr><th>运行配置（8 张 RTX PRO 4500 单节点）</th><th>微批次与日志间隔</th><th>步数与训练时长</th><th>稳态单步中位耗时</th><th>单卡吞吐量（全局 tokens/s）</th><th>单卡有效算力（MFU @144TF）</th><th>峰值显存</th><th>起止训练损失（最低值）</th></tr></thead>
<tbody>
<tr><td>原始基线（未融合逐算子执行）</td><td>微批次 1，每步记录</td><td>{rb['steps']} 步，{rb['training_window_s']:.3f} 秒</td><td>{rb['steady_step_ms_median']:,.2f} 毫秒</td><td>{rb['steady_tps_per_rank_median']:,.1f}（{rb['steady_global_tps_median']:,.0f}）</td><td>{rb['steady_tflops_per_rank_median']:.3f} TF（{mfu_by_key['base_mb1']['mfu_6n_sust_pct']:.2f}%）</td><td>{rb['memory_max_gib']:.2f} GiB</td><td>{rb['first_loss']:.5f} → {rb['last_loss']:.5f}（{rb['min_loss']:.5f}）</td></tr>
<tr><td><strong>最终优化方案（1 分钟公平对比）</strong></td><td><strong>微批次 4，每步记录</strong></td><td><strong>{r1['steps']} 步，{r1['training_window_s']:.3f} 秒</strong></td><td><strong>{r1['steady_step_ms_median']:.2f} 毫秒</strong></td><td><strong>{r1['steady_tps_per_rank_median']:,.1f}（{r1['steady_global_tps_median']:,.0f}，×{tps_speedup_1m:.1f}）</strong></td><td><strong>{r1['steady_tflops_per_rank_median']:.2f} TF（{mfu_by_key['dka_1m_mb4']['mfu_6n_sust_pct']:.2f}%）</strong></td><td><strong>{r1['memory_max_gib']:.2f} GiB</strong></td><td><strong>{r1['first_loss']:.5f} → {r1['last_loss']:.5f}（{r1['min_loss']:.5f}）</strong></td></tr>
<tr><td>最终优化方案（降低日志同步稳态）</td><td>微批次 4，每 10 步记录</td><td>{rl['steps']} 步，{rl['training_window_s']:.3f} 秒</td><td><strong>{rl['steady_step_ms_median']:.2f} 毫秒</strong></td><td><strong>{rl['steady_tps_per_rank_median']:,.1f}（{rl['steady_global_tps_median']:,.0f}）</strong></td><td>{rl['steady_tflops_per_rank_median']:.2f} TF（{mfu_by_key['dka_lf10_mb4']['mfu_6n_sust_pct']:.2f}%）</td><td>{rl['memory_max_gib']:.2f} GiB</td><td>{rl['first_loss']:.5f} → {rl['last_loss']:.5f}</td></tr>
<tr><td>最终优化方案（通信完全掩盖）</td><td>微批次 8，每 10 步记录</td><td>{r8['steps']} 步，{r8['training_window_s']:.3f} 秒</td><td>{r8['steady_step_ms_median']:.2f} 毫秒</td><td>{r8['steady_tps_per_rank_median']:,.1f}（{r8['steady_global_tps_median']:,.0f}）</td><td>{r8['steady_tflops_per_rank_median']:.2f} TF（{mfu_by_key['dka_mb8']['mfu_6n_sust_pct']:.2f}%）</td><td>{r8['memory_max_gib']:.2f} GiB</td><td>{r8['first_loss']:.5f} → {r8['last_loss']:.5f}</td></tr>
<tr><td>最终优化方案（大微批次吞吐上限）</td><td>微批次 12，每 10 步记录</td><td>{r12['steps']} 步，{r12['training_window_s']:.3f} 秒</td><td>{r12['steady_step_ms_median']:.2f} 毫秒</td><td><strong>{r12['steady_tps_per_rank_median']:,.1f}（{r12['steady_global_tps_median']:,.0f}，×{tps_speedup_mb12:.1f}）</strong></td><td><strong>{r12['steady_tflops_per_rank_median']:.2f} TF（{mfu_by_key['dka_mb12']['mfu_6n_sust_pct']:.2f}%）</strong></td><td>{r12['memory_max_gib']:.2f} GiB</td><td>{r12['first_loss']:.5f} → {r12['last_loss']:.5f}</td></tr>
</tbody>
</table>
</div>
</section>

<section class="panel" id="loss-curves">
<h2>训练损失下降曲线与数值一致性检验</h2>
<p>以下两张图表由仓库归档的逐步实测指标自动绘制。图 1 以训练启动后的实际秒数为横轴，展示单步执行加速后，模型在相同 1 分钟时间内完成了 6.6 倍的参数更新步数，从而使训练损失显著降低，同时标出了 8 张昇腾 950PR 基线完成 40 步的时间锚点（44.01 秒）。图 2 以训练步数为横轴，将最终优化方案与相同微批次（微批次为 4）下的标准参考实现逐点比对，前 {equiv['steps']} 步曲线完全重合，最大相对误差仅为 <strong>{max_rel_pct:.4f}%</strong>，平均绝对误差仅为 <strong>{equiv['mean_abs_diff']:.5f}</strong>，证明全部底层算子优化均未改变数学收敛轨迹。</p>
<div class="chart-grid">
<div class="chart-card">
{svg_1}
</div>
<div class="chart-card">
{svg_2}
</div>
</div>
<p class="note">原始数据文件：<code>results/optimization_v41f_100m_fair/metrics_base_ref_mb1.csv</code>、<code>metrics_opt_compile_mb4.csv</code>，以及 <code>results/optimization_v41f_kernel_fusion_v2/metrics_dka_v2_1min_mb4.csv</code> 与 <code>dka_v2_equiv_48.json</code>。</p>
</section>

<section class="panel" id="compare-8gpu">
<h2>8 张 RTX PRO 4500 与 8 张昇腾 950PR 对比</h2>
<p>下表并列列出两套单节点 8 卡系统的硬件规格、独立微基准实测峰值、屋顶线算术强度拐点、相同模型条件下的基线表现，以及 RTX PRO 4500 采用全部优化技术后的实测结果。昇腾 950PR 的数据来自 8 卡 9579 基线测试报告（<code>CANN 9.3.0</code>，<code>torchtitan-npu</code> 提交 <code>d002c008</code>）和站内 <a href="https://docs.ai4everyone.top/projects/infra/files/docs/external/domains/ascend-950pr-dsv41f.html">昇腾 950PR 推理部署页</a> 的单卡微基准。</p>
<div class="table-wrap">
<table>
<thead><tr><th>对比维度</th><th>8 张 RTX PRO 4500 Blackwell（h3c 节点实测）</th><th>8 张昇腾 950PR 9579（现有基线报告）</th></tr></thead>
<tbody>
<tr><td>计算核心与显存容量</td><td><code>SM120</code> 工作站架构，每卡 {hw['sm_count']} 个 SM、{hw['l2_cache_mib']} MiB 二级缓存、32 GB GDDR7 ECC（整机 256 GB）；无消费级显卡的单精度累加吞吐减半限制</td><td>每卡 28 个计算核、128 GiB HBM（整机 1,024 GiB）；公开规格半精度算力 425 TFLOPS、FP8 算力 804 TFLOPS</td></tr>
<tr><td>独立微基准实测峰值与拐点</td><td>GDDR7 纯读带宽 <strong>{peaks['gddr7_readonly_bw_gbs_256mb']:.1f} GB/s</strong>、读写拷贝带宽 <strong>{peaks['gddr7_copy_1to1_bw_gbs_256mb']:.1f} GB/s</strong>；8192³ 半精度矩阵乘持续算力 <strong>{peaks['bf16_gemm_8192_cublas_sustained_tflops']:.2f} TFLOPS</strong>（标称理论 {rtx['bf16_theoretical_2407mhz_tflops']:.2f}、加速理论 {rtx['bf16_theoretical_2790mhz_tflops']:.2f} TFLOPS）；屋顶线拐点 <strong>{rtx['ridge_sust_flop_per_byte']:.1f} FLOP/Byte</strong>（理论拐点 {rtx['ridge_nom_flop_per_byte']:.1f} 至 {rtx['ridge_boost_flop_per_byte']:.1f}）</td><td>7 卡开发机实测 HBM 拷贝带宽 <strong>1,292 GB/s</strong>；半精度矩阵乘峰值 <strong>374 TFLOPS</strong>（屋顶线拐点 <strong>{asc['ridge_bf16_flop_per_byte']:.1f} FLOP/Byte</strong>）；FP8 矩阵乘峰值 <strong>741 TFLOPS</strong>（拐点 <strong>{asc['ridge_fp8_flop_per_byte']:.1f} FLOP/Byte</strong>）</td></tr>
<tr><td>卡间互联与多卡通信</td><td>PCIe 5.0 拓扑，单 NUMA 节点，无 NVLink；容器环境需设置 <code>NCCL_P2P_DISABLE=1</code>，8 卡 200 MB 梯度归约实测物理下界为 <strong>{peaks['nccl_8gpu_shm_200mb_allreduce_ms']['42_buckets_4p8mb']:.2f} 毫秒</strong>（总线带宽 {peaks['nccl_8gpu_shm_200mb_allreduce_ms']['peak_busbw_gbs']:.2f} GB/s）</td><td>7 卡开发机为 PCIe 互联（64 MB 集合通信峰值 21.0 GB/s）；8 卡目标机配备 <code>UB</code> 高速互联，训练通信速度待实测</td></tr>
<tr><td>运行功耗与单卡参考价</td><td>额定功耗上限 {hw['tdp_w']} W，优化后训练实测功耗为 <strong>32 至 101 W</strong>（未触发功耗降频）；市场零售参考价约 3.3 万元（未经官方核实）</td><td>额定功耗上限不超过 600 W，基线训练平均功耗约 <strong>318 W</strong>；官方未公布单价，市场传闻约 7 万元（未经核实）</td></tr>
<tr><td>未融合基线表现（40 层微批次 1）</td><td>40 步用时 60.811 秒，稳态单步 <strong>1,174.7 毫秒</strong>，单卡吞吐量 <strong>1,745 tokens/s</strong>，显存 9.93 GiB，单卡有效算力 0.508 TFLOPs（MFU 0.35% @144TF）</td><td>40 步用时 44.008 秒，稳态单步 <strong>755.5 毫秒</strong>（快约 1.55 倍），单卡吞吐量 <strong>2,711 tokens/s</strong>，显存 10.14 GiB，单卡有效算力 0.796 TFLOPs（MFU 0.21% @374TF）</td></tr>
<tr><td>优化后表现（同一 40 层模型）</td><td><strong>微批次 4 每步日志：{r1['steady_step_ms_median']:.2f} 毫秒，单卡 {r1['steady_tps_per_rank_median']:,.0f} tokens/s，MFU {mfu_by_key['dka_1m_mb4']['mfu_6n_sust_pct']:.2f}%（@144TF），损失降至 {r1['last_loss']:.3f}</strong><br><strong>微批次 4 低频日志：{rl['steady_step_ms_median']:.2f} 毫秒（MFU {mfu_by_key['dka_lf10_mb4']['mfu_6n_sust_pct']:.2f}%）</strong>；<strong>微批次 12：单卡 {r12['steady_tps_per_rank_median']:,.0f} tokens/s，有效算力 {r12['steady_tflops_per_rank_median']:.2f} TFLOPs（MFU {mfu_by_key['dka_mb12']['mfu_6n_sust_pct']:.2f}%）</strong></td><td>尚未运行算子融合与静态图捕获版本，待昇腾团队移植下文五项优化并开启 <code>UB</code> 互联后同条件复测</td></tr>
</tbody>
</table>
</div>
<p class="note">对比结论：在未融合基线阶段，昇腾 950PR 凭借 1.75 倍的显存带宽与更高的运行功耗取得约 1.55 倍的稳态速度优势，但当时两套系统的 MFU 都不足 0.4%，性能主要由框架调度与大量零碎访存决定。RTX PRO 4500 采用下文五项技术方法后，单卡吞吐量较自身基线提高了 34 至 52 倍；后续需在昇腾 950PR 上完成同等深度的软件优化后再评估两款硬件的真实上限。</p>
</section>

<section class="panel" id="hw-metrics">
<h2>硬件性能指标明细：MFU、TCU 与带宽利用率</h2>
<p>为全面评估最终优化方案对 GPU 计算单元、片上缓存、显存与跨卡互联的真实利用程度，本节基于仓库归档的 Kineto 完整时间线（<code>profile_dka_v2_rank0_trace.json.gz</code>）、独立冷缓存微基准以及模型逐层参数核算（脚本 <code>scripts/analyze_pretraining_hw_metrics.py</code> 自动生成 <code>hw_metrics_analysis.json</code>），分三组给出 MFU、TCU（Tensor Core 矩阵单元利用率）以及三级带宽利用率。</p>

<h3>1. MFU（模型算力利用率）多基准对照与日志数值校正</h3>
<p>计算 MFU 需要同时明确分子（单令牌有效计算量）和分母（硬件峰值算力）。在分子上，标准 <code>6 × N_active</code> 计算方式仅计入 44,292,496 个激活参数的矩阵乘（每令牌 <strong>{fa['flops_6n_per_token_mflop']:.3f} MFLOPs</strong>），而 <code>TorchTitan</code> 额外计入注意力与索引计算量（每令牌 <strong>{fa['flops_torchtitan_per_token_mflop']:.3f} MFLOPs</strong>，高约 10.4%）。在分母上，下表同时给出三档 RTX PRO 4500 基准：8192³ cuBLAS 实测持续峰值 <strong>{rtx['bf16_sustained_tflops']:.2f} TFLOPS</strong>、2,407 MHz 标称理论峰值 <strong>{rtx['bf16_theoretical_2407mhz_tflops']:.2f} TFLOPS</strong> 与训练加速频率 2,790 MHz 理论峰值 <strong>{rtx['bf16_theoretical_2790mhz_tflops']:.2f} TFLOPS</strong>。此外需要特别说明，<code>TorchTitan 0.4.0</code> 内置型号表尚未收录 RTX PRO 4500，日志打印的 MFU 自动回退使用了 A100 的 <strong>312 TFLOPS</strong> 分母，导致日志原始百分比相对 144.03 TFLOPS 系统性低估 <strong>{fa['torchtitan_underestimate_ratio_vs_144']:.2f} 倍</strong>。</p>
<div class="table-wrap">
<table>
<thead><tr><th>运行配置（固定 40 层模型与参照配置）</th><th>稳态单步耗时</th><th>单卡有效算力</th><th>MFU（以实测 144.03 TF 为分母）</th><th>MFU（以理论 202.11 与 234.27 TF）</th><th>日志原始值或说明</th></tr></thead>
<tbody>
{"".join(mfu_rows_html)}
</tbody>
</table>
</div>

<h3>2. TCU（Tensor Core 矩阵单元利用率）时间域与分模块拆解</h3>
<p>在无硬件周期计数器（<code>Nsight Compute</code> 的 <code>sm__pipe_tensor_cycles_active</code> 指标当前<strong>尚未采集</strong>）的前提下，我们从 Kineto 完整时间线直接提取了两层客观实测的 TCU 指标：一是<strong>时间域活跃占比</strong>（执行矩阵指令的核函数并集耗时占纯计算时间与整步时间的比例），二是<strong>窗口期有效矩阵算力利用率</strong>（各模块实算 GFLOP 除以核函数实测耗时再除以峰值算力）。从局部编译版演进到最终优化方案（微批次 4），单步设备操作总数从 <strong>{ev_v8['gpu_ops']:,}</strong> 降至 <strong>{ev_v10['gpu_ops']:,}</strong>（核函数 <strong>{ev_v10['kernels_only']:,}</strong> 个），设备忙碌占比从 <strong>{ev_v8['busy_pct']:.1f}%</strong> 升至 <strong>{ev_v10['busy_pct']:.1f}%</strong>（纯核函数 <strong>{ev_v10['kernel_busy_pct']:.1f}%</strong>）。在最终优化方案的 <strong>{tcu['compute_union_ms']:.2f} 毫秒</strong>纯计算并集中，核心矩阵计算核（共 {tcu['tc_core_calls']:,} 次调用）时间并集为 <strong>{tcu['tc_core_union_ms']:.2f} 毫秒</strong>，占纯计算 <strong>{tcu['tc_core_pct_compute']:.1f}%</strong>、占每步日志整步 <strong>{tcu['tc_core_pct_lf1']:.1f}%</strong>、占低频日志整步 <strong>{tcu['tc_core_pct_lf10']:.1f}%</strong>，窗口期内平均有效算力达到 <strong>{tcu['tc_core_window_tflops']:.1f} TFLOPS（有效 TCU 为 {tcu['tc_core_window_tcu_sust_pct']:.1f}% @144TF，{tcu['tc_core_window_tcu_nom_pct']:.1f}% @202TF，{tcu['tc_core_window_tcu_boost_pct']:.1f}% @234TF）</strong>。若再计入 160 次带 TF32 矩阵指令但本质为带宽受限的 <code>mHC HcPre</code> 核，全部含矩阵指令核并集为 <strong>{tcu['tc_all_union_ms']:.2f} 毫秒（占纯计算 {tcu['tc_all_pct_compute']:.1f}%，占低频日志整步 {tcu['tc_all_pct_lf10']:.1f}%）</strong>，窗口平均 <strong>{tcu['tc_all_window_tflops']:.1f} TFLOPS（有效 TCU {tcu['tc_all_window_tcu_sust_pct']:.1f}% @144TF）</strong>；其余 <strong>{tcu['nontc_compute_exclusive_ms']:.2f} 毫秒（占纯计算 {tcu['nontc_compute_exclusive_pct']:.1f}%，共 {tcu['nontc_compute_calls']:,} 次调用）</strong>完全不使用 Tensor Core。</p>
<div class="table-wrap">
<table>
<thead><tr><th>矩阵计算模块（微批次 4，8,192 令牌）</th><th>调用次数与实测耗时</th><th>实算总浮点量</th><th>窗口有效算力</th><th>窗口有效 TCU（@144TF）</th><th>算术强度（FLOP/B）</th><th>物理特征与定位</th></tr></thead>
<tbody>
{"".join(tcu_rows_html)}
</tbody>
</table>
</div>

<h3>3. 显存带宽、二级缓存带宽与多卡通信带宽利用率</h3>
<div class="table-wrap">
<table>
<thead><tr><th>带宽层级与硬件物理基准</th><th>实测代表项与端到端表现</th><th>有效带宽与上限占比</th><th>关键结论与测量边界</th></tr></thead>
<tbody>
<tr><td><strong>GDDR7 显存带宽（核函数冷缓存实测）</strong><br>拷贝峰值 703.4 GB/s · 只读 736.7 GB/s · 标称 896 GB/s</td><td><code>mHC HcPre dx_apply</code> 反向 57.4 us、<code>dfn</code> 反向 27.2 us、完整前向 37.6 us、完整反向 69.9 us；稀疏索引器 <code>REINDEX</code> 14.4 us</td><td><strong>678.1 GB/s（96.4%）</strong>、650.5 GB/s（88.3%）、607.0 GB/s（86.3%）、569.8 GB/s（81.0%）；索引器 <strong>494.8 GB/s（67.2%）</strong></td><td>自定义融合访存核已逼近 GDDR7 硬件物理上限，单核层面几无剩余带宽优化空间</td></tr>
<tr><td><strong>GDDR7 显存带宽（端到端剖析核与整步下界）</strong><br>基准同上（不含未融合小核的冗余搬运）</td><td><code>FusedAdamW</code> 优化器（2.60 GB，3.78 ms）；32k 词表 <code>CrossEntropy</code>（1.61 GB，2.07 ms）；89 次 <code>RMSNorm</code>（1.87 GB，4.50 ms）；FSDP2 参数转换（1.20 GB，3.76 ms）；整步已核算核心模块理论最小流量 <strong>{bw['step_min_dram_gb']:.2f} GB</strong></td><td>优化器 <strong>686.1 GB/s（97.5%）</strong>；CrossEntropy <strong>777.0 GB/s（110.5%，命中二级缓存）</strong>；RMSNorm 415.0 GB/s（59.0%）；整步纯计算窗口平均下界 <strong>{bw['step_min_bw_compute_gbs']:.1f} GB/s（{bw['step_min_bw_compute_pct_copy']:.1f}% @703.4，{bw['step_min_bw_compute_pct_spec']:.1f}% @896）</strong>，低频整步 <strong>{bw['step_min_bw_lf10_gbs']:.1f} GB/s（{bw['step_min_bw_lf10_pct_copy']:.1f}%）</strong></td><td>整步数值为算法最小流量下界，未计入 4,166 次 ATen 逐元素核与 2,662 次拷贝的实际搬运；精确 DRAM 事务计数需 <code>ncu</code> 采集（尚未采集）</td></tr>
<tr><td><strong>64 MiB 二级缓存带宽</strong><br>本卡实测散射峰值 3,743 GB/s</td><td>稀疏注意力反向直接 CSR 聚集 102.6 us；两阶段版本将中间梯度压入 48 MiB 二级缓存驻留；<code>mHC HcPost</code> 实测等效 1,089 至 1,350 GB/s</td><td>直接 CSR 聚集达 <strong>2,534 GB/s（67.7%）</strong>；优化后总反向提速 3.31 倍</td><td>微批次 4 时部分残差与激活命中 64 MiB 二级缓存，扩大至微批次 8 后溢出落回 GDDR7</td></tr>
<tr><td><strong>8 卡互联通信带宽（PCIe 5.0 共享内存）</strong><br>单向 PCIe 5.0 x16 理论 63.0 GB/s · 本节点 SHM 下界 5.07 GB/s</td><td>99.87M 参数半精度梯度负载 <strong>{bw['nccl_grad_payload_mb']:.2f} MB</strong>（8 卡环归约每卡总线流量 <strong>{bw['nccl_ring_bus_mb']:.2f} MB</strong>）；训练 42 桶实测 <strong>{bw['nccl_train_bf16_ms']:.2f} 毫秒</strong>；每步日志额外触发 2 次 <code>u64</code> 同步耗时 <strong>{bw['nccl_train_u64_sync_ms']:.2f} 毫秒</strong></td><td>训练实测总线带宽 <strong>{bw['nccl_train_busbw_gbs']:.2f} GB/s</strong>（算法带宽 {bw['nccl_train_algbw_gbs']:.2f} GB/s），达本节点 SHM 物理下界 <strong>{bw['nccl_pct_shm_floor']:.1f}%</strong>，但仅占 PCIe 5.0 理论峰值 <strong>{bw['nccl_pct_pcie5_x16_peak']:.1f}%</strong></td><td>禁用点对点直连迫使 8 卡梯度经由单 NUMA 主机内存周转，成为微批次 4 的硬性瓶颈</td></tr>
</tbody>
</table>
</div>

<details style="margin-top:8px">
<summary style="cursor:pointer;font-weight:600;font-size:.9rem">展开查看 <code>profile_dka_v2_rank0_trace.json.gz</code> 全部 20 类子系统耗时明细（零漏分类，共 13,424 次设备操作）</summary>
<div class="table-wrap">
<table>
<thead><tr><th>子系统分类</th><th>使用 Tensor Core</th><th>调用次数</th><th>核函数累计耗时</th><th>流内并集耗时</th><th>占纯计算并集</th><th>占整步跨度</th></tr></thead>
<tbody>
{"".join(sub_rows_html)}
</tbody>
</table>
</div>
</details>
</section>

<section class="panel" id="bottleneck">
<h2>最终优化方案的硬件性能瓶颈定位</h2>
<p><strong>核心判断</strong>：最终优化方案已将微批次 4 的单卡设备忙碌占比提升至 <strong>{tcu['gpu_busy_pct']:.1f}%</strong>，但训练功耗仅为 <strong>32 至 101 W</strong>（低于 200 W 额定上限的一半，不存在供电或温度降频），MFU 停留在 <strong>{mfu_by_key['dka_1m_mb4']['mfu_6n_sust_pct']:.2f}%（微批次 4）</strong>至 <strong>{mfu_by_key['dka_mb12']['mfu_6n_sust_pct']:.2f}%（微批次 12）</strong>。这一现象由<strong>按微批次规模依次显现的三重硬件与架构瓶颈</strong>共同决定，而非单一环节的软件缺陷。</p>
<div class="chart-grid">
<div class="chart-card">
{svg_3}
</div>
<div class="chart-card">
{svg_4}
</div>
</div>
<ol>
<li><strong>第一重瓶颈（微批次 4 阶段的主导瓶颈）：禁用点对点直连引发的 8 卡共享内存通信墙与并发争抢</strong>。经过五项算子与静态图优化，40 层模型的全部计算并集已压至 <strong>{tcu['compute_union_ms']:.2f} 毫秒</strong>（前向 {tcu['fwd_compute_union_ms']:.1f} 毫秒、反向 {tcu['bwd_compute_union_ms']:.1f} 毫秒、优化器与梯度裁剪 5.3 毫秒），而容器设置 <code>NCCL_P2P_DISABLE=1</code> 迫使 8 张卡通过单 NUMA 主机内存完成 199.73 MB 梯度归约，总线带宽仅 <strong>{bw['nccl_train_busbw_gbs']:.2f} GB/s</strong>（42 桶耗时 <strong>{bw['nccl_train_bf16_ms']:.2f} 毫秒</strong>，达 68.99 毫秒下界的 {bw['nccl_pct_shm_floor']:.1f}%），再加上每步日志引入的 <strong>{bw['nccl_train_u64_sync_ms']:.2f} 毫秒</strong>标量同步阻塞，直接暴露 <strong>{ev_v10['exposed_nccl_ms']:.2f} 毫秒</strong>通信等待。去掉每步日志同步后，单步稳态耗时 <strong>{rl['steady_step_ms_median']:.2f} 毫秒</strong>已达到 108.0 毫秒通信受限下界的 <strong>{floor_info['floor_attainment_pct']:.1f}%</strong>。此外，剖析还发现全部 <strong>{cntn['overlap_calls']} 次</strong> MoE 反向权重梯度核（<code>k_grouped_bf16_tn_sm120</code>）均与 NCCL 持久通信核并发运行，因共享计算核与显存带宽，其单层耗时从单卡 <strong>{cntn['standalone_us']:.1f} 微秒</strong>拉长至 <strong>{cntn['fullstep_mean_us']:.1f} 微秒（慢 {cntn['slowdown_x']:.2f} 倍，每步多耗 {cntn['extra_ms_per_step']:.2f} 毫秒）</strong>。</li>
<li><strong>第二重瓶颈（微批次 8 与 12 掩盖通信后的根本物理上限）：40 层窄矩阵模型的屋顶线算术强度上限与显存带宽墙</strong>。当微批次从 8 增至 12（显存由 {r8['memory_max_gib']:.2f} GiB 增至 {r12['memory_max_gib']:.2f} GiB）时，梯度通信已被 100% 掩盖，但单卡吞吐量仅从 {r8['steady_tps_per_rank_median']:,.0f} 微增 <strong>1.2%</strong> 至 {r12['steady_tps_per_rank_median']:,.0f} tokens/s。对微批次 8（{sat['mb8_ms']:.2f} 毫秒）与 12（{sat['mb12_ms']:.2f} 毫秒）做线性斜率核验，每增加 4 个微批次耗时严格增加 <strong>{sat['delta_4mb_ms']:.2f} 毫秒</strong>（每微批次 {sat['ms_per_mb']:.2f} 毫秒），零批次截距 <strong>{sat['fixed_intercept_ms']:.2f} 毫秒</strong>与 5.3 毫秒固定优化器耗时吻合，说明单卡吞吐渐近极限已锁死在 <strong>{sat['asymptotic_tps_per_rank']:,.0f} tokens/s（{sat['asymptotic_tflops_6n']:.2f} TFLOPs，MFU {sat['asymptotic_mfu_6n_sust_pct']:.1f}% @144TF）</strong>。其数学根源在于：半精度矩阵乘 <code>[M, K] × [K, N]</code> 在令牌数 <code>M</code> 远大于维度 <code>K、N</code> 时，算术强度收敛于与批大小无关的上限 <code>K·N / (K + N)</code>。本卡屋顶线拐点为 <strong>{rtx['ridge_sust_flop_per_byte']:.1f} FLOP/Byte</strong>（理论 287 至 318），而 <code>base40_v32k</code> 为在 1 亿参数下保住 40 层深度，把隐藏维缩至 <code>D=256</code>、<code>q_lora=128</code>、<code>wkv=64</code>、<code>wo_a=64×128</code>、<code>F=256</code>，导致层内所有矩阵乘的渐近算术强度均介于 <strong>7.8 至 170.7 FLOP/Byte</strong>，数学上永远无法跨过计算拐点。这一结论在同一节点上获得了两项直接反证：第一，同一次剖析中全网唯一算术强度高于拐点的 <code>LM Head</code>（<code>256×32768</code>，算术强度 246.4）直接跑出 <strong>126.5 TFLOPS（占持续峰值 87.9%）</strong>，而 40 层窄矩阵平均仅 60.9 TFLOPS（却已达自身显存屋顶线 72.3 TFLOPS 的 <strong>84.2%</strong>）；第二，同样 1 亿参数重配为 4 层宽浅结构（<code>wide4_topk6</code> 与 <code>wide4_topk8</code>，<code>D=1024、F=768</code>，渐近算术强度 614.4）后，即便不做自定义 SM120 融合与静态图，单卡有效算力立即升至 <strong>{w6['tflops_6n']:.2f} 至 {w8['tflops_6n']:.2f} TFLOPs（MFU {w6['mfu_6n_sust_pct']:.1f}% 至 {w8['mfu_6n_sust_pct']:.1f}%）</strong>。此外，微批次从 4 增至 8 后，工作集溢出 64 MiB 二级缓存，纯计算每千令牌耗时由 <strong>{sat['ms_per_1k_tokens_mb4_compute']:.2f} 毫秒</strong>升至 <strong>{sat['ms_per_1k_tokens_mb8_12']:.2f} 毫秒（上升 {sat['l2_spill_penalty_pct']:.1f}%）</strong>。</li>
<li><strong>第三重瓶颈（固定 40 层结构下剩余可优化的软件开销与架构外推）</strong>。在 <code>base40_v32k</code> 固定模型下，仍有三类软件开销合计占据微批次 4 纯计算时间的近半壁江山，并在大微批次下随令牌数线性放大：① <strong>非矩阵零碎访存核仍占纯计算 {tcu['nontc_compute_exclusive_pct']:.1f}%（{tcu['nontc_compute_exclusive_ms']:.2f} 毫秒）</strong>，其中 ATen 逐元素与残差加 {rem['aten_elem_calls']:,} 次（{rem['aten_elem_ms']:.2f} 毫秒）、mHC Post 与小核 400 次（{rem['mhc_nontc_ms']:.2f} 毫秒）、RMSNorm 与 CrossEntropy（{rem['norm_ce_ms']:.2f} 毫秒）、显存拷贝与清零 {rem['mem_copy_calls']:,} 次（{rem['mem_copy_ms']:.2f} 毫秒），仍缺少跨算子垂直融合（例如把残差加、RMSNorm 与线性输入或 mHC 合并）；② <strong>纯复制模式下的 FSDP2 重复类型转换</strong>（{rem['fsdp2_cast_calls']:,} 次，{rem['fsdp2_cast_ms']:.2f} 毫秒），因单节点 <code>dp_shard=1</code> 仍沿用 <code>fsdp_reshard_after_forward="always"</code> 与单精度主权重，每次前反向都对 878 个参数张量重复执行 FP32 到 BF16 转换与分桶拷贝；③ <strong>稠密矩阵乘仍回退 Ampere SM80 核</strong>（{tcu['sm80_fallback_gemm_calls']:,} 次 CUTLASS SM80 小分块核耗时 {tcu['sm80_fallback_gemm_ms']:.2f} 毫秒，另加 {tcu['splitk_reduce_calls']} 次 SplitK 归约 {tcu['splitk_reduce_ms']:.2f} 毫秒），尚未启用 Blackwell SM120 原生矩阵路径或 FP8 低精度训练（FP8 可同步将访存带宽需求减半）。需要强调的是，在 <strong>552B 完整版 DeepSeek-V4.1-Flash</strong>（<code>D=5120、q_lora=1280、F=2304</code>）上，层内矩阵乘的渐近算术强度跃升至 <strong>853.3 至 2,425.3 FLOP/Byte</strong>（高于两款芯片所有屋顶线拐点），届时窄矩阵带宽墙自然消失，核心瓶颈将真正回归矩阵算力与跨节点高速互联。</li>
</ol>
</section>

<section class="panel" id="methods">
<h2>相比基线额外采用的五项有效技术方法</h2>
<p>以下仅列出最终方案相比原始基线额外采用的有效技术手段，按每步节省的设备时间从高到低排序。每一项自定义核函数均在独立进程中先冲刷二级缓存再按分组交替方式测量耗时，并且全部通过了前反向数值校验、静态图捕获重放零差异以及 30 次连续运行逐位一致检验。</p>
<div class="table-wrap">
<table>
<thead><tr><th>技术方法与源码位置</th><th>原始基线的性能瓶颈</th><th>改进原理与实现方式</th><th>独立实测加速与物理上限占比</th></tr></thead>
<tbody>
<tr><td><strong>1. 超连接（mHC）反向融合与寄存器 Sinkhorn</strong><br><code>recipes/v41_tile_mhc_opt.py</code></td><td>全网 40 层共调用 80 次；反向传播对四路残差反复做半精度与单精度转换并拆成 7 个小核读写显存，访存量达理论最小值的 11 倍；20 轮 <code>Sinkhorn</code> 归一化反复读写共享内存</td><td>前向调用 <code>DeepGEMM</code> 的 <code>tf32_hc_prenorm_gemm</code> 同步产出投影与平方和；反向用单个 <code>Triton</code> 核一次性读取输入残差，在片上合并完成线性反传、均方根梯度与混合权重梯度；并将 <code>4×4</code> Sinkhorn 的 20 轮迭代完全放入线程寄存器</td><td>HcPre 反向从 418.24 微秒降至 <strong>69.89 微秒（提速 5.98 倍，达实测带宽上限的 81.0%）</strong>；Sinkhorn 反向从 38.79 微秒降至 <strong>6.12 微秒（6.33 倍）</strong>；整步节省约 <strong>30.4 毫秒</strong></td></tr>
<tr><td><strong>2. 混合专家（MoE）单遍计数分桶与分组矩阵乘连续流水</strong><br><code>recipes/v41_moe_mega.py</code></td><td>门控由多个零碎算子拼接；令牌按专家分桶时执行全量排序与 240 次显存拷贝；同时 PyTorch 自带的 <code>torch._grouped_mm</code> 内部存在未锁页的主机与设备间拷贝，导致无法捕获静态图</td><td>门控改用 <code>TileKernels</code> 融合核；针对 8 个专家编写线性复杂度的计数分桶核函数，在设备端直接把输入激活散射到满足 <code>DeepGEMM</code> 128 行分块要求的连续缓冲区，使第一层分组矩阵乘、<code>SwiGLU</code> 激活与第二层分组矩阵乘全程驻留该缓冲区，反向直接复用前向排好序的输入</td><td>单层专家正反向从 964.24 微秒降至 <strong>211.34 微秒（提速 4.56 倍，达 144.03 TFLOPS 实测矩阵峰值的 63.5%）</strong>；消除主机同步并打通静态图捕获；整步节省约 <strong>30.1 毫秒</strong></td></tr>
<tr><td><strong>3. 矩阵单元加速的片上在线前 K 大稀疏索引器</strong><br><code>recipes/v41_tile_indexer_tc.py</code></td><td>采用标量指令逐行计算点积，并把尺寸为 <code>[8192, N]</code>（单层最大 134 MiB）的完整分数矩阵写入显存，再启动独立排序核读回选出前 32 项；教师蒸馏目标按小分块启动数百个核函数</td><td>改用半精度 <code>Tensor Core</code> 分块计算查询与候选键的内积，在同一个核函数的寄存器内通过 <code>tl.topk</code> 在线维护每个查询的前 32 大分数与下标，只向显存写出最终的 <code>[8192, 32]</code> 索引和候选块最大值；教师目标分布合并为每层单核计算</td><td>整步等效正反向从基线 86.43 毫秒降至 <strong>0.551 毫秒（提速 156.8 倍）</strong>；重索引层单次仅 <strong>14.4 微秒（达只读带宽上限的 67.2%）</strong>；整步节省约 <strong>23.6 毫秒</strong>并减少约 <strong>2.6 GiB 显存</strong></td></tr>
<tr><td><strong>4. 稀疏注意力去零填充反向核与固定长度文档边界</strong><br><code>recipes/v41_attn_sm120.py</code></td><td>基线使用未融合参考实现；而通用开源融合核在反向计算稀疏键值梯度时，将单条键值向量补零成 16 列（其中 15 列全为零）再执行矩阵指令，浪费大量算力；变长文档边界数组也会打断静态图</td><td>前向启用异步块搬运融合核，反向重写为无零填充的向量化与多键打包归约核函数；同时将打包序列的文档边界数组固定为最大文档数长度（尾部不足部分填零长度段）</td><td>稀疏注意力反向从 430.9 微秒降至 <strong>130.0 微秒（提速 3.31 倍）</strong>，反向精度优于通用融合库；整步节省约 <strong>16.7 毫秒</strong></td></tr>
<tr><td><strong>5. 前反向与优化器双阶段 CUDA Graph 捕获及预取扩容</strong><br><code>recipes/c4_v41_gpu.py</code></td><td>40 层紧凑模型单步包含超过 1.3 万个核函数，逐个由处理器发射会产生明显的调度间隙；默认数据预取队列较短，在每步日志同步时容易暴露出线程锁等待</td><td>清除全部动态形状与主机拷贝后，同时开启前反向传播与 <code>AdamW</code> 优化器的 <code>CUDA Graph</code> 捕获重放；配合半精度梯度归约、9 个局部编译算子区域以及深度为 8 的异步数据预取队列</td><td>消除约 <strong>20 毫秒</strong>主机端发射与优化器开销；单步设备忙碌占比达 <strong>97.4%</strong>（纯核函数 97.6%）</td></tr>
</tbody>
</table>
</div>
</section>

<section class="panel" id="ascend-guide">
<h2>面向华为昇腾 950PR 团队的优化与测试建议</h2>
<p>昇腾 950PR 具备独立的 <code>AIC</code> 矩阵计算核与 <code>AIV</code> 向量计算核、大容量片上统一缓冲区 <code>UB</code>、每卡 128 GiB <code>HBM</code> 显存以及 <code>UB</code> 高速卡间互联。结合这些硬件特点与上文在固定 40 层 <code>DeepSeek-V4.1-Flash</code> 模型上实证的三重瓶颈，建议昇腾团队按投入产出比从高到低推进以下六项工作：</p>
<ol>
<li><strong>优先启用前反向与优化器全静态图捕获，消除主机调度与优化器耗时</strong>：在既有基线报告中，昇腾 950PR 单步优化器更新耗时达 <strong>47.2 毫秒</strong>（RTX PRO 4500 图捕获后仅需 <strong>3.8 至 5.3 毫秒</strong>），而且 40 层小隐藏维模型会产生上万次核函数启动。建议先固定打包序列的文档边界张量长度，排查并移除算子内部隐式的主机与设备间同步拷贝，使用 <code>TorchAir</code> 或 <code>ACLGraph</code> 将前反向传播与融合 <code>AdamW</code> 一并纳入静态图重放。这项改动不涉及复杂算子重写，却能直接消除数十毫秒的固定开销。</li>
<li><strong>发挥 AIC 矩阵核与 AIV 向量核异构流水，实现稀疏索引器片上在线前 K 大归约</strong>：昇腾 950PR 具备独立并行的矩阵核与向量核以及充足的片上 <code>UB</code> 容量。建议在实现 <code>InnerIndexer</code> 时，由 <code>AIC</code> 分块计算查询与候选键的矩阵内积，通过片上通路直接送入 <code>AIV</code> 完成激活函数、头权重加权求和与前 32 大元素归约，只把最终选出的 32 个位置下标写回全局显存。避免将尺寸为 <code>[T, N]</code> 的中间分数矩阵写回 <code>HBM</code>，既能省去单步上百兆字节的冗余读写，又能释放数吉字节显存用于扩大微批次。</li>
<li><strong>合并超连接（mHC）反向传播与跨算子访存，将 4×4 Sinkhorn 留在片上完成</strong>：上文剖析表明 40 层模型中 mHC 加上逐元素、归一化与类型转换占据了半数以上计算时间。建议基于 <code>AscendC</code> 或 <code>TileLang-Ascend</code> 编写融合反向算子，将四路残差张量从全局显存一次性搬入 <code>UB</code>，在核内合并完成混合权重反传与均方根归一化反传后再写回，同时尽可能合并残差加、RMSNorm 与参数类型转换，将 20 轮 <code>4×4</code> Sinkhorn 迭代完全放在 <code>UB</code> 与向量寄存器内执行。</li>
<li><strong>在设备端完成 8 专家计数分桶，保持分组矩阵乘前后布局连续</strong>：建议用设备端计数与前缀和核函数直接生成满足昇腾 <code>GroupedMatmul</code> 分块长度要求的令牌排布和分组偏移张量，使第一层分组线性变换、向量核上的 <code>SwiGLU</code> 激活与第二层分组线性变换共用同一排布连续运行，不在主机侧读取各专家分到的令牌数，从而保证整网静态图可完整捕获。</li>
<li><strong>替换稀疏注意力的框架参考路径，避免反向梯度聚合时的无效零填充</strong>：基线报告采用纯框架参考实现计算稀疏注意力。建议针对局部滑动窗口加压缩稀疏键值的组合结构接入 <code>AscendC</code> 融合正反向算子；在反向按稀疏键聚合查询梯度时，优先采用紧凑分块或向量核归约，避免为了凑齐矩阵指令块尺寸而对单条键值向量做大比例补零。</li>
<li><strong>认识窄矩阵屋顶线限制，分层验证 HBM 带宽、UB 互联与宽模型算力上限</strong>：昇腾 950PR 的半精度屋顶线拐点高达 <strong>{asc['ridge_bf16_flop_per_byte']:.1f} FLOP/Byte</strong>（FP8 达 <strong>{asc['ridge_fp8_flop_per_byte']:.1f} FLOP/Byte</strong>），因此在 <code>D=256</code> 的 <code>base40_v32k</code> 模型上同样会进入显存带宽受限区。此时昇腾 950PR 的核心优势来自 1.75 倍的 HBM 带宽（1,292 对比 703 GB/s）、<code>UB</code> 互联彻底消除 69 毫秒 PCIe 通信墙，以及 128 GiB 显存支持更大微批次；建议先在 <code>base40_v32k</code> 上测微批次 4、8、12、16 完成同条件对比，再补充宽隐藏维配置（如 <code>D≥1024</code> 或 <code>FP8</code> 量化）以真实检验 374 TFLOPS（BF16）与 741 TFLOPS（FP8）矩阵算力的转化率。</li>
</ol>
<p class="note"><strong>同条件对比测试核对清单</strong>：为保证双方曲线与吞吐量可直接对比，建议昇腾侧固定模型配置 <code>V41_VARIANT=base40_v32k</code>（序列长度 2,048），使用仓库内相同的 <code>data/c4_test/data.json</code> 与分词器，固定 <code>AdamW</code> 优化器参数为学习率 <code>8e-4</code>、预热 2 步后保持恒定学习率 <code>LR_DECAY_RATIO=0</code>、半精度梯度归约以及随机种子 42，采集以下三组结果：① 微批次为 4、每步记录日志条件下的前 48 步损失曲线，核对与标准参考曲线的最大相对误差不超过 0.2%；② 相同设置下 1 分钟实际训练窗口内完成的步数与末尾损失值；③ 每 10 步记录日志条件下，微批次为 4、8、12 时的稳态单步中位耗时、<code>msprof</code> 计算并集、<code>AIC</code> 与 <code>AIV</code> 利用率、<code>HBM</code> 与 <code>HCCL</code> 带宽利用率以及单卡实测平均功耗。</p>
</section>

<section class="panel" id="evidence">
<h2>复现命令、代码路径与适用范围</h2>
<ul>
<li><strong>一键复现命令（已在 8 卡容器实测退出码为 0）</strong>：<code>bash scripts/run_train_v41_fused_8gpu.sh</code>。默认执行微批次为 4、共 264 步的 1 分钟公平对比配置，自动启用全部五项优化并捕获前反向与优化器两张静态图；调整环境变量 <code>TRAIN_STEPS</code>、<code>LOG_FREQ</code> 与 <code>MICROBATCH_MULT</code> 即可复现 48 步等价验证、低频日志稳态与大微批次吞吐测试。性能指标汇总与网页再生命令：<code>python3 -B scripts/analyze_pretraining_hw_metrics.py &amp;&amp; python3 -B scripts/gen_pretraining_web_page.py</code>。</li>
<li><strong>代码仓库与核心文件</strong>：GitLab 主仓 <a href="https://gitlab.miaochunhui.cn/mch/deepseek_model_train">mch/deepseek_model_train</a> 与 GitHub 镜像 <a href="https://github.com/miaochunhui/deepseek_model_train">miaochunhui/deepseek_model_train</a> 均已同步至提交 <code>{head_sha}</code>（训练实测数据归档于提交 <code>21c07b9</code>）。主训练配置位于 <code>recipes/c4_v41_gpu.py</code>，四项自定义融合算子分别位于 <code>recipes/v41_tile_mhc_opt.py</code>、<code>recipes/v41_moe_mega.py</code>、<code>recipes/v41_tile_indexer_tc.py</code> 与 <code>recipes/v41_attn_sm120.py</code>，CUDA 运行时适配脚本位于 <code>scripts/patch_v41_cuda_runtime.py</code>，硬件指标审计脚本位于 <code>scripts/analyze_pretraining_hw_metrics.py</code>，本网页生成脚本位于 <code>scripts/gen_pretraining_web_page.py</code>，完整日志、剖析轨迹与审计数据保存在 <code>results/optimization_v41f_kernel_fusion_v2/</code>（含 <code>hw_metrics_analysis.json</code> 与 <code>profile_dka_v2_rank0_trace.json.gz</code>；基线参照保存在 <code>results/optimization_v41f_100m_fair/</code>）。</li>
<li><strong>适用范围与测量边界说明</strong>：① <code>base40_v32k</code> 是随机初始化的 1 亿参数裁剪模型（关闭视觉、Engram 与多令牌预测模块），专门用于检验完整 40 层架构下的工程性能上限与数值一致性，不加载官方 510 GB 预训练权重，不能代表 552B 完整模型的下游任务精度；② 本节点 8 张 RTX PRO 4500 通过 PCIe 5.0 连接且禁用点对点直连，结果仅代表单节点 8 卡环境，未涉及跨节点 RDMA 网络；③ 本页 MFU、时间域 TCU、窗口有效 TCU 与通信带宽均由实测日志与 Kineto 轨迹严格导出，端到端整步显存带宽为算法最小访存推导下界，硬件 PMU 周期计数器（<code>ncu</code> 的 <code>sm__pipe_tensor_cycles_active</code> 与 <code>dram__throughput</code>）当前尚未采集；④ 首次运行需提前完成编译缓存预热，本文所有 1 分钟训练窗口计时均包含预热后约 20.5 秒的首步加载与静态图捕获耗时。</li>
</ul>
</section>"""

    lint_prose(main_sections)

    return f"""<!doctype html>
<html lang="zh-CN" data-portal-category="llm-training">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="color-scheme" content="light dark">
<title>预训练 · LLM训练 · ai4everyone 公开页</title>
<meta name="description" content="DeepSeek-V4.1-Flash 1 亿参数模型单节点 8 卡预训练报告：8 张 RTX PRO 4500 与 8 张昇腾 950PR 对比、MFU 与 TCU 及带宽利用率实测审计、屋顶线硬件瓶颈定位、五项核心优化技术与昇腾团队移植建议。">
<style>
:root{{
  color-scheme:light dark;
  --bg:#f6f7f9;--card:#fff;--ink:#1f2430;--ink2:#5b6472;--line:#dfe3e9;
  --accent:#1d4ed8;--code:#f2f4f7;--soft:#eef3ff;
  --ok:#0f766e;--okbg:#e7f5f2;--okline:#bfe3dc;
  --r:10px;--pad:clamp(14px,2.6vw,30px);--wrap:1140px;
}}
*{{box-sizing:border-box}}
body{{margin:0;background:var(--bg);color:var(--ink);font:15.5px/1.64 -apple-system,BlinkMacSystemFont,"Segoe UI","Noto Sans CJK SC","Microsoft YaHei",sans-serif}}
a{{color:var(--accent);text-decoration:none}}
a:hover{{text-decoration:underline}}
.wrap{{max-width:var(--wrap);margin:0 auto;padding:var(--pad)}}
nav.crumbs{{margin:0 0 12px;font-size:.85rem;color:var(--ink2)}}
header.top{{background:var(--card);border:1px solid var(--line);border-radius:14px;padding:clamp(16px,2.4vw,26px);margin:0 0 16px}}
h1{{margin:0 0 6px;font-size:clamp(1.48rem,3.1vw,1.96rem);line-height:1.25}}
h2{{font-size:1.16rem;margin:0 0 8px;line-height:1.35}}
h3{{font-size:1rem;margin:12px 0 6px;line-height:1.4}}
.top .sub{{margin:0;color:var(--ink2);max-width:88ch}}
.meta{{margin:8px 0 0;color:var(--ink2);font-size:.85rem}}
.panel{{background:var(--card);border:1px solid var(--line);border-radius:var(--r);padding:14px 16px;margin:0 0 14px}}
.panel p{{margin:0 0 8px}}
.panel p:last-child{{margin-bottom:0}}
.panel ul,.panel ol{{margin:0 0 8px;padding-left:1.38rem}}
.panel li{{margin:4px 0}}
code{{background:var(--code);border:1px solid var(--line);border-radius:5px;padding:1px 5px;font-size:.87em;overflow-wrap:anywhere}}
.table-wrap{{overflow-x:auto;margin:6px 0}}
table{{width:100%;border-collapse:collapse;margin:6px 0;font-size:.88rem}}
th,td{{border:1px solid var(--line);padding:5px 8px;text-align:left;vertical-align:top;overflow-wrap:anywhere}}
th{{background:#e3f2ea;color:var(--ink)}}
.note{{color:var(--ink2);font-size:.86rem}}
.pill{{display:inline-block;border:1px solid var(--okline);border-radius:999px;padding:1px 9px;font-size:.75rem;font-weight:700;background:var(--okbg);color:var(--ok)}}
.toc{{margin:10px 0 0;color:var(--ink2);font-size:.87rem}}
.toc a{{margin-right:12px;white-space:nowrap}}
.chart-grid{{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:12px;margin:8px 0}}
.chart-card{{border:1px solid var(--line);border-radius:8px;padding:8px;background:var(--card)}}
svg.chart{{width:100%;height:auto;display:block}}
svg.chart .ctitle{{font-size:12.5px;font-weight:700;fill:var(--ink)}}
svg.chart .sublabel{{font-size:10.5px;font-weight:600;fill:var(--ink2)}}
svg.chart .alabel{{font-size:10.5px;fill:var(--ink2)}}
svg.chart .tick{{font-size:10px;fill:var(--ink2)}}
svg.chart .grid{{stroke:var(--line);stroke-width:0.8}}
svg.chart .axis{{stroke:var(--ink2);stroke-width:1.1}}
svg.chart .legbox{{fill:var(--card);stroke:var(--line);stroke-width:0.9;opacity:0.94}}
svg.chart .legtxt{{font-size:10.2px;fill:var(--ink)}}
svg.chart .callout{{font-size:10px;font-weight:700}}
footer.doc-updated{{max-width:var(--wrap);margin:0 auto;padding:12px var(--pad) 28px;border-top:1px solid var(--line);color:var(--ink2);font-size:.82rem}}
footer.doc-updated p{{margin:0}}
@media (max-width:860px){{.chart-grid{{grid-template-columns:1fr}}}}
@media (max-width:760px){{.wrap{{padding:14px 12px}}table{{font-size:.82rem}}}}
@media (prefers-color-scheme: dark){{
  :root{{--bg:#11151b;--card:#1a1f27;--ink:#e6e9ee;--ink2:#a4adba;--line:#2c323b;--accent:#9db9ff;--code:#22272f;--soft:#1b2433;
  --ok:#7fd1c4;--okbg:#12302c;--okline:#2a5d55}}
  th{{background:#1f2a24}}
}}
@media (prefers-reduced-motion: reduce){{*{{animation:none!important;transition:none!important;scroll-behavior:auto!important}}}}
@page{{size:A4 portrait;margin:10mm}}
@media print{{
  :root{{color-scheme:light;--bg:#fff;--card:#fff;--ink:#111;--ink2:#333;--line:#b8c0cc;--accent:#0b4a8f;--code:#f1f4f8;--soft:#f4f6f9}}
  html,body{{background:#fff!important}}
  body{{font-size:8.6pt;line-height:1.42}}
  .wrap{{max-width:none;padding:0}}
  .crumbs{{display:none!important}}
  header.top{{border:0;border-radius:0;background:#fff;padding:0 0 3pt;margin:0 0 6pt;border-bottom:.7pt solid #999}}
  h1{{font-size:14.5pt;margin:0 0 2pt}}
  .panel{{break-inside:avoid;border:.5pt solid #c9cfd8;padding:4pt 6pt;margin:0 0 5pt;border-radius:3pt}}
  table{{font-size:7.4pt;line-height:1.3;margin:2pt 0}}
  th,td{{padding:1.4pt 3.2pt}}
  footer.doc-updated{{padding:2pt 0 0;margin-top:3pt;font-size:6.8pt;border-top:.5pt solid #bbb;max-width:none}}
}}
</style>
  {pv_css}
</head>
<body data-portal-category="llm-training">
<div class="wrap">
<nav class="crumbs" aria-label="面包屑"><a href="../../index.html">开源项目</a> › <a href="../index.html">LLM训练</a> › <span aria-current="page">预训练</span></nav>
<header class="top">
<h1>预训练</h1>
<p class="sub">DeepSeek-V4.1-Flash 1 亿参数模型单节点 8 卡预训练报告：对比 8 张 RTX PRO 4500 Blackwell 与 8 张昇腾 950PR 的性能表现，补充 MFU、TCU 与三级带宽利用率审计，从第一性原理定位最终优化方案的三重硬件瓶颈，并给出面向华为昇腾团队的移植与同条件测试建议。</p>
<p class="meta">所属分类：<a href="../index.html">LLM训练</a> · 生成时间：{now_str} · 代码仓库：<a href="https://gitlab.miaochunhui.cn/mch/deepseek_model_train">mch/deepseek_model_train</a>（提交 <code>{head_sha}</code>，GitHub 镜像 <a href="https://github.com/miaochunhui/deepseek_model_train">miaochunhui/deepseek_model_train</a>）</p>
<p class="toc"><a href="#summary">核心结论</a><a href="#loss-curves">损失下降曲线</a><a href="#compare-8gpu">8 卡性能对比</a><a href="#hw-metrics">MFU、TCU 与带宽指标</a><a href="#bottleneck">硬件瓶颈定位</a><a href="#methods">五项优化技术</a><a href="#ascend-guide">昇腾团队工作建议</a><a href="#evidence">复现与适用范围</a></p>
</header>
<main id="main" data-portal-category="llm-training">
{top_block}

{main_sections}

</main>
</div>
<footer class="doc-updated">
<p>本页由仓库脚本 <code>scripts/gen_pretraining_web_page.py</code> 根据实测归档数据自动生成。 <a class="back-link" href="../index.html">← 返回 LLM训练</a> · <a href="https://docs.ai4everyone.top/projects/infra/">回到 infra 主页</a> · <a href="https://gitlab.miaochunhui.cn/mch/deepseek_model_train">代码仓库 mch/deepseek_model_train</a></p>
<p>最后修改：{now_str}</p>
{foot_block}</footer>
{log_block}
{lp_block}
</body>
</html>
"""


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate pretraining web page from verified JSON and CSV results.")
    parser.add_argument("--repo", type=Path, default=Path(__file__).resolve().parent.parent)
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("/data/dev/web/sites/opensource/llm-training/pretraining/index.html"),
    )
    args = parser.parse_args()
    html = render_page(args.repo, args.out)
    args.out.write_text(html, encoding="utf-8")
    print(f"PRETRAINING_WEB_GEN verdict=PASS out={args.out} bytes={len(html.encode('utf-8'))} lines={html.count(chr(10))+1}")


if __name__ == "__main__":
    main()
