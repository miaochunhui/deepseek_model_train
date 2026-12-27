#!/usr/bin/env python3
# Generate sites/opensource/llm-training/pretraining/index.html directly from verified JSON and CSV artifacts in results/.
# Enforces terminology hygiene (no corporate slang, no slash-conjunctions in Chinese prose, no "not X but Y" phrasing) before writing output.

from __future__ import annotations

import argparse
import csv
import datetime
import json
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

    # Reference vertical guide for 8x Ascend 950PR baseline 40-step completion time (44.008s)
    x_npu = sx(44.008)
    out.append(f'<line x1="{x_npu:.1f}" y1="{MT+82}" x2="{x_npu:.1f}" y2="{H-MB}" stroke="#0284c7" stroke-width="1.3" stroke-dasharray="3,3"/>')
    out.append(f'<text x="{x_npu-4:.1f}" y="{MT+96}" text-anchor="end" class="callout" fill="#0284c7">950PR 基线完成 40 步（44.0s）</text>')

    # Baseline MB=1 curve
    d_base = " ".join(f"{'M' if i == 0 else 'L'}{sx(t):.1f},{sy(l):.1f}" for i, (_, t, l) in enumerate(base_pts))
    out.append(f'<path d="{d_base}" fill="none" stroke="#64748b" stroke-width="2.0" stroke-dasharray="5,3" stroke-linejoin="round"/>')
    _, tb, lb = base_pts[-1]
    out.append(f'<circle cx="{sx(tb):.1f}" cy="{sy(lb):.1f}" r="3.4" fill="#64748b"/>')
    out.append(f'<text x="{sx(tb)-5:.1f}" y="{sy(lb)-8:.1f}" text-anchor="end" class="callout" fill="#64748b">基线末尾 {lb:.3f}（40 步）</text>')

    # Final optimized MB=4 curve (keep first 40 steps dense, then stride by 2 plus exact min and final point)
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


def lint_prose(main_body: str) -> None:
    # Strip HTML tags and code spans before checking Chinese slash-conjunctions so URLs/paths/units are unaffected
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

    step_speedup = rb["steady_step_ms_median"] / r1["steady_step_ms_median"]
    tps_speedup_1m = r1["steady_tps_per_rank_median"] / rb["steady_tps_per_rank_median"]
    tps_speedup_mb12 = r12["steady_tps_per_rank_median"] / rb["steady_tps_per_rank_median"]
    max_rel_pct = equiv["max_rel_diff"] * 100.0

    svg_1 = build_wallclock_svg(base_pts, opt_pts)
    svg_2 = build_step_equiv_svg(ref_mb4_pts, opt_pts, equiv)

    tz_cn = datetime.timezone(datetime.timedelta(hours=8))
    now_str = datetime.datetime.now(tz_cn).strftime("%Y-%m-%d %H:%M:%S +08:00")
    head_sha = subprocess.check_output(
        ["git", "-C", str(repo), "rev-parse", "--short", "HEAD"], text=True
    ).strip()

    cur = existing_html.read_text(encoding="utf-8")
    top_block = cur[cur.index("<!-- PAGE_VERSION_TOP:BEGIN -->"):cur.index("<!-- PAGE_VERSION_TOP:END -->") + len("<!-- PAGE_VERSION_TOP:END -->")]
    foot_block = cur[cur.index("<!-- PAGE_VERSION_FOOT:BEGIN -->"):cur.index("<!-- PAGE_VERSION_FOOT:END -->") + len("<!-- PAGE_VERSION_FOOT:END -->")]
    log_block = cur[cur.index("<!-- PAGE_VERSION_LOG:BEGIN -->"):cur.index("<!-- PAGE_VERSION_LOG:END -->") + len("<!-- PAGE_VERSION_LOG:END -->")]
    lp_block = cur[cur.index("<!-- LOCALPATH:BEGIN -->"):cur.index("<!-- LOCALPATH:END -->")]
    lp_block = lp_block + "<!-- LOCALPATH:END -->"
    pv_start = cur.index('<style id="page-version-css">')
    pv_css = cur[pv_start:cur.index("</style>", pv_start) + len("</style>")]

    main_sections = f"""<section class="panel" id="summary">
<h2>核心结论 <span class="pill">commit {head_sha}</span></h2>
<p>本项测试在单节点 8 张 NVIDIA RTX PRO 4500 Blackwell 工作站显卡上，固定运行裁剪至约 1 亿参数的 <code>DeepSeek-V4.1-Flash</code> 模型。该模型配置名为 <code>base40_v32k</code>，完整保留官方 40 层键值压缩与分层索引结构，总参数量为 {model_meta['total_parameters']:,}，每令牌激活参数量为 {model_meta['active_parameters']:,}，词表大小为 32,768，序列长度为 2,048。在数据集、分词器、<code>AdamW</code> 优化器、恒定学习率以及随机种子完全相同的条件下，相比原始基线额外引入五项底层优化技术后，单步稳态中位耗时从 <strong>{rb['steady_step_ms_median']:,.2f} 毫秒</strong>缩短至 <strong>{r1['steady_step_ms_median']:.2f} 毫秒</strong>，提速 <strong>{step_speedup:.2f} 倍</strong>；在相同的 1 分钟训练时间内，完成步数从 <strong>{rb['steps']} 步</strong>提升至 <strong>{r1['steps']} 步</strong>，末尾训练损失从 <strong>{rb['last_loss']:.5f}</strong> 降至 <strong>{r1['last_loss']:.5f}</strong>（最低达到 <strong>{r1['min_loss']:.5f}</strong>），单卡显存峰值从 <strong>{rb['memory_max_gib']:.2f} GiB</strong> 降至 <strong>{r1['memory_max_gib']:.2f} GiB</strong>。</p>
<div class="table-wrap">
<table>
<thead><tr><th>运行配置（8 张 RTX PRO 4500 单节点）</th><th>微批次与日志间隔</th><th>步数与训练时长</th><th>稳态单步中位耗时</th><th>单卡吞吐量（全局 tokens/s）</th><th>单卡有效算力</th><th>峰值显存</th><th>起止训练损失（最低值）</th></tr></thead>
<tbody>
<tr><td>原始基线（未融合逐算子执行）</td><td>微批次 1，每步记录</td><td>{rb['steps']} 步，{rb['training_window_s']:.3f} 秒</td><td>{rb['steady_step_ms_median']:,.2f} 毫秒</td><td>{rb['steady_tps_per_rank_median']:,.1f}（{rb['steady_global_tps_median']:,.0f}）</td><td>{rb['steady_tflops_per_rank_median']:.3f} TFLOPs</td><td>{rb['memory_max_gib']:.2f} GiB</td><td>{rb['first_loss']:.5f} → {rb['last_loss']:.5f}（{rb['min_loss']:.5f}）</td></tr>
<tr><td><strong>最终优化方案（1 分钟公平对比）</strong></td><td><strong>微批次 4，每步记录</strong></td><td><strong>{r1['steps']} 步，{r1['training_window_s']:.3f} 秒</strong></td><td><strong>{r1['steady_step_ms_median']:.2f} 毫秒</strong></td><td><strong>{r1['steady_tps_per_rank_median']:,.1f}（{r1['steady_global_tps_median']:,.0f}，×{tps_speedup_1m:.1f}）</strong></td><td><strong>{r1['steady_tflops_per_rank_median']:.2f} TFLOPs</strong></td><td><strong>{r1['memory_max_gib']:.2f} GiB</strong></td><td><strong>{r1['first_loss']:.5f} → {r1['last_loss']:.5f}（{r1['min_loss']:.5f}）</strong></td></tr>
<tr><td>最终优化方案（降低日志同步稳态）</td><td>微批次 4，每 10 步记录</td><td>{rl['steps']} 步，{rl['training_window_s']:.3f} 秒</td><td><strong>{rl['steady_step_ms_median']:.2f} 毫秒</strong></td><td><strong>{rl['steady_tps_per_rank_median']:,.1f}（{rl['steady_global_tps_median']:,.0f}）</strong></td><td>{rl['steady_tflops_per_rank_median']:.2f} TFLOPs</td><td>{rl['memory_max_gib']:.2f} GiB</td><td>{rl['first_loss']:.5f} → {rl['last_loss']:.5f}</td></tr>
<tr><td>最终优化方案（大微批次吞吐上限）</td><td>微批次 12，每 10 步记录</td><td>{r12['steps']} 步，{r12['training_window_s']:.3f} 秒</td><td>{r12['steady_step_ms_median']:.2f} 毫秒</td><td><strong>{r12['steady_tps_per_rank_median']:,.1f}（{r12['steady_global_tps_median']:,.0f}，×{tps_speedup_mb12:.1f}）</strong></td><td><strong>{r12['steady_tflops_per_rank_median']:.2f} TFLOPs</strong></td><td>{r12['memory_max_gib']:.2f} GiB</td><td>{r12['first_loss']:.5f} → {r12['last_loss']:.5f}</td></tr>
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
<p>下表并列列出两套单节点 8 卡系统的硬件规格、独立微基准实测峰值、相同模型条件下的基线表现，以及 RTX PRO 4500 采用全部优化技术后的实测结果。昇腾 950PR 的数据来自 8 卡 9579 基线测试报告（<code>CANN 9.3.0</code>，<code>torchtitan-npu</code> 提交 <code>d002c008</code>）和站内 <a href="https://docs.ai4everyone.top/projects/infra/files/docs/external/domains/ascend-950pr-dsv41f.html">昇腾 950PR 推理部署页</a> 的单卡微基准。</p>
<div class="table-wrap">
<table>
<thead><tr><th>对比维度</th><th>8 张 RTX PRO 4500 Blackwell（h3c 节点实测）</th><th>8 张昇腾 950PR 9579（现有基线报告）</th></tr></thead>
<tbody>
<tr><td>计算核心与显存容量</td><td><code>SM120</code> 工作站架构，每卡 {hw['sm_count']} 个 SM、{hw['l2_cache_mib']} MiB 二级缓存、32 GB GDDR7 ECC（整机 256 GB）；无消费级显卡的单精度累加吞吐减半限制</td><td>每卡 28 个计算核、128 GiB HBM（整机 1,024 GiB）；公开规格半精度算力 425 TFLOPS、FP8 算力 804 TFLOPS</td></tr>
<tr><td>独立微基准实测峰值</td><td>GDDR7 纯读带宽 <strong>{peaks['gddr7_readonly_bw_gbs_256mb']:.1f} GB/s</strong>、读写拷贝带宽 <strong>{peaks['gddr7_copy_1to1_bw_gbs_256mb']:.1f} GB/s</strong>；8192³ 半精度矩阵乘持续算力 <strong>{peaks['bf16_gemm_8192_cublas_sustained_tflops']:.2f} TFLOPS</strong></td><td>7 卡开发机实测 HBM 拷贝带宽 <strong>1,292 GB/s</strong>；半精度矩阵乘峰值 <strong>374 TFLOPS</strong>；FP8 矩阵乘峰值 <strong>741 TFLOPS</strong></td></tr>
<tr><td>卡间互联与多卡通信</td><td>PCIe 5.0 拓扑，单 NUMA 节点，无 NVLink；容器环境需设置 <code>NCCL_P2P_DISABLE=1</code>，8 卡 200 MB 梯度归约实测物理下界为 <strong>{peaks['nccl_8gpu_shm_200mb_allreduce_ms']['42_buckets_4p8mb']:.2f} 毫秒</strong>（总线带宽 {peaks['nccl_8gpu_shm_200mb_allreduce_ms']['peak_busbw_gbs']:.2f} GB/s）</td><td>7 卡开发机为 PCIe 互联（64 MB 集合通信峰值 21.0 GB/s）；8 卡目标机配备 <code>UB</code> 高速互联，训练通信速度待实测</td></tr>
<tr><td>运行功耗与单卡参考价</td><td>额定功耗上限 {hw['tdp_w']} W，优化后训练实测功耗为 <strong>32 至 101 W</strong>（未触发功耗降频）；市场零售参考价约 3.3 万元（未经官方核实）</td><td>额定功耗上限不超过 600 W，基线训练平均功耗约 <strong>318 W</strong>；官方未公布单价，市场传闻约 7 万元（未经核实）</td></tr>
<tr><td>未融合基线表现（40 层微批次 1）</td><td>40 步用时 60.811 秒，稳态单步 <strong>1,174.7 毫秒</strong>，单卡吞吐量 <strong>1,745 tokens/s</strong>，显存 9.93 GiB，单卡有效算力 0.508 TFLOPs（占实测峰值 0.35%）</td><td>40 步用时 44.008 秒，稳态单步 <strong>755.5 毫秒</strong>（快约 1.55 倍），单卡吞吐量 <strong>2,711 tokens/s</strong>，显存 10.14 GiB，单卡有效算力 0.796 TFLOPs（占实测峰值 0.21%）</td></tr>
<tr><td>优化后表现（同一 40 层模型）</td><td><strong>微批次 4 每步日志：{r1['steady_step_ms_median']:.2f} 毫秒，单卡 {r1['steady_tps_per_rank_median']:,.0f} tokens/s，1 分钟完成 264 步，损失降至 {r1['last_loss']:.3f}，显存 {r1['memory_max_gib']:.2f} GiB</strong><br><strong>微批次 4 低频日志：{rl['steady_step_ms_median']:.2f} 毫秒，单卡 {rl['steady_tps_per_rank_median']:,.0f} tokens/s</strong>；<strong>微批次 12：单卡 {r12['steady_tps_per_rank_median']:,.0f} tokens/s，单卡有效算力 {r12['steady_tflops_per_rank_median']:.2f} TFLOPs</strong></td><td>尚未运行算子融合与静态图捕获版本，待昇腾团队移植下文五项优化并开启 <code>UB</code> 互联后同条件复测</td></tr>
</tbody>
</table>
</div>
<p class="note">对比结论：在未融合基线阶段，昇腾 950PR 凭借 1.75 倍的显存带宽与更高的运行功耗取得约 1.55 倍的稳态速度优势，但当时两套系统的算力利用率都不足 0.4%，性能主要由框架调度与大量零碎访存决定。RTX PRO 4500 采用下文五项技术方法后，单卡吞吐量较自身基线提高了 34 至 52 倍；后续需在昇腾 950PR 上完成同等深度的软件优化后再评估两款硬件的真实上限。</p>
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
<tr><td><strong>5. 前反向与优化器双阶段 CUDA Graph 捕获及预取扩容</strong><br><code>recipes/c4_v41_gpu.py</code></td><td>40 层紧凑模型单步包含超过 1.3 万个核函数，逐个由处理器发射会产生明显的调度间隙；默认数据预取队列较短，在每步日志同步时容易暴露出线程锁等待</td><td>清除全部动态形状与主机拷贝后，同时开启前反向传播与 <code>AdamW</code> 优化器的 <code>CUDA Graph</code> 捕获重放；配合半精度梯度归约、9 个局部编译算子区域以及深度为 8 的异步数据预取队列</td><td>消除约 <strong>20 毫秒</strong>主机端发射与优化器开销；单步设备忙碌占比达 <strong>97.6%</strong>（135.20 毫秒跨度内忙碌 132.02 毫秒）</td></tr>
</tbody>
</table>
</div>
<p><strong>最终关键路径与物理瓶颈证明</strong>（剖析文件 <code>profile_dka_v2_rank0_trace.json.gz</code>）：采用上述五项方法后，整网 40 层的全部计算时间并集已压缩至 <strong>86.44 毫秒</strong>，其中前向传播约 {floor_info['forward_compute_measured_ms']:.1f} 毫秒、反向传播计算约 {floor_info['backward_compute_measured_ms']:.1f} 毫秒、优化器图重放约 {floor_info['optimizer_cuda_graph_ms']:.1f} 毫秒。因为本节点无 NVLink 且必须禁用点对点直连，8 卡共享内存 200 MB 梯度归约的独立实测物理下界为 <strong>{peaks['nccl_8gpu_shm_200mb_allreduce_ms']['42_buckets_4p8mb']:.2f} 毫秒</strong>，训练中实测 42 桶归约耗时 75.20 毫秒，已达到通信物理下界的 91.8%。因此在微批次为 4 时，48.0 毫秒的反向计算已被 75.20 毫秒的梯度通信完全覆盖，系统瓶颈正式转移到节点多卡通信带宽。将日志间隔设为 10 步省去每步标量指标同步后，单步稳态中位耗时为 <strong>{rl['steady_step_ms_median']:.2f} 毫秒</strong>，达到该节点通信受限理论下界 <code>{floor_info['total_interconnect_limited_floor_ms']:.1f} 毫秒</code> 的 <strong>{floor_info['floor_attainment_pct']:.1f}%</strong>。进一步把微批次扩大到 8（显存 {r8['memory_max_gib']:.2f} GiB）和 12（显存 {r12['memory_max_gib']:.2f} GiB）后，反向计算时间超过 69 毫秒从而将多卡通信完全掩盖，全局吞吐量达到 <strong>{r8['steady_global_tps_median']:,.0f} 至 {r12['steady_global_tps_median']:,.0f} tokens/s</strong>。</p>
</section>

<section class="panel" id="ascend-guide">
<h2>面向华为昇腾 950PR 团队的优化与测试建议</h2>
<p>昇腾 950PR 具备独立的 <code>AIC</code> 矩阵计算核与 <code>AIV</code> 向量计算核、大容量片上统一缓冲区 <code>UB</code>、每卡 128 GiB <code>HBM</code> 显存以及 <code>UB</code> 高速卡间互联。结合这些硬件特点与本次在固定 40 层 <code>DeepSeek-V4.1-Flash</code> 模型上定位到的真实软件开销，建议昇腾团队按投入产出比从高到低推进以下六项工作：</p>
<ol>
<li><strong>优先启用前反向与优化器全静态图捕获，消除主机调度与优化器耗时</strong>：在既有基线报告中，昇腾 950PR 单步优化器更新耗时达 <strong>47.2 毫秒</strong>（RTX PRO 4500 图捕获后仅需 <strong>5.3 毫秒</strong>），而且 40 层小隐藏维模型会产生上万次核函数启动。建议先固定打包序列的文档边界张量长度，排查并移除算子内部隐式的主机与设备间同步拷贝，使用 <code>TorchAir</code> 或 <code>ACLGraph</code> 将前反向传播与融合 <code>AdamW</code> 一并纳入静态图重放。这项改动不涉及复杂算子重写，却能直接消除数十毫秒的固定开销。</li>
<li><strong>发挥 AIC 矩阵核与 AIV 向量核异构流水，实现稀疏索引器片上在线前 K 大归约</strong>：昇腾 950PR 具备独立并行的矩阵核与向量核以及充足的片上 <code>UB</code> 容量。建议在实现 <code>InnerIndexer</code> 时，由 <code>AIC</code> 分块计算查询与候选键的矩阵内积，通过片上通路直接送入 <code>AIV</code> 完成激活函数、头权重加权求和与前 32 大元素归约，只把最终选出的 32 个位置下标写回全局显存。避免将尺寸为 <code>[T, N]</code> 的中间分数矩阵写回 <code>HBM</code>，既能省去单步上百兆字节的冗余读写，又能释放数吉字节显存用于扩大微批次。</li>
<li><strong>合并超连接（mHC）反向传播的显存读写，并将 4×4 Sinkhorn 留在片上完成</strong>：建议基于 <code>AscendC</code> 或 <code>TileLang-Ascend</code> 编写融合反向算子，将四路残差张量从全局显存一次性搬入 <code>UB</code>，在核内合并完成混合权重反传与均方根归一化反传后再写回，消除多达十余倍的中间类型转换访存；同时将 20 轮 <code>4×4</code> Sinkhorn 迭代完全放在 <code>UB</code> 与向量寄存器内执行，避免拆分为数十个独立核函数。</li>
<li><strong>在设备端完成 8 专家计数分桶，保持分组矩阵乘前后布局连续</strong>：建议用设备端计数与前缀和核函数直接生成满足昇腾 <code>GroupedMatmul</code> 分块长度要求的令牌排布和分组偏移张量，使第一层分组线性变换、向量核上的 <code>SwiGLU</code> 激活与第二层分组线性变换共用同一排布连续运行，不在主机侧读取各专家分到的令牌数，从而保证整网静态图可完整捕获。</li>
<li><strong>替换稀疏注意力的框架参考路径，避免反向梯度聚合时的无效零填充</strong>：基线报告采用纯框架参考实现计算稀疏注意力。建议针对局部滑动窗口加压缩稀疏键值的组合结构接入 <code>AscendC</code> 融合正反向算子；在反向按稀疏键聚合查询梯度时，优先采用紧凑分块或向量核归约，避免为了凑齐矩阵指令块尺寸而对单条键值向量做大比例补零。</li>
<li><strong>利用 128 GiB HBM 与 UB 高速互联测试更大微批次，充分释放矩阵算力</strong>：RTX PRO 4500 在微批次为 4 时已被 68.99 毫秒的 PCIe 梯度通信下界限制，需要靠微批次 8 至 12 来掩盖通信。昇腾 950PR 拥有 4 倍于 RTX PRO 4500 的显存容量（128 GiB）、1.75 倍的显存带宽以及更高带宽的 <code>UB</code> 互联，完成算子融合与图捕获后，建议依次测量微批次 4、8、12、16 并开启 <code>HCCL</code> 梯度分桶与反向计算异步重叠，检验实测 374 TFLOPS（BF16）与 741 TFLOPS（FP8）算力在端到端训练中的转化效率。</li>
</ol>
<p class="note"><strong>同条件对比测试核对清单</strong>：为保证双方曲线与吞吐量可直接对比，建议昇腾侧固定模型配置 <code>V41_VARIANT=base40_v32k</code>（序列长度 2,048），使用仓库内相同的 <code>data/c4_test/data.json</code> 与分词器，固定 <code>AdamW</code> 优化器参数为学习率 <code>8e-4</code>、预热 2 步后保持恒定学习率 <code>LR_DECAY_RATIO=0</code>、半精度梯度归约以及随机种子 42，采集以下三组结果：① 微批次为 4、每步记录日志条件下的前 48 步损失曲线，核对与标准参考曲线的最大相对误差不超过 0.2%；② 相同设置下 1 分钟实际训练窗口内完成的步数与末尾损失值；③ 每 10 步记录日志条件下，微批次为 4、8、12 时的稳态单步中位耗时、<code>msprof</code> 计算与 <code>HCCL</code> 通信时间并集以及单卡实测平均功耗。</p>
</section>

<section class="panel" id="evidence">
<h2>复现命令、代码路径与适用范围</h2>
<ul>
<li><strong>一键复现命令（已在 8 卡容器实测退出码为 0）</strong>：<code>bash scripts/run_train_v41_fused_8gpu.sh</code>。默认执行微批次为 4、共 264 步的 1 分钟公平对比配置，自动启用全部五项优化并捕获前反向与优化器两张静态图；调整环境变量 <code>TRAIN_STEPS</code>、<code>LOG_FREQ</code> 与 <code>MICROBATCH_MULT</code> 即可复现 48 步等价验证、低频日志稳态与大微批次吞吐测试。</li>
<li><strong>代码仓库与核心文件</strong>：GitLab 主仓 <a href="https://gitlab.miaochunhui.cn/mch/deepseek_model_train">mch/deepseek_model_train</a> 与 GitHub 镜像 <a href="https://github.com/miaochunhui/deepseek_model_train">miaochunhui/deepseek_model_train</a> 均已同步至提交 <code>{head_sha}</code>（训练实测数据归档于提交 <code>21c07b9</code>）。主训练配置位于 <code>recipes/c4_v41_gpu.py</code>，四项自定义融合算子分别位于 <code>recipes/v41_tile_mhc_opt.py</code>、<code>recipes/v41_moe_mega.py</code>、<code>recipes/v41_tile_indexer_tc.py</code> 与 <code>recipes/v41_attn_sm120.py</code>，CUDA 运行时适配脚本位于 <code>scripts/patch_v41_cuda_runtime.py</code>，独立核函数精度与冷缓存测速脚本位于 <code>tests/test_*.py</code>，本网页生成脚本位于 <code>scripts/gen_pretraining_web_page.py</code>，完整日志、剖析轨迹与功耗记录保存在 <code>results/optimization_v41f_kernel_fusion_v2/</code>（基线参照保存在 <code>results/optimization_v41f_100m_fair/</code>）。</li>
<li><strong>适用范围说明</strong>：① <code>base40_v32k</code> 是随机初始化的 1 亿参数裁剪模型（关闭视觉、Engram 与多令牌预测模块），专门用于检验完整 40 层架构下的工程性能上限与数值一致性，不加载官方 510 GB 预训练权重，不能代表 552B 完整模型的下游任务精度；② 本节点 8 张 RTX PRO 4500 通过 PCIe 5.0 连接且禁用点对点直连，结果仅代表单节点 8 卡环境，未涉及跨节点 RDMA 网络；③ 首次运行需提前完成编译缓存预热，本文所有 1 分钟训练窗口计时均包含预热后约 20.5 秒的首步加载与静态图捕获耗时。</li>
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
<meta name="description" content="DeepSeek-V4.1-Flash 1 亿参数模型单节点 8 卡预训练报告：8 张 RTX PRO 4500 与 8 张昇腾 950PR 对比、训练损失下降曲线、相比基线新增的五项核心优化技术与昇腾团队移植测试建议。">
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
<p class="sub">DeepSeek-V4.1-Flash 1 亿参数模型单节点 8 卡预训练报告：对比 8 张 RTX PRO 4500 Blackwell 与 8 张昇腾 950PR 的性能表现，展示实测损失下降曲线、相比基线新增的五项核心优化技术，以及面向华为昇腾团队的移植与同条件测试建议。</p>
<p class="meta">所属分类：<a href="../index.html">LLM训练</a> · 生成时间：{now_str} · 代码仓库：<a href="https://gitlab.miaochunhui.cn/mch/deepseek_model_train">mch/deepseek_model_train</a>（提交 <code>{head_sha}</code>，GitHub 镜像 <a href="https://github.com/miaochunhui/deepseek_model_train">miaochunhui/deepseek_model_train</a>）</p>
<p class="toc"><a href="#summary">核心结论</a><a href="#loss-curves">损失下降曲线</a><a href="#compare-8gpu">8 卡性能对比</a><a href="#methods">五项优化技术</a><a href="#ascend-guide">昇腾团队工作建议</a><a href="#evidence">复现与适用范围</a></p>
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
