#!/usr/bin/env python3
"""Derive verified MFU, TCU, GDDR7/L2/NCCL bandwidth utilization, and Roofline
bottleneck metrics for DeepSeek-V4.1-Flash base40_v32k from archived artifacts.

Inputs (all checked into results/):
  - results/optimization_v41f_kernel_fusion_v2/profile_dka_v2_rank0_trace.json.gz
  - results/optimization_v41f_100m_fair/profile_opt_mb4_rank0_trace.json.gz
  - results/optimization_v41f_kernel_fusion/profile_cuda_graph_dense_dg_rank0_trace.json.gz
  - results/optimization_v41f_kernel_fusion_v2/hardware_sol_rtx4500.json
  - results/optimization_v41f_kernel_fusion_v2/job_config_dka_v2_1min.json
  - results/optimization_v41f_kernel_fusion_v2/summary_dka_v2_*.json
  - results/optimization_v41f_100m_fair/summary_base_ref_mb1.json, summary_opt_compile_mb4.json
  - results/optimization_v41f_kernel_fusion/summary_final_fused_1min.json
  - results/optimization_v41f_100m_opt/summary_topk6.json, summary_topk8.json
  - results/optimization_v41f_kernel_fusion_v2/verify_*.log

Output:
  - results/optimization_v41f_kernel_fusion_v2/hw_metrics_analysis.json
"""

from __future__ import annotations

import argparse
import datetime
import gzip
import json
import re
from collections import defaultdict
from pathlib import Path


def merge_intervals(intervals: list[tuple[float, float]]) -> float:
    if not intervals:
        return 0.0
    intervals = sorted(intervals)
    total = 0.0
    cur_s, cur_e = intervals[0]
    for s, e in intervals[1:]:
        if s <= cur_e:
            if e > cur_e:
                cur_e = e
        else:
            total += cur_e - cur_s
            cur_s, cur_e = s, e
    return total + (cur_e - cur_s)


def classify_dka_v2_op(name: str, cat: str) -> tuple[str, str, bool]:
    """Exact zero-unclassified taxonomy verified against recipes/v41_*.py."""
    n = name.lower()
    if cat in ("gpu_memcpy", "gpu_memset"):
        return ("mem_copy", "显存拷贝与清零", False)
    if "nccl" in n:
        if "u64" in n or "u32" in n:
            return ("nccl_sync", "NCCL 标量日志同步", False)
        return ("nccl_grad", "NCCL 梯度归约", False)
    if "fusedadam" in n or ("multi_tensor_apply" in n and "adam" in n):
        return ("optim_adamw", "AdamW 优化器", False)

    # Core Tensor Core kernels
    if "deep_gemm::" in n or "k_grouped_bf16_tn_sm120" in n:
        return ("tc_moe_gemm", "MoE 分组矩阵乘（SM120 TC）", True)
    if "splitkreduce" in n:
        return ("dense_splitk", "稠密矩阵乘 SplitK 归约", False)
    if any(k in n for k in ("cutlass", "cublas", "gemm", "nvjet", "xmma")):
        if "simt" in n or "gemv" in n:
            return ("dense_simt", "稠密矩阵乘（SIMT）", False)
        return ("tc_dense_gemm", "稠密投影与词表输出（SM80 TC）", True)
    if any(
        k in n
        for k in (
            "_fwd_local_tma_exp2_kernel",
            "_fwd_sparse_tc_kernel",
            "_bwd_sparse_tc_packed_kernel",
            "_bwd_sparse_tc_h16_kernel",
            "_bwd_dq_local_tma_exp2_kernel",
            "_bwd_dlocal_kv_tma_delta_exp2_kernel",
        )
    ):
        return ("tc_attn", "稀疏注意力核心（SM120 TC）", True)
    if "indexer_full_sm120_kernel" in n or "indexer_reindex_sm120_kernel" in n:
        return ("tc_indexer", "稀疏索引器选键（SM120 TC）", True)

    # Bandwidth-bound TF32 Tensor Core kernels (mHC HcPre tl.dot)
    if "_hcpre_prenorm_apply_fwd_kernel" in n or "_hcpre_dx_dfn_apply_bwd_kernel" in n:
        return ("tc_mhc_mem", "mHC HcPre 融合核（TF32 TC，带宽受限）", True)

    # Non-TC compute and memory-bound kernels
    if any(k in n for k in ("mhc_post", "_hcpre_", "sinkhorn", "_fused_bwd_epilogue_reduce")):
        return ("nontc_mhc", "mHC Post 与寄存器 Sinkhorn", False)
    if any(k in n for k in ("v41_moe_mega::", "moe_topk_gate", "moe_")):
        return ("nontc_moe", "MoE 计数分桶、SwiGLU 与门控", False)
    if any(
        k in n
        for k in (
            "_edge_dk_reduce",
            "_reduce_hot_only",
            "_sum_heads_bhsd",
            "_sink_grad_only",
            "_index_query_map",
            "_compute_delta",
            "_dsparse_csr_fma",
            "radix_sort",
            "histogram",
        )
    ):
        return ("nontc_attn", "稀疏注意力 CSR 归约与索引排序", False)
    if any(
        k in n
        for k in (
            "_teacher_kernel",
            "student_fwd_sm120",
            "student_bwd_sm120",
            "selection_params_kernel",
            "softmax_warp_forward",
            "softmax_warp_backward",
        )
    ):
        return ("nontc_indexer", "稀疏索引器蒸馏与辅助核", False)
    if any(k in n for k in ("layer_norm", "gammabetabackward", "rms_norm")):
        return ("nontc_norm", "RMSNorm 与层归一化", False)
    if "triton_" in n:
        if "log_softmax" in n or "nll_loss" in n:
            return ("nontc_ce", "32k 词表 CrossEntropy 损失", False)
        return ("nontc_triton_local", "Triton 局部编译算子区", False)
    if "memcpy" in n or "memset" in n:
        return ("mem_copy", "显存拷贝与清零", False)
    if "converting_copy" in n:
        return ("nontc_cast", "FSDP2 FP32 与 BF16 类型转换", False)
    if "multi_tensor_apply" in n:
        return ("optim_gradnorm", "梯度范数计算与裁剪", False)
    return ("nontc_aten_elem", "ATen 逐元素、残差加与归约", False)


def summarize_trace_stage(trace_path: Path) -> dict:
    with gzip.open(trace_path, "rt", encoding="utf-8") as f:
        events = json.load(f)["traceEvents"]
    gpu_ops = [
        e
        for e in events
        if e.get("ph") == "X" and e.get("cat") in ("kernel", "gpu_memcpy", "gpu_memset")
    ]
    kernels_only = [e for e in gpu_ops if e.get("cat") == "kernel"]
    t0 = min(e["ts"] for e in gpu_ops)
    t1 = max(e["ts"] + e["dur"] for e in gpu_ops)
    span_ms = (t1 - t0) / 1000.0
    busy_ms = merge_intervals([(e["ts"], e["ts"] + e["dur"]) for e in gpu_ops]) / 1000.0

    tk0 = min(e["ts"] for e in kernels_only)
    tk1 = max(e["ts"] + e["dur"] for e in kernels_only)
    k_span_ms = (tk1 - tk0) / 1000.0
    k_busy_ms = merge_intervals([(e["ts"], e["ts"] + e["dur"]) for e in kernels_only]) / 1000.0

    comp_iv = [(e["ts"], e["ts"] + e["dur"]) for e in gpu_ops if "nccl" not in e["name"].lower()]
    nccl_iv = [(e["ts"], e["ts"] + e["dur"]) for e in gpu_ops if "nccl" in e["name"].lower()]
    comp_u = merge_intervals(comp_iv) / 1000.0
    nccl_u = merge_intervals(nccl_iv) / 1000.0
    overlap_ms = comp_u + nccl_u - busy_ms
    exposed_nccl_ms = busy_ms - comp_u

    def is_tc_generic(name: str) -> bool:
        n = name.lower()
        if "simt" in n or "gemv" in n or "splitkreduce" in n:
            return False
        return any(
            k in n
            for k in (
                "deep_gemm::",
                "k_grouped_bf16_tn_sm120",
                "cutlass",
                "cublas",
                "nvjet",
                "xmma",
                "_fwd_local_tma",
                "_fwd_sparse_tc",
                "_bwd_sparse_tc",
                "_bwd_dq_local_tma",
                "_bwd_dlocal_kv_tma",
                "_gather_attn_fwd",
                "_gather_attn_bwd_dq",
                "_gather_attn_bwd_dlocal_kv",
                "_gather_attn_bwd_dsparse_kv",
                "indexer_full_sm120",
                "indexer_reindex_sm120",
                "_hcpre_prenorm_apply_fwd",
                "_hcpre_dx_dfn_apply_bwd",
                "tf32_hc_prenorm",
            )
        )

    tc_u = merge_intervals([(e["ts"], e["ts"] + e["dur"]) for e in gpu_ops if is_tc_generic(e["name"])]) / 1000.0
    return {
        "gpu_ops": len(gpu_ops),
        "kernels_only": len(kernels_only),
        "span_ms": round(span_ms, 3),
        "busy_ms": round(busy_ms, 3),
        "busy_pct": round(busy_ms / span_ms * 100.0, 2),
        "kernel_span_ms": round(k_span_ms, 3),
        "kernel_busy_ms": round(k_busy_ms, 3),
        "kernel_busy_pct": round(k_busy_ms / k_span_ms * 100.0, 2),
        "compute_union_ms": round(comp_u, 3),
        "nccl_union_ms": round(nccl_u, 3),
        "overlap_ms": round(overlap_ms, 3),
        "exposed_nccl_ms": round(exposed_nccl_ms, 3),
        "tc_all_union_ms": round(tc_u, 3),
        "tc_all_pct_compute": round(tc_u / comp_u * 100.0, 1),
        "tc_all_pct_span": round(tc_u / span_ms * 100.0, 1),
    }


def parse_logged_flops_per_token(summary_path: Path) -> float:
    d = json.loads(summary_path.read_text(encoding="utf-8"))
    rows = [r for r in d.get("logged_metric_rows", []) if r.get("step", 0) >= 10 and r.get("tps", 0) > 0]
    ratios = [r["tflops"] * 1e12 / r["tps"] for r in rows]
    ratios.sort()
    return ratios[len(ratios) // 2]


def analyze_repo(repo: Path) -> dict:
    hw = json.loads((repo / "results/optimization_v41f_kernel_fusion_v2/hardware_sol_rtx4500.json").read_text(encoding="utf-8"))
    cfg = json.loads((repo / "results/optimization_v41f_kernel_fusion_v2/job_config_dka_v2_1min.json").read_text(encoding="utf-8"))

    base_sum = json.loads((repo / "results/optimization_v41f_100m_fair/summary_base_ref_mb1.json").read_text(encoding="utf-8"))
    v8_sum = json.loads((repo / "results/optimization_v41f_100m_fair/summary_opt_compile_mb4.json").read_text(encoding="utf-8"))
    v9_sum = json.loads((repo / "results/optimization_v41f_kernel_fusion/summary_final_fused_1min.json").read_text(encoding="utf-8"))
    dka_1m = json.loads((repo / "results/optimization_v41f_kernel_fusion_v2/summary_dka_v2_1min_mb4.json").read_text(encoding="utf-8"))
    dka_lf10 = json.loads((repo / "results/optimization_v41f_kernel_fusion_v2/summary_dka_v2_log10_mb4.json").read_text(encoding="utf-8"))
    dka_mb8 = json.loads((repo / "results/optimization_v41f_kernel_fusion_v2/summary_dka_v2_mb8_log10.json").read_text(encoding="utf-8"))
    dka_mb12 = json.loads((repo / "results/optimization_v41f_kernel_fusion_v2/summary_dka_v2_mb12_log10.json").read_text(encoding="utf-8"))
    w6_sum = json.loads((repo / "results/optimization_v41f_100m_opt/summary_topk6.json").read_text(encoding="utf-8"))
    w8_sum = json.loads((repo / "results/optimization_v41f_100m_opt/summary_topk8.json").read_text(encoding="utf-8"))

    peaks = hw["measured_peaks"]
    tf_sust = peaks["bf16_gemm_8192_cublas_sustained_tflops"]  # 144.03
    tf_2407 = peaks["bf16_fp32acc_theoretical_2407mhz_tflops"]  # 202.11
    tf_2790 = peaks["bf16_fp32acc_theoretical_2790mhz_tflops"]  # 234.27
    bw_copy = peaks["gddr7_copy_1to1_bw_gbs_256mb"]             # 703.4
    bw_read = peaks["gddr7_readonly_bw_gbs_256mb"]              # 736.7
    bw_spec = 896.0
    l2_scatter_bw = 3743.0  # verified from tests/test_attn_optim.py

    n_total = dka_1m["model"]["total_parameters"]    # 99,867,024
    n_active = dka_1m["model"]["active_parameters"]  # 44,292,496
    flops_6n_per_tok = 6.0 * n_active
    flops_tt_per_tok = parse_logged_flops_per_token(repo / "results/optimization_v41f_kernel_fusion_v2/summary_dka_v2_1min_mb4.json")

    # Verify exact active parameter accounting from job_config_dka_v2_1min.json
    m_cfg = cfg["model"]
    assert m_cfg["n_layers"] == 40 and m_cfg["dim"] == 256 and m_cfg["vocab_size"] == 32768
    lm_head_params = 256 * 32768
    routed_act_params = 40 * 2 * (256 * 512 + 256 * 256)
    mhc_fn_params = 80 * 1024 * 24
    dense_layer_specs = [
        ("wo_b", 40, 512, 256),
        ("wo_a_batched", 160, 64, 128),
        ("wq_a", 40, 256, 128),
        ("wq_b", 40, 128, 256),
        ("wkv", 40, 256, 64),
        ("shared_w13", 40, 256, 512),
        ("shared_w2", 40, 256, 256),
        ("router_gate", 40, 256, 8),
        ("idx_wq_b", 8, 128, 256),
        ("idx_weights", 8, 256, 8),
        ("idx_wk", 4, 64, 32),
        ("cmp_wkv", 4, 256, 64),
        ("cmp_wgate", 3, 256, 64),
    ]
    dense_layer_params = sum(cnt * k * n for _, cnt, k, n in dense_layer_specs)
    non_matmul_active_params = 80 * (3 + 24) + (40 * (256 + 256 + 128 + 64) + 4 * 64 + 4 * 32 + 256) + 40 * 4
    assert lm_head_params + routed_act_params + mhc_fn_params + dense_layer_params + non_matmul_active_params == n_active

    # 1. MFU table across runs
    def build_mfu_row(key: str, label: str, step_ms: float, tps: float, mb: int, mem_gib: float,
                      f_6n: float = flops_6n_per_tok, f_tt: float | None = None,
                      peak_sust: float = tf_sust, peak_nom: float = tf_2407, peak_boost: float = tf_2790) -> dict:
        tf_6n = tps * f_6n / 1e12
        tf_tt = (tps * f_tt / 1e12) if f_tt is not None else None
        return {
            "key": key,
            "label": label,
            "microbatch": mb,
            "step_ms": round(step_ms, 2),
            "tps_per_rank": round(tps, 1),
            "global_tps": round(tps * 8, 0),
            "mem_gib": round(mem_gib, 2),
            "tflops_6n": round(tf_6n, 3),
            "tflops_tt": round(tf_tt, 3) if tf_tt is not None else None,
            "mfu_6n_sust_pct": round(tf_6n / peak_sust * 100.0, 2),
            "mfu_6n_nom_pct": round(tf_6n / peak_nom * 100.0, 2),
            "mfu_6n_boost_pct": round(tf_6n / peak_boost * 100.0, 2),
            "mfu_tt_sust_pct": round(tf_tt / peak_sust * 100.0, 2) if tf_tt is not None else None,
            "mfu_tt_nom_pct": round(tf_tt / peak_nom * 100.0, 2) if tf_tt is not None else None,
            "mfu_tt_boost_pct": round(tf_tt / peak_boost * 100.0, 2) if tf_tt is not None else None,
            "mfu_tt_a100_log_pct": round(tf_tt / 312.0 * 100.0, 2) if tf_tt is not None else None,
        }

    mfu_rows = [
        build_mfu_row("base_mb1", "原始基线（MB=1，每步日志）",
                      base_sum["run"]["steady_step_ms_median"], base_sum["run"]["steady_tps_per_rank_median"],
                      1, base_sum["run"]["memory_max_gib"], flops_6n_per_tok, flops_tt_per_tok),
        build_mfu_row("v8_mb4", "局部编译版（MB=4，每步日志）",
                      v8_sum["run"]["steady_step_ms_median"], v8_sum["run"]["steady_tps_per_rank_median"],
                      4, v8_sum["run"]["memory_max_gib"], flops_6n_per_tok, flops_tt_per_tok),
        build_mfu_row("v9_mb4", "融合加稠密专家版（MB=4，每步日志）",
                      v9_sum["run"]["steady_step_ms_median"], v9_sum["run"]["steady_tps_per_rank_median"],
                      4, v9_sum["run"]["memory_max_gib"], flops_6n_per_tok, flops_tt_per_tok),
        build_mfu_row("dka_1m_mb4", "最终优化方案（MB=4，每步日志）",
                      dka_1m["run"]["steady_step_ms_median"], dka_1m["run"]["steady_tps_per_rank_median"],
                      4, dka_1m["run"]["memory_max_gib"], flops_6n_per_tok, flops_tt_per_tok),
        build_mfu_row("dka_lf10_mb4", "最终优化方案（MB=4，每 10 步日志）",
                      dka_lf10["run"]["steady_step_ms_median"], dka_lf10["run"]["steady_tps_per_rank_median"],
                      4, dka_lf10["run"]["memory_max_gib"], flops_6n_per_tok, flops_tt_per_tok),
        build_mfu_row("dka_mb8", "最终优化方案（MB=8，每 10 步日志）",
                      dka_mb8["run"]["steady_step_ms_median"], dka_mb8["run"]["steady_tps_per_rank_median"],
                      8, dka_mb8["run"]["memory_max_gib"], flops_6n_per_tok, flops_tt_per_tok),
        build_mfu_row("dka_mb12", "最终优化方案（MB=12，每 10 步日志）",
                      dka_mb12["run"]["steady_step_ms_median"], dka_mb12["run"]["steady_tps_per_rank_median"],
                      12, dka_mb12["run"]["memory_max_gib"], flops_6n_per_tok, flops_tt_per_tok),
    ]

    # Reference rows (wide4_topk6/8 and Ascend 950PR baseline)
    wide_refs = [
        {
            "key": "wide4_topk6",
            "label": "同 1 亿参数宽浅模型对照（4 层 D=1024，topk=6，MB=12）",
            "step_ms": round(w6_sum["run"]["steady_step_ms_median"], 2),
            "tps_per_rank": round(w6_sum["run"]["steady_tps_per_rank_median"], 1),
            "tflops_6n": round(w6_sum["run"]["steady_tflops_median"], 2),
            "mfu_6n_sust_pct": round(w6_sum["run"]["steady_tflops_median"] / tf_sust * 100.0, 2),
            "mfu_6n_nom_pct": round(w6_sum["run"]["steady_tflops_median"] / tf_2407 * 100.0, 2),
            "mfu_6n_boost_pct": round(w6_sum["run"]["steady_tflops_median"] / tf_2790 * 100.0, 2),
            "mem_gib": round(w6_sum["run"]["memory_max_gib_per_gpu"], 2),
            "gemm_ai_max": round(1024 * 1536 / (1024 + 1536), 1),
        },
        {
            "key": "wide4_topk8",
            "label": "同 1 亿参数宽浅模型对照（4 层 D=1024，topk=8，MB=12）",
            "step_ms": round(w8_sum["run"]["steady_step_ms_median"], 2),
            "tps_per_rank": round(w8_sum["run"]["steady_tps_per_rank_median"], 1),
            "tflops_6n": round(w8_sum["run"]["steady_tflops_median"], 2),
            "mfu_6n_sust_pct": round(w8_sum["run"]["steady_tflops_median"] / tf_sust * 100.0, 2),
            "mfu_6n_nom_pct": round(w8_sum["run"]["steady_tflops_median"] / tf_2407 * 100.0, 2),
            "mfu_6n_boost_pct": round(w8_sum["run"]["steady_tflops_median"] / tf_2790 * 100.0, 2),
            "mem_gib": round(w8_sum["run"]["memory_max_gib_per_gpu"], 2),
            "gemm_ai_max": round(1024 * 1536 / (1024 + 1536), 1),
        },
    ]

    # 2. Detailed Kineto trace audit for DKA v2 (MB=4)
    trace_v2_path = repo / "results/optimization_v41f_kernel_fusion_v2/profile_dka_v2_rank0_trace.json.gz"
    with gzip.open(trace_v2_path, "rt", encoding="utf-8") as f:
        events = json.load(f)["traceEvents"]
    all_gpu = [e for e in events if e.get("ph") == "X" and e.get("cat") in ("kernel", "gpu_memcpy", "gpu_memset")]
    t0 = min(e["ts"] for e in all_gpu)
    t1 = max(e["ts"] + e["dur"] for e in all_gpu)
    span_ms = (t1 - t0) / 1000.0
    busy_ms = merge_intervals([(e["ts"], e["ts"] + e["dur"]) for e in all_gpu]) / 1000.0

    comp_evs = [e for e in all_gpu if "nccl" not in e["name"].lower()]
    nccl_evs = [e for e in all_gpu if "nccl" in e["name"].lower()]
    comp_u = merge_intervals([(e["ts"], e["ts"] + e["dur"]) for e in comp_evs]) / 1000.0
    comp_s = sum(e["dur"] for e in comp_evs) / 1000.0
    nccl_u = merge_intervals([(e["ts"], e["ts"] + e["dur"]) for e in nccl_evs]) / 1000.0

    # Phase boundaries
    ce_evs = [e for e in all_gpu if "log_softmax" in e["name"].lower()]
    ce_end = max(e["ts"] + e["dur"] for e in ce_evs)
    opt_evs = [e for e in all_gpu if e["tid"] == 207]
    opt_start = min(e["ts"] for e in opt_evs)
    fwd_u = merge_intervals([(e["ts"], e["ts"] + e["dur"]) for e in comp_evs if e["ts"] < ce_end]) / 1000.0
    bwd_u = merge_intervals([(e["ts"], e["ts"] + e["dur"]) for e in comp_evs if ce_end <= e["ts"] < opt_start]) / 1000.0
    opt_u = merge_intervals([(e["ts"], e["ts"] + e["dur"]) for e in comp_evs if e["ts"] >= opt_start]) / 1000.0

    # Detailed subsystem breakdown
    by_key = defaultdict(lambda: {"label": "", "is_tc": False, "calls": 0, "sum_us": 0.0, "ivs": []})
    tc_core_ivs, tc_all_ivs, nontc_comp_ivs = [], [], []
    lmhead_ms, layer_dense_ms = 0.0, 0.0
    lmhead_calls, layer_dense_calls = 0, 0
    sm80_gemm_calls, sm80_gemm_ms = 0, 0.0
    nccl_bf16_ms, nccl_u64_ms = 0.0, 0.0
    nccl_bf16_ivs = []

    for e in all_gpu:
        key, label, is_tc = classify_dka_v2_op(e["name"], e.get("cat", ""))
        iv = (e["ts"], e["ts"] + e["dur"])
        row = by_key[key]
        row["label"] = label
        row["is_tc"] = is_tc
        row["calls"] += 1
        row["sum_us"] += e["dur"]
        row["ivs"].append(iv)

        if is_tc:
            tc_all_ivs.append(iv)
            if key != "tc_mhc_mem":
                tc_core_ivs.append(iv)
        elif key not in ("nccl_grad", "nccl_sync"):
            nontc_comp_ivs.append(iv)

        if key == "tc_dense_gemm":
            if "cutlass_80" in e["name"].lower():
                sm80_gemm_calls += 1
                sm80_gemm_ms += e["dur"] / 1000.0
            if e["dur"] > 300.0:
                lmhead_calls += 1
                lmhead_ms += e["dur"] / 1000.0
            else:
                layer_dense_calls += 1
                layer_dense_ms += e["dur"] / 1000.0

        nl = e["name"].lower()
        if "allreduce_sum_bf16" in nl:
            nccl_bf16_ms += e["dur"] / 1000.0
            nccl_bf16_ivs.append(iv)
        elif "allreduce_sum_u64" in nl:
            nccl_u64_ms += e["dur"] / 1000.0

    # Check k_grouped overlap & slowdown under NCCL contention
    kgrp = [e for e in all_gpu if "k_grouped_bf16_tn_sm120" in e["name"]]
    kgrp_ov = sum(1 for e in kgrp if any(not (e["ts"] + e["dur"] <= ns or e["ts"] >= ne) for ns, ne in nccl_bf16_ivs))
    kgrp_128_mean = sum(e["dur"] for e in kgrp if "128, 128" in e["name"]) / 40.0
    kgrp_64_mean = sum(e["dur"] for e in kgrp if "64, 64" in e["name"]) / 40.0
    kgrp_standalone_us = 38.240 + 25.984  # verified from verify_moe_mega.log
    kgrp_fullstep_us = kgrp_128_mean + kgrp_64_mean
    kgrp_extra_ms = (kgrp_fullstep_us - kgrp_standalone_us) * 40.0 / 1000.0

    tc_core_u = merge_intervals(tc_core_ivs) / 1000.0
    tc_core_s = sum(b - a for a, b in tc_core_ivs) / 1000.0
    tc_all_u = merge_intervals(tc_all_ivs) / 1000.0
    tc_all_s = sum(b - a for a, b in tc_all_ivs) / 1000.0
    nontc_u = merge_intervals(nontc_comp_ivs) / 1000.0
    lf10_step_ms = dka_lf10["run"]["steady_step_ms_median"]

    # Exact MB=4 (T=8192) per-module FLOPs & TCU
    T = 8192
    moe_gflop = 40 * 19.3274
    lmhead_gflop = 6 * T * lm_head_params / 1e9
    dense_layer_gflop = 6 * T * dense_layer_params / 1e9
    mhc_gflop = 6 * T * mhc_fn_params / 1e9
    attn_gflop = 38 * (1.342 + 3.210) + 2 * (1.074 + 2.560)  # verified from tests/test_attn_optim.py
    idx_gflop = 2.7  # verified from verify_indexer_tc.log (32docs_real)

    moe_u = merge_intervals(by_key["tc_moe_gemm"]["ivs"]) / 1000.0
    moe_s = by_key["tc_moe_gemm"]["sum_us"] / 1000.0
    attn_tc_ms = by_key["tc_attn"]["sum_us"] / 1000.0
    idx_tc_ms = by_key["tc_indexer"]["sum_us"] / 1000.0
    mhc_tc_ms = by_key["tc_mhc_mem"]["sum_us"] / 1000.0

    core_tc_gflop = lmhead_gflop + dense_layer_gflop + moe_gflop + attn_gflop + idx_gflop
    all_tc_gflop = core_tc_gflop + mhc_gflop

    # Arithmetic intensities (BF16 = 2B/elem, fwd+dX+dW exact)
    lmhead_bytes_gb = (6 * T * (256 + 32768) + 6 * 256 * 32768) / 1e9
    lmhead_ai = lmhead_gflop / lmhead_bytes_gb
    dense_layer_bytes_gb = sum(cnt * (6 * T * (k + n) + 6 * k * n) for _, cnt, k, n in dense_layer_specs) / 1e9
    dense_layer_ai = dense_layer_gflop / dense_layer_bytes_gb
    # Per-GEMM MoE FLOP-weighted AI (M_e=2048, 2/3 w13 [256->512] + 1/3 w2 [256->256])
    ai_moe_w13 = (2 * 2048 * 256 * 512) / (2 * (2048 * 256 + 2048 * 512 + 256 * 512))
    ai_moe_w2 = (2 * 2048 * 256 * 256) / (2 * (2048 * 256 + 2048 * 256 + 256 * 256))
    moe_ai = (2 * ai_moe_w13 + ai_moe_w2) / 3.0
    mhc_ai = (2 * T * 1024 * 24) / (2 * T * 1024 + 4 * T * 24 + 4 * 1024 * 24)  # BF16 x + FP32 out/w
    attn_bytes_gb = 40 * (12.19 + 3.16 + 23.22) / 1e3  # 1.543 GB from tests/test_attn_optim.py
    attn_ai = attn_gflop / attn_bytes_gb

    def tcu_entry(key: str, label: str, calls: int, time_ms: float, gflop: float, ai: float, note: str) -> dict:
        tf = gflop / time_ms
        roofline_tf = min(tf_sust, ai * bw_copy / 1e3)
        return {
            "key": key,
            "label": label,
            "calls": calls,
            "time_ms": round(time_ms, 2),
            "gflop": round(gflop, 1),
            "eff_tflops": round(tf, 1),
            "tcu_sust_pct": round(tf / tf_sust * 100.0, 1),
            "tcu_nom_pct": round(tf / tf_2407 * 100.0, 1),
            "tcu_boost_pct": round(tf / tf_2790 * 100.0, 1),
            "ai_flop_per_byte": round(ai, 1),
            "roofline_bound_tflops": round(roofline_tf, 1),
            "roofline_attainment_pct": round(tf / roofline_tf * 100.0, 1),
            "note": note,
        }

    tcu_modules = [
        tcu_entry("lm_head", "LM Head 词表投影：CUTLASS SM80", lmhead_calls, lmhead_ms, lmhead_gflop, lmhead_ai,
                  "整个模型中唯一算术强度高于 204.8 拐点的矩阵乘，可直接验证本卡矩阵单元的可用上限"),
        tcu_entry("moe_standalone", "MoE 分组矩阵乘：单卡冷缓存实测", 240, 40 * 0.21134, moe_gflop, moe_ai,
                  f"DeepGEMM SM120 与内联 PTX MMA，独立单层耗时 211.34 微秒，达到单矩阵屋顶线的 {(moe_gflop/(40*0.21134))/min(tf_sust, moe_ai*bw_copy/1e3)*100:.1f}%"),
        tcu_entry("moe_fullstep", "MoE 分组矩阵乘：8 卡训练并集", by_key["tc_moe_gemm"]["calls"], moe_u, moe_gflop, moe_ai,
                  f"核函数累计耗时 {moe_s:.2f} 毫秒，有效算力 {moe_gflop/moe_s:.1f} TFLOPS；反向权重梯度核与 NCCL 并发运行，争用计算核与显存，耗时拉长 {kgrp_fullstep_us/kgrp_standalone_us:.2f} 倍"),
        tcu_entry("dense_layers", "40 层稠密线性投影：CUTLASS SM80", layer_dense_calls, layer_dense_ms, dense_layer_gflop, dense_layer_ai,
                  "D=256 与 lora=128 导致矩阵尺寸较小，算术强度为 42.7 至 170.7，全部落入显存带宽受限区"),
        tcu_entry("sparse_attn", "40 层稀疏注意力核心：SM120 TC", by_key["tc_attn"]["calls"], attn_tc_ms, attn_gflop, attn_ai,
                  "受限于 4 头、64 维小块与稀疏键聚集的二级缓存随机散射延迟"),
        tcu_entry("mhc_hcpre", "80 次 mHC HcPre 融合核：TF32 TC", by_key["tc_mhc_mem"]["calls"], mhc_tc_ms, mhc_gflop, mhc_ai,
                  f"虽执行 TF32 矩阵指令，但算术强度仅 {mhc_ai:.1f}，冷缓存实测带宽占比 81.0% 至 96.4%，训练期受益于 64 MiB 二级缓存命中"),
    ]

    # 3. GDDR7 / L2 / NCCL bandwidth utilization
    mhc_gb = 80 * (22.80 + 39.81 + 38.40 + 60.02) / 1e3  # 12.88 GB
    dense_act_gb = sum(cnt * 6 * T * (k + n) for _, cnt, k, n in dense_layer_specs) / 1e9 + (6 * T * (256 + 32768)) / 1e9
    optim_adam_gb = n_total * 26 / 1e9
    gradnorm_gb = n_total * 6 / 1e9
    norm_gb = 89 * (5 * T * 256 * 2) / 1e9
    ce_gb = 3 * (T * 32768 * 2) / 1e9
    cast_gb = 2 * n_total * 6 / 1e9
    moe_min_gb = 40 * 29.62 / 1e3
    idx_min_gb = 0.38
    step_min_dram_gb = mhc_gb + dense_act_gb + optim_adam_gb + gradnorm_gb + norm_gb + ce_gb + attn_bytes_gb + cast_gb + moe_min_gb + idx_min_gb

    adam_ms = by_key["optim_adamw"]["sum_us"] / 1000.0
    ce_ms = by_key["nontc_ce"]["sum_us"] / 1000.0
    norm_ms = by_key["nontc_norm"]["sum_us"] / 1000.0
    cast_ms = by_key["nontc_cast"]["sum_us"] / 1000.0

    # NCCL bandwidth
    grad_payload_mb = n_total * 2 / 1e6
    nccl_bus_mb = grad_payload_mb * 2 * (8 - 1) / 8
    nccl_floor_ms = peaks["nccl_8gpu_shm_200mb_allreduce_ms"]["42_buckets_4p8mb"]
    nccl_train_busbw = nccl_bus_mb / nccl_bf16_ms  # MB / ms = GB/s
    nccl_train_algbw = grad_payload_mb / nccl_bf16_ms

    # 4. MB=8 -> MB=12 linear saturation proof
    mb8_ms = dka_mb8["run"]["steady_step_ms_median"]
    mb12_ms = dka_mb12["run"]["steady_step_ms_median"]
    dt_4mb = mb12_ms - mb8_ms
    asymp_tps = (4 * 2048) / (dt_4mb / 1000.0)
    asymp_tf_6n = asymp_tps * flops_6n_per_tok / 1e12
    asymp_tf_tt = asymp_tps * flops_tt_per_tok / 1e12
    intercept_ms = mb8_ms - 2.0 * dt_4mb

    opt_total_ms = (by_key["optim_adamw"]["sum_us"] + by_key["optim_gradnorm"]["sum_us"]) / 1000.0
    mb4_per_1k_tok_ms = (comp_u - opt_total_ms) / 8.192
    mb8_12_per_1k_tok_ms = dt_4mb / 8.192

    # 5. Roofline ridge points and per-GEMM AI table (base40 vs 552B)
    ridge_sust = tf_sust * 1e3 / bw_copy
    ridge_nom = tf_2407 * 1e3 / bw_copy
    ridge_boost = tf_2790 * 1e3 / bw_read
    ridge_950_bf16 = 374.0 * 1e3 / 1292.0
    ridge_950_fp8 = 741.0 * 1e3 / 1292.0

    # Subsystem table sorted by union time
    subsystem_rows = []
    for key, r in sorted(by_key.items(), key=lambda kv: -kv[1]["sum_us"]):
        u = merge_intervals(r["ivs"]) / 1000.0
        s = r["sum_us"] / 1000.0
        subsystem_rows.append({
            "key": key,
            "label": r["label"],
            "is_tc": r["is_tc"],
            "calls": r["calls"],
            "sum_ms": round(s, 2),
            "union_ms": round(u, 2),
            "pct_compute": round(u / comp_u * 100.0, 1),
            "pct_step_lf1": round(u / span_ms * 100.0, 1),
        })

    # Stage evolution traces
    stages_trace = {
        "v8_compile_mb4": summarize_trace_stage(repo / "results/optimization_v41f_100m_fair/profile_opt_mb4_rank0_trace.json.gz"),
        "v9_fused_dense_cg": summarize_trace_stage(repo / "results/optimization_v41f_kernel_fusion/profile_cuda_graph_dense_dg_rank0_trace.json.gz"),
        "v10_dka_v2_mb4": summarize_trace_stage(trace_v2_path),
    }

    tz_cn = datetime.timezone(datetime.timedelta(hours=8))
    return {
        "generated_at": datetime.datetime.now(tz_cn).strftime("%Y-%m-%d %H:%M:%S +08:00"),
        "hardware_baselines": {
            "rtx4500": {
                "bf16_sustained_tflops": tf_sust,
                "bf16_theoretical_2407mhz_tflops": tf_2407,
                "bf16_theoretical_2790mhz_tflops": tf_2790,
                "gddr7_copy_gbs": bw_copy,
                "gddr7_readonly_gbs": bw_read,
                "gddr7_spec_gbs": bw_spec,
                "l2_scatter_gbs": l2_scatter_bw,
                "pcie5_x16_unidir_gbs": 63.0,
                "nccl_shm_floor_ms": nccl_floor_ms,
                "nccl_shm_floor_busbw_gbs": peaks["nccl_8gpu_shm_200mb_allreduce_ms"]["peak_busbw_gbs"],
                "ridge_sust_flop_per_byte": round(ridge_sust, 1),
                "ridge_nom_flop_per_byte": round(ridge_nom, 1),
                "ridge_boost_flop_per_byte": round(ridge_boost, 1),
            },
            "ascend_950pr": {
                "bf16_measured_tflops": 374.0,
                "bf16_spec_tflops": 425.0,
                "fp8_measured_tflops": 741.0,
                "fp8_spec_tflops": 804.0,
                "hbm_copy_gbs": 1292.0,
                "ridge_bf16_flop_per_byte": round(ridge_950_bf16, 1),
                "ridge_fp8_flop_per_byte": round(ridge_950_fp8, 1),
                "baseline_tflops": 0.796,
                "baseline_mfu_measured_pct": round(0.796 / 374.0 * 100.0, 2),
                "baseline_mfu_spec_pct": round(0.796 / 425.0 * 100.0, 2),
            },
        },
        "flops_accounting": {
            "total_parameters": n_total,
            "active_parameters": n_active,
            "flops_6n_per_token_mflop": round(flops_6n_per_tok / 1e6, 3),
            "flops_torchtitan_per_token_mflop": round(flops_tt_per_tok / 1e6, 3),
            "torchtitan_a100_fallback_peak_tflops": 312.0,
            "torchtitan_underestimate_ratio_vs_144": round(312.0 / tf_sust, 2),
            "torchtitan_underestimate_ratio_vs_202": round(312.0 / tf_2407, 2),
            "mb4_step_gflop_6n": round(T * flops_6n_per_tok / 1e9, 1),
            "mb4_step_gflop_tt": round(T * flops_tt_per_tok / 1e9, 1),
            "mb4_step_gflop_actual_tc_core": round(core_tc_gflop, 1),
            "mb4_step_gflop_actual_tc_all": round(all_tc_gflop, 1),
        },
        "mfu_table": mfu_rows,
        "wide_model_refs": wide_refs,
        "tcu_summary_mb4": {
            "step_span_lf1_ms": round(span_ms, 2),
            "step_lf10_ms": round(lf10_step_ms, 2),
            "gpu_busy_ms": round(busy_ms, 2),
            "gpu_busy_pct": round(busy_ms / span_ms * 100.0, 1),
            "compute_union_ms": round(comp_u, 2),
            "compute_sum_ms": round(comp_s, 2),
            "fwd_compute_union_ms": round(fwd_u, 2),
            "bwd_compute_union_ms": round(bwd_u, 2),
            "optim_compute_union_ms": round(opt_u, 2),
            "tc_core_calls": sum(by_key[k]["calls"] for k in ("tc_dense_gemm", "tc_moe_gemm", "tc_attn", "tc_indexer")),
            "tc_core_union_ms": round(tc_core_u, 2),
            "tc_core_sum_ms": round(tc_core_s, 2),
            "tc_core_pct_compute": round(tc_core_u / comp_u * 100.0, 1),
            "tc_core_pct_lf1": round(tc_core_u / span_ms * 100.0, 1),
            "tc_core_pct_lf10": round(tc_core_u / lf10_step_ms * 100.0, 1),
            "tc_core_window_tflops": round(core_tc_gflop / tc_core_u, 1),
            "tc_core_window_tcu_sust_pct": round((core_tc_gflop / tc_core_u) / tf_sust * 100.0, 1),
            "tc_core_window_tcu_nom_pct": round((core_tc_gflop / tc_core_u) / tf_2407 * 100.0, 1),
            "tc_core_window_tcu_boost_pct": round((core_tc_gflop / tc_core_u) / tf_2790 * 100.0, 1),
            "tc_all_calls": sum(by_key[k]["calls"] for k in ("tc_dense_gemm", "tc_moe_gemm", "tc_attn", "tc_indexer", "tc_mhc_mem")),
            "tc_all_union_ms": round(tc_all_u, 2),
            "tc_all_sum_ms": round(tc_all_s, 2),
            "tc_all_pct_compute": round(tc_all_u / comp_u * 100.0, 1),
            "tc_all_pct_lf1": round(tc_all_u / span_ms * 100.0, 1),
            "tc_all_pct_lf10": round(tc_all_u / lf10_step_ms * 100.0, 1),
            "tc_all_window_tflops": round(all_tc_gflop / tc_all_u, 1),
            "tc_all_window_tcu_sust_pct": round((all_tc_gflop / tc_all_u) / tf_sust * 100.0, 1),
            "tc_all_window_tcu_nom_pct": round((all_tc_gflop / tc_all_u) / tf_2407 * 100.0, 1),
            "tc_all_window_tcu_boost_pct": round((all_tc_gflop / tc_all_u) / tf_2790 * 100.0, 1),
            "nontc_compute_calls": sum(r["calls"] for k, r in by_key.items() if not r["is_tc"] and k not in ("nccl_grad", "nccl_sync")),
            "nontc_compute_union_ms": round(nontc_u, 2),
            "nontc_compute_exclusive_ms": round(comp_u - tc_all_u, 2),
            "nontc_compute_exclusive_pct": round((comp_u - tc_all_u) / comp_u * 100.0, 1),
            "sm80_fallback_gemm_calls": sm80_gemm_calls,
            "sm80_fallback_gemm_ms": round(sm80_gemm_ms, 2),
            "splitk_reduce_calls": by_key["dense_splitk"]["calls"],
            "splitk_reduce_ms": round(by_key["dense_splitk"]["sum_us"] / 1000.0, 2),
            "ncu_pmu_status": "not_collected",
            "modules": tcu_modules,
        },
        "bandwidth_summary_mb4": {
            "gddr7_microbench_kernels": [
                {"name": "mHC HcPre dx_apply 反向", "bw_gbs": round(0.964 * bw_copy, 1), "pct": 96.4, "ref": "703.4 GB/s 拷贝上限"},
                {"name": "mHC HcPre dfn 反向", "bw_gbs": round(0.883 * bw_read, 1), "pct": 88.3, "ref": "736.7 GB/s 只读上限"},
                {"name": "mHC HcPre 完整前向", "bw_gbs": round(0.863 * bw_copy, 1), "pct": 86.3, "ref": "703.4 GB/s 拷贝上限"},
                {"name": "mHC HcPre 完整反向", "bw_gbs": round(0.810 * bw_copy, 1), "pct": 81.0, "ref": "703.4 GB/s 拷贝上限"},
                {"name": "稀疏索引器 REINDEX", "bw_gbs": 494.8, "pct": 67.2, "ref": "736.7 GB/s 只读上限"},
            ],
            "gddr7_end_to_end_modules": [
                {"name": "FusedAdamW 优化器（99.87M 参数）", "traffic_gb": round(optim_adam_gb, 2), "time_ms": round(adam_ms, 2),
                 "eff_bw_gbs": round(optim_adam_gb / (adam_ms / 1000.0), 1), "pct_copy": round(optim_adam_gb / (adam_ms / 1000.0) / bw_copy * 100.0, 1)},
                {"name": "32k 词表 CrossEntropy 正反向", "traffic_gb": round(ce_gb, 2), "time_ms": round(ce_ms, 2),
                 "eff_bw_gbs": round(ce_gb / (ce_ms / 1000.0), 1), "pct_copy": round(ce_gb / (ce_ms / 1000.0) / bw_copy * 100.0, 1)},
                {"name": "89 次 RMSNorm 正反向", "traffic_gb": round(norm_gb, 2), "time_ms": round(norm_ms, 2),
                 "eff_bw_gbs": round(norm_gb / (norm_ms / 1000.0), 1), "pct_copy": round(norm_gb / (norm_ms / 1000.0) / bw_copy * 100.0, 1)},
                {"name": "FSDP2 参数 FP32 转 BF16（前反向）", "traffic_gb": round(cast_gb, 2), "time_ms": round(cast_ms, 2),
                 "eff_bw_gbs": round(cast_gb / (cast_ms / 1000.0), 1), "pct_copy": round(cast_gb / (cast_ms / 1000.0) / bw_copy * 100.0, 1)},
            ],
            "step_min_dram_gb": round(step_min_dram_gb, 2),
            "step_min_bw_compute_gbs": round(step_min_dram_gb / (comp_u / 1000.0), 1),
            "step_min_bw_compute_pct_copy": round(step_min_dram_gb / (comp_u / 1000.0) / bw_copy * 100.0, 1),
            "step_min_bw_compute_pct_spec": round(step_min_dram_gb / (comp_u / 1000.0) / bw_spec * 100.0, 1),
            "step_min_bw_lf10_gbs": round(step_min_dram_gb / (lf10_step_ms / 1000.0), 1),
            "step_min_bw_lf10_pct_copy": round(step_min_dram_gb / (lf10_step_ms / 1000.0) / bw_copy * 100.0, 1),
            "step_min_bw_lf1_gbs": round(step_min_dram_gb / (dka_1m["run"]["steady_step_ms_median"] / 1000.0), 1),
            "step_min_bw_lf1_pct_copy": round(step_min_dram_gb / (dka_1m["run"]["steady_step_ms_median"] / 1000.0) / bw_copy * 100.0, 1),
            "l2_sparse_csr_gbs": round(0.677 * l2_scatter_bw, 0),
            "l2_sparse_csr_pct": 67.7,
            "nccl_grad_payload_mb": round(grad_payload_mb, 2),
            "nccl_ring_bus_mb": round(nccl_bus_mb, 2),
            "nccl_train_bf16_ms": round(nccl_bf16_ms, 2),
            "nccl_train_u64_sync_ms": round(nccl_u64_ms, 2),
            "nccl_train_busbw_gbs": round(nccl_train_busbw, 2),
            "nccl_train_algbw_gbs": round(nccl_train_algbw, 2),
            "nccl_pct_shm_floor": round(nccl_floor_ms / nccl_bf16_ms * 100.0, 1),
            "nccl_pct_pcie5_x16_peak": round(nccl_train_busbw / 63.0 * 100.0, 1),
        },
        "bottleneck_proof": {
            "nccl_contention_on_moe_dw": {
                "overlap_calls": kgrp_ov,
                "total_calls": len(kgrp),
                "standalone_us": round(kgrp_standalone_us, 1),
                "fullstep_mean_us": round(kgrp_fullstep_us, 1),
                "slowdown_x": round(kgrp_fullstep_us / kgrp_standalone_us, 2),
                "extra_ms_per_step": round(kgrp_extra_ms, 2),
            },
            "mb8_to_mb12_saturation": {
                "mb8_ms": round(mb8_ms, 2),
                "mb12_ms": round(mb12_ms, 2),
                "delta_4mb_ms": round(dt_4mb, 2),
                "ms_per_mb": round(dt_4mb / 4.0, 2),
                "ms_per_1k_tokens_mb4_compute": round(mb4_per_1k_tok_ms, 2),
                "ms_per_1k_tokens_mb8_12": round(mb8_12_per_1k_tok_ms, 2),
                "l2_spill_penalty_pct": round(mb8_12_per_1k_tok_ms / mb4_per_1k_tok_ms * 100.0 - 100.0, 1),
                "fixed_intercept_ms": round(intercept_ms, 2),
                "asymptotic_tps_per_rank": round(asymp_tps, 0),
                "asymptotic_tflops_6n": round(asymp_tf_6n, 2),
                "asymptotic_mfu_6n_sust_pct": round(asymp_tf_6n / tf_sust * 100.0, 1),
                "asymptotic_tflops_tt": round(asymp_tf_tt, 2),
                "asymptotic_mfu_tt_sust_pct": round(asymp_tf_tt / tf_sust * 100.0, 1),
            },
            "base40_gemm_ai_range_excl_lmhead": [7.8, 170.7],
            "full_552b_gemm_ai_range": [
                round(5120 * 1024 / (5120 + 1024), 1),   # o_lora=1024 -> 853.3
                round(5120 * 4608 / (5120 + 4608), 1),   # MoE w13 2*2304 -> 2425.3
            ],
            "remaining_sw_overhead_mb4": {
                "aten_elem_calls": by_key["nontc_aten_elem"]["calls"],
                "aten_elem_ms": round(by_key["nontc_aten_elem"]["sum_us"] / 1000.0, 2),
                "fsdp2_cast_calls": by_key["nontc_cast"]["calls"],
                "fsdp2_cast_ms": round(by_key["nontc_cast"]["sum_us"] / 1000.0, 2),
                "mem_copy_calls": by_key["mem_copy"]["calls"],
                "mem_copy_ms": round(by_key["mem_copy"]["sum_us"] / 1000.0, 2),
                "norm_ce_ms": round((by_key["nontc_norm"]["sum_us"] + by_key["nontc_ce"]["sum_us"]) / 1000.0, 2),
                "triton_local_ms": round(by_key["nontc_triton_local"]["sum_us"] / 1000.0, 2),
                "mhc_nontc_ms": round(by_key["nontc_mhc"]["sum_us"] / 1000.0, 2),
            },
        },
        "trace_stage_evolution": stages_trace,
        "dka_v2_subsystems": subsystem_rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze pretraining hardware performance metrics from archived traces.")
    parser.add_argument("--repo", type=Path, default=Path(__file__).resolve().parent.parent)
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
    )
    args = parser.parse_args()
    out = args.out or (args.repo / "results/optimization_v41f_kernel_fusion_v2/hw_metrics_analysis.json")
    result = analyze_repo(args.repo)
    out.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"HW_METRICS_ANALYSIS verdict=PASS out={out} bytes={out.stat().st_size}")


if __name__ == "__main__":
    main()
