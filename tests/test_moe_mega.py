"""Verification, CUDA Graph, 30x repeatability, and Cold-L2 AAAA BBBB SOL benchmark
for recipes.v41_moe_mega (DKA Mega-Dataflow MoE).

Run on pod inside `flock /work/gpu.lock`.
"""

from __future__ import annotations

import os
import sys
from functools import partial

import torch
import torch.nn as nn
import deep_gemm

sys.path.insert(0, "/work/repo")

import torchtitan_npu.patches.torchtitan.models.base.module  # noqa: E402,F401
import torchtitan_npu.patches.torchtitan.models.common.token_dispatcher  # noqa: E402,F401
import torchtitan_npu.patches.torchtitan.models.common.moe  # noqa: E402,F401
from torchtitan.models.common.config_utils import make_routed_experts_config  # noqa: E402

import recipes.v41_grouped_dg as v41_dg  # noqa: E402
from recipes.c4_v41_gpu import _install_compile_friendly_reorder  # noqa: E402
from recipes.v41_moe_mega import (  # noqa: E402
    install_v41_moe_mega,
    moe_mega_forward,
)


def _build_routed_experts(D=256, F_dim=256, E=8, K=2, swiglu_limit=10.0, absorb=True, w_dtype=torch.float32):
    param_init = {
        "w1_EFD": partial(nn.init.trunc_normal_, std=0.02),
        "w2_EDF": partial(nn.init.trunc_normal_, std=0.02),
        "w3_EFD": partial(nn.init.trunc_normal_, std=0.02),
    }
    cfg = make_routed_experts_config(
        dim=D,
        hidden_dim=F_dim,
        num_experts=E,
        top_k=K,
        param_init=param_init,
        enable_ep=False,
        swiglu_limit=swiglu_limit,
        absorb_router_scores=absorb,
    )
    mod = cfg.build().cuda()
    with torch.no_grad():
        nn.init.trunc_normal_(mod.w13.weight, std=0.02)
        nn.init.trunc_normal_(mod.w2.weight, std=0.02)
    if w_dtype != torch.float32:
        mod.w13.weight.data = mod.w13.weight.data.to(w_dtype)
        mod.w2.weight.data = mod.w2.weight.data.to(w_dtype)
    return mod


def _make_routing(T, E, K, mode="balanced", seed=42):
    gen = torch.Generator(device="cuda").manual_seed(seed)
    if mode == "balanced":
        logits = torch.randn((T, E), device="cuda", generator=gen)
        topk_ids = logits.topk(K, dim=-1).indices
    elif mode == "skew_empty":
        # Force experts 1 and 5 to be empty, heavy skew on remaining experts
        logits = torch.randn((T, E), device="cuda", generator=gen)
        logits[:, 1] = -1e9
        logits[:, 5] = -1e9
        logits[:, 0] += 1.5
        logits[:, 6] += 1.0
        topk_ids = logits.topk(K, dim=-1).indices
    elif mode == "single_first":
        topk_ids = torch.zeros((T, K), dtype=torch.int64, device="cuda")
    elif mode == "single_last":
        topk_ids = torch.full((T, K), E - 1, dtype=torch.int64, device="cuda")
    else:
        raise ValueError(mode)
    scores = torch.softmax(torch.randn((T, K), device="cuda", dtype=torch.float32, generator=gen), dim=-1) * 1.5
    if mode in ("single_first", "single_last"):
        # Compute counts via bincount since topk_ids can have duplicate experts in synthetic single-expert test
        num_per_e = torch.bincount(topk_ids.view(-1), minlength=E).to(torch.int64)
    else:
        routing_map = torch.zeros((T, E), dtype=torch.bool, device="cuda").scatter_(-1, topk_ids, True)
        num_per_e = routing_map.sum(dim=0)
    return topk_ids, scores, num_per_e


def _metrics(name, a, b):
    af, bf = a.float(), b.float()
    diff = (af - bf).abs()
    max_abs = diff.max().item()
    rel_l2 = (af - bf).norm().item() / max(bf.norm().item(), 1e-12)
    print(f"  {name:12s} max_abs={max_abs:.4e} rel_l2={rel_l2:.4e}", flush=True)
    return max_abs, rel_l2


def verify_case(
    label,
    T=8192,
    D=256,
    E=8,
    K=2,
    F_dim=256,
    x_dtype=torch.bfloat16,
    w_dtype=torch.float32,
    swiglu_limit=10.0,
    absorb=True,
    mode="balanced",
    align=128,
    use_hook=False,
):
    torch.manual_seed(123)
    v41_dg.ALIGN = align
    deep_gemm.set_mk_alignment_for_contiguous_layout(align)

    mod_ref = _build_routed_experts(D=D, F_dim=F_dim, E=E, K=K, swiglu_limit=swiglu_limit, absorb=absorb, w_dtype=w_dtype)
    mod_mega = _build_routed_experts(D=D, F_dim=F_dim, E=E, K=K, swiglu_limit=swiglu_limit, absorb=absorb, w_dtype=w_dtype)
    with torch.no_grad():
        mod_mega.w13.weight.copy_(mod_ref.w13.weight)
        mod_mega.w2.weight.copy_(mod_ref.w2.weight)

    x0 = (torch.randn((T, D), device="cuda", dtype=torch.float32) * 0.5).to(x_dtype)
    topk_ids, scores0, num_per_e = _make_routing(T, E, K, mode=mode, seed=77)
    g0 = (torch.randn((T, D), device="cuda", dtype=torch.float32) * 0.5).to(x_dtype)

    # Reference: MOE_REORDER=compile + MOE_LINEAR=dg (original RoutedExperts.forward)
    orig_fwd = getattr(type(mod_ref), "_v41_moe_mega_orig_forward", type(mod_ref).forward)
    x_ref = x0.clone().requires_grad_(True)
    s_ref = scores0.clone().requires_grad_(True)
    y_ref = orig_fwd(mod_ref, x_ref, s_ref, topk_ids, num_per_e)
    y_ref.backward(g0)

    # Mega
    x_m = x0.clone().requires_grad_(True)
    s_m = scores0.clone().requires_grad_(True)
    if use_hook:
        y_m = mod_mega(x_m, s_m, topk_ids, num_per_e)
    else:
        y_m = moe_mega_forward(
            x_m, s_m, topk_ids, mod_mega.w13.weight, mod_mega.w2.weight,
            swiglu_limit=swiglu_limit, absorb_router_scores=absorb, align=align,
        )
    y_m.backward(g0)
    torch.cuda.synchronize()

    print(f"[CHECK] {label} (T={T},D={D},E={E},K={K},F={F_dim},x={x_dtype},w={w_dtype},lim={swiglu_limit},abs={absorb},mode={mode},align={align})", flush=True)
    for nm, a, b in (
        ("out", y_m, y_ref),
        ("grad_x", x_m.grad, x_ref.grad),
        ("grad_scores", s_m.grad, s_ref.grad),
        ("grad_w13", mod_mega.w13.weight.grad, mod_ref.w13.weight.grad),
        ("grad_w2", mod_mega.w2.weight.grad, mod_ref.w2.weight.grad),
    ):
        assert torch.isfinite(a).all(), f"non-finite {nm}"
        ma, rl2 = _metrics(nm, a, b)
        # Note: fused SwiGLU+pre_w2_weighting avoids intermediate bf16 rounding, and fp32 dW avoids bf16 rounding,
        # so tolerance vs baseline bf16-rounded chain is ~1e-2 rel_l2 (typically < 3e-3).
        assert rl2 < 1.5e-2, f"{label} {nm} rel_l2 too high: {rl2}"


def verify_cuda_graph_and_repeatability(align=128):
    T, D, E, K, F_dim = 8192, 256, 8, 2, 256
    install_v41_moe_mega(align=align)
    mod = _build_routed_experts(D=D, F_dim=F_dim, E=E, K=K, swiglu_limit=10.0, absorb=True, w_dtype=torch.float32)

    x0 = (torch.randn((T, D), device="cuda", dtype=torch.bfloat16) * 0.5).contiguous()
    ids0, s0, npe0 = _make_routing(T, E, K, mode="balanced", seed=11)
    g0 = (torch.randn((T, D), device="cuda", dtype=torch.bfloat16) * 0.5).contiguous()

    # Warmup on side stream before graph capture
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(3):
            wx = x0.clone().requires_grad_(True)
            ws = s0.clone().requires_grad_(True)
            mod.zero_grad(set_to_none=True)
            wy = mod(wx, ws, ids0, npe0)
            wy.backward(g0)
    torch.cuda.current_stream().wait_stream(s)
    torch.cuda.synchronize()

    # Capture CUDA Graph
    sx = x0.clone().requires_grad_(True)
    ss = s0.clone().requires_grad_(True)
    sids = ids0.clone()
    snpe = npe0.clone()
    sgo = g0.clone()
    sx.grad = torch.zeros_like(sx)
    ss.grad = torch.zeros_like(ss)
    mod.w13.weight.grad = torch.zeros_like(mod.w13.weight)
    mod.w2.weight.grad = torch.zeros_like(mod.w2.weight)

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        sy = mod(sx, ss, sids, snpe)
        sy.backward(sgo)
    torch.cuda.synchronize()

    # Replay with NEW skewed routing (with empty experts 1 & 5) and compare bitwise vs eager!
    ids1, s1, npe1 = _make_routing(T, E, K, mode="skew_empty", seed=99)
    x1 = (torch.randn((T, D), device="cuda", dtype=torch.bfloat16) * 0.6).contiguous()
    g1 = (torch.randn((T, D), device="cuda", dtype=torch.bfloat16) * 0.4).contiguous()

    with torch.no_grad():
        sx.copy_(x1)
        ss.copy_(s1)
        sids.copy_(ids1)
        snpe.copy_(npe1)
        sgo.copy_(g1)
        sx.grad.zero_()
        ss.grad.zero_()
        mod.w13.weight.grad.zero_()
        mod.w2.weight.grad.zero_()
    graph.replay()
    torch.cuda.synchronize()

    gy = sy.detach().clone()
    gdx = sx.grad.detach().clone()
    gds = ss.grad.detach().clone()
    gdw13 = mod.w13.weight.grad.detach().clone()
    gdw2 = mod.w2.weight.grad.detach().clone()

    # Eager on identical inputs (use separate grad buffers so captured graph's grad tensors stay bound)
    ex = x1.clone().requires_grad_(True)
    es = s1.clone().requires_grad_(True)
    ew13 = mod.w13.weight.detach().clone().requires_grad_(True)
    ew2 = mod.w2.weight.detach().clone().requires_grad_(True)
    ey = moe_mega_forward(
        ex, es, ids1, ew13, ew2, swiglu_limit=10.0, absorb_router_scores=True, align=align
    )
    ey.backward(g1)
    torch.cuda.synchronize()

    cg_diffs = {
        "y": (gy - ey).abs().max().item(),
        "dx": (gdx - ex.grad).abs().max().item(),
        "ds": (gds - es.grad).abs().max().item(),
        "dw13": (gdw13 - ew13.grad).abs().max().item(),
        "dw2": (gdw2 - ew2.grad).abs().max().item(),
    }
    print(f"[CUDA_GRAPH align={align}] replay_vs_eager_max_diff={cg_diffs}", flush=True)
    assert all(v == 0.0 for v in cg_diffs.values()), f"CUDA Graph diff != 0: {cg_diffs}"

    # 30x repeatability (bitwise identical across 30 consecutive replays + eager runs)
    max_rep_diff = 0.0
    for _ in range(30):
        with torch.no_grad():
            sx.grad.zero_()
            ss.grad.zero_()
            mod.w13.weight.grad.zero_()
            mod.w2.weight.grad.zero_()
        graph.replay()
        torch.cuda.synchronize()
        max_rep_diff = max(
            max_rep_diff,
            (sy - gy).abs().max().item(),
            (sx.grad - gdx).abs().max().item(),
            (ss.grad - gds).abs().max().item(),
            (mod.w13.weight.grad - gdw13).abs().max().item(),
            (mod.w2.weight.grad - gdw2).abs().max().item(),
        )
    print(f"[REPEAT_30X align={align}] max_diff={max_rep_diff:.4e}", flush=True)
    assert max_rep_diff == 0.0, f"30x repeatability failed: {max_rep_diff}"


def bench_aaaa_bbbb_cold_l2(fn_a, fn_b, label_a, label_b, groups=4, calls_per_group=8):
    """Cold-L2 (>=256MB flush) AAAA BBBB alternating benchmark (discarding first call per group)."""
    flush = torch.ones(256 * 1024 * 1024 // 4, dtype=torch.int32, device="cuda")
    s_ev = torch.cuda.Event(enable_timing=True)
    e_ev = torch.cuda.Event(enable_timing=True)

    # Warmup both
    for _ in range(5):
        fn_a()
        fn_b()
    torch.cuda.synchronize()

    times_a, times_b = [], []
    for _ in range(groups):
        for tag, fn, bag in (("A", fn_a, times_a), ("B", fn_b, times_b)):
            for i in range(calls_per_group):
                flush.sum()
                torch.cuda._sleep(3_000_000)
                s_ev.record()
                fn()
                e_ev.record()
                e_ev.synchronize()
                if i > 0:  # discard first call per group
                    bag.append(s_ev.elapsed_time(e_ev) * 1000.0)

    mean_a = sum(times_a) / len(times_a)
    mean_b = sum(times_b) / len(times_b)
    med_a = sorted(times_a)[len(times_a) // 2]
    med_b = sorted(times_b)[len(times_b) // 2]
    print(
        f"[AAAA_BBBB] {label_a}: mean={mean_a:.2f}us med={med_a:.2f}us | "
        f"{label_b}: mean={mean_b:.2f}us med={med_b:.2f}us | speedup={mean_a / mean_b:.2f}x",
        flush=True,
    )
    return mean_a, mean_b


def make_graph_step(fn_eager, x0, s0, ids0, npe0, g0, mod, use_autograd_grad=False):
    """Capture a full fwd+bwd step into a CUDA Graph.

    When ``use_autograd_grad=True``, uses ``torch.autograd.grad`` so PyTorch's
    AccumulateGrad add_ kernels are excluded from the operator-only timing.
    """
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(3):
            wx = x0.clone().requires_grad_(True)
            ws = s0.clone().requires_grad_(True)
            mod.zero_grad(set_to_none=True)
            wy = fn_eager(mod, wx, ws, ids0, npe0)
            if use_autograd_grad:
                _ = torch.autograd.grad(wy, (wx, ws, mod.w13.weight, mod.w2.weight), g0)
            else:
                wy.backward(g0)
    torch.cuda.current_stream().wait_stream(s)
    torch.cuda.synchronize()

    sx = x0.clone().requires_grad_(True)
    ss = s0.clone().requires_grad_(True)
    sids = ids0.clone()
    snpe = npe0.clone()
    sgo = g0.clone()
    if not use_autograd_grad:
        sx.grad = torch.zeros_like(sx)
        ss.grad = torch.zeros_like(ss)
        mod.w13.weight.grad = torch.zeros_like(mod.w13.weight)
        mod.w2.weight.grad = torch.zeros_like(mod.w2.weight)

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        sy = fn_eager(mod, sx, ss, sids, snpe)
        if use_autograd_grad:
            grads = torch.autograd.grad(sy, (sx, ss, mod.w13.weight, mod.w2.weight), sgo)
        else:
            sy.backward(sgo)
            grads = None
    torch.cuda.synchronize()

    def replay():
        graph.replay()
    replay._keep = (graph, sx, ss, sids, snpe, sgo, sy, grads, mod)
    return replay


def run_benchmarks():
    T, D, E, K, F_dim = 8192, 256, 8, 2, 256
    x0 = (torch.randn((T, D), device="cuda", dtype=torch.bfloat16) * 0.5).contiguous()
    ids0, s0, npe0 = _make_routing(T, E, K, mode="balanced", seed=42)
    g0 = (torch.randn((T, D), device="cuda", dtype=torch.bfloat16) * 0.5).contiguous()

    # Exact FLOPs and theoretical SOL (RTX PRO 4500 SM120: 82 SMs, 234 TFLOPS @2790MHz, 703.4 GB/s)
    N = T * K
    flops_fwd = 2 * N * (2 * F_dim) * D + 2 * N * D * F_dim  # 6.4425 GFLOP
    flops_bwd = 2 * flops_fwd  # 12.8849 GFLOP
    flops_tot = flops_fwd + flops_bwd  # 19.3274 GFLOP
    t_sol_compute_234_us = (flops_tot / 234e12) * 1e6  # 82.60 us
    t_sol_compute_202_us = (flops_tot / 202e12) * 1e6  # 95.68 us
    # Minimum external DRAM bytes (bf16 x/out/gx/go + fp32 w13/w2/gw13/gw2 + ids + scores/gscores)
    min_dram_bytes = (
        4 * T * D * 2  # x, out, go, gx (bf16)
        + 2 * (E * 2 * F_dim * D + E * D * F_dim) * 4  # read w13,w2 + write gw13,gw2 (fp32)
        + T * K * 8 + 2 * T * K * 4  # ids, scores, gscores
    )
    t_sol_mem_us = (min_dram_bytes / 703.4e9) * 1e6
    t_sol_us = max(t_sol_compute_234_us, t_sol_mem_us)
    print(
        f"[SOL_MODEL] FLOPs={flops_tot/1e9:.4f} GFLOP | MinDRAM={min_dram_bytes/(1024**2):.2f} MiB | "
        f"T_compute@234TF={t_sol_compute_234_us:.2f}us | T_compute@202TF={t_sol_compute_202_us:.2f}us | "
        f"T_mem@703GB/s={t_sol_mem_us:.2f}us | T_SOL={t_sol_us:.2f}us",
        flush=True,
    )

    mod_base = _build_routed_experts(D=D, F_dim=F_dim, E=E, K=K, swiglu_limit=10.0, absorb=True, w_dtype=torch.float32)
    mod_m64 = _build_routed_experts(D=D, F_dim=F_dim, E=E, K=K, swiglu_limit=10.0, absorb=True, w_dtype=torch.float32)
    mod_m128 = _build_routed_experts(D=D, F_dim=F_dim, E=E, K=K, swiglu_limit=10.0, absorb=True, w_dtype=torch.float32)
    with torch.no_grad():
        mod_m64.w13.weight.copy_(mod_base.w13.weight)
        mod_m64.w2.weight.copy_(mod_base.w2.weight)
        mod_m128.w13.weight.copy_(mod_base.w13.weight)
        mod_m128.w2.weight.copy_(mod_base.w2.weight)

    orig_fwd = getattr(type(mod_base), "_v41_moe_mega_orig_forward", type(mod_base).forward)

    def fwd_mega_128(m, x, sc, ids, npe):
        return moe_mega_forward(x, sc, ids, m.w13.weight, m.w2.weight, swiglu_limit=10.0, absorb_router_scores=True, align=128)

    def fwd_mega_64(m, x, sc, ids, npe):
        return moe_mega_forward(x, sc, ids, m.w13.weight, m.w2.weight, swiglu_limit=10.0, absorb_router_scores=True, align=64)

    # 1) Pure operator CUDA Graph (autograd.grad -> excludes PyTorch AccumulateGrad add_)
    v41_dg.ALIGN = 128
    deep_gemm.set_mk_alignment_for_contiguous_layout(128)
    cg_op_base_128 = make_graph_step(orig_fwd, x0, s0, ids0, npe0, g0, mod_base, use_autograd_grad=True)
    cg_op_mega_128 = make_graph_step(fwd_mega_128, x0, s0, ids0, npe0, g0, mod_m128, use_autograd_grad=True)
    t_op_base128, t_op_mega128 = bench_aaaa_bbbb_cold_l2(cg_op_base_128, cg_op_mega_128, "BaseDG_OpCG_a128", "Mega_OpCG_a128")

    deep_gemm.set_mk_alignment_for_contiguous_layout(64)
    cg_op_mega_64 = make_graph_step(fwd_mega_64, x0, s0, ids0, npe0, g0, mod_m64, use_autograd_grad=True)
    t_op_m128_vs64, t_op_m64 = bench_aaaa_bbbb_cold_l2(cg_op_mega_128, cg_op_mega_64, "Mega_OpCG_a128", "Mega_OpCG_a64")

    # 2) Full .backward() CUDA Graph (includes static AccumulateGrad as in TorchTitan CUDA Graph training)
    v41_dg.ALIGN = 128
    deep_gemm.set_mk_alignment_for_contiguous_layout(128)
    cg_base_128 = make_graph_step(orig_fwd, x0, s0, ids0, npe0, g0, mod_base, use_autograd_grad=False)
    cg_mega_128 = make_graph_step(fwd_mega_128, x0, s0, ids0, npe0, g0, mod_m128, use_autograd_grad=False)
    t_base128, t_mega128 = bench_aaaa_bbbb_cold_l2(cg_base_128, cg_mega_128, "BaseDG_BwdCG_a128", "Mega_BwdCG_a128")

    deep_gemm.set_mk_alignment_for_contiguous_layout(64)
    cg_mega_64 = make_graph_step(fwd_mega_64, x0, s0, ids0, npe0, g0, mod_m64, use_autograd_grad=False)
    _, t_m64_bwd = bench_aaaa_bbbb_cold_l2(cg_mega_128, cg_mega_64, "Mega_BwdCG_a128", "Mega_BwdCG_a64")

    # 3) Also check bf16 weights (e.g. FSDP/bf16 cast eliminated!)
    mod_bf16 = _build_routed_experts(D=D, F_dim=F_dim, E=E, K=K, swiglu_limit=10.0, absorb=True, w_dtype=torch.bfloat16)
    deep_gemm.set_mk_alignment_for_contiguous_layout(128)
    cg_op_bf16 = make_graph_step(fwd_mega_128, x0, s0, ids0, npe0, g0, mod_bf16, use_autograd_grad=True)
    _, t_op_bf16 = bench_aaaa_bbbb_cold_l2(cg_op_mega_128, cg_op_bf16, "Mega_OpCG_fp32w_a128", "Mega_OpCG_bf16w_a128")

    best_op = min(t_op_mega128, t_op_m64)
    best_align = 64 if t_op_m64 < t_op_mega128 else 128
    print(
        f"[SUMMARY] OpCG BaseDG_a128={t_op_base128:.2f}us | Mega_a128={t_op_mega128:.2f}us (SOL={t_sol_us/t_op_mega128*100:.1f}%, {flops_tot/t_op_mega128/1e6:.1f} TF) | "
        f"Mega_a64={t_op_m64:.2f}us (SOL={t_sol_us/t_op_m64*100:.1f}%, {flops_tot/t_op_m64/1e6:.1f} TF) | "
        f"Mega_bf16w_a128={t_op_bf16:.2f}us (SOL={t_sol_us/t_op_bf16*100:.1f}%) | "
        f"BwdCG Base={t_base128:.2f}us vs Mega_a128={t_mega128:.2f}us vs Mega_a64={t_m64_bwd:.2f}us | "
        f"Best=a{best_align} {best_op:.2f}us ({t_op_base128/best_op:.2f}x vs BaseDG, saved={(t_op_base128-best_op)*40/1000:.2f}ms/step@40L)",
        flush=True,
    )

    # 4) Profile Mega per-kernel breakdown (cold L2)
    flush = torch.ones(256 * 1024 * 1024 // 4, dtype=torch.int32, device="cuda")
    for al, cg_fn in ((128, cg_op_mega_128), (64, cg_op_mega_64)):
        flush.sum()
        torch.cuda.synchronize()
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as prof:
            cg_fn()
            torch.cuda.synchronize()
        print(f"\n[PROFILE Mega_OpCG_a{al}]", flush=True)
        print(prof.key_averages().table(sort_by="self_cuda_time_total", row_limit=30), flush=True)


def main():
    _install_compile_friendly_reorder()
    v41_dg.install_grouped_linear_dg()
    install_v41_moe_mega(align=128)

    # Accuracy tests across base40 + edge cases
    verify_case("base40_a128_hook", align=128, use_hook=True)
    verify_case("base40_a64", align=64)
    verify_case("base40_skew_empty_a128", mode="skew_empty", align=128)
    verify_case("base40_skew_empty_a64", mode="skew_empty", align=64)
    verify_case("single_first_a128", mode="single_first", align=128)
    verify_case("single_last_a64", mode="single_last", align=64)
    verify_case("fp32_x_fp32_w", x_dtype=torch.float32, w_dtype=torch.float32, align=128)
    verify_case("bf16_x_bf16_w", x_dtype=torch.bfloat16, w_dtype=torch.bfloat16, align=64)
    verify_case("post_w2_scores", absorb=False, align=128)
    verify_case("unclamped_swiglu", swiglu_limit=None, align=64)
    verify_case("large_N_fallback_49k", T=8192, K=6, E=8, D=256, F_dim=256, align=128)

    # CUDA Graph & 30x repeatability
    verify_cuda_graph_and_repeatability(align=128)
    verify_cuda_graph_and_repeatability(align=64)

    # Cold-L2 AAAA BBBB + Profiling
    run_benchmarks()
    print("ALL_MOE_MEGA_TESTS_PASS", flush=True)


if __name__ == "__main__":
    main()
